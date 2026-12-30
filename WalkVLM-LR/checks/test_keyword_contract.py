"""CPU-only regression tests for LR annotations and reward callbacks."""

from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from checks.check_keywords import check
from vlm_grpo_template.src.open_r1.grpo_query_gene import (
    compute_perplexity, fluency_score, main as reward_main, make_accuracy_reward,
    make_fluency_reward, make_keywords_reward, make_simplicity_reward, mean_token_accuracy,
)
from vlm_grpo_template.src.open_r1.reward_inputs import expand_reward_inputs, require_single_prompt
from vlm_grpo_template.src.open_r1.train_navigation import load_navigation_rows


class NavigationInputTests(unittest.TestCase):
    def test_loader_keeps_only_reminders_and_maps_reward_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = root / "frames"
            (frames / "a.frame").mkdir(parents=True)
            frame = frames / "a.frame/8.png"
            frame.touch()
            annotations = root / "train.json"
            rows = [
                {"frame_path": "qa.frame"},
                {"frame_path": "a.frame", "alter": "Traffic light on your left.",
                 "keywords": ["traffic light", "left"]},
                {"frame_path": "missing.frame", "alter": "Stop.", "keywords": ["stop"]},
            ]
            annotations.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no frame 8"):
                load_navigation_rows(annotations, frames)
            result, stats = load_navigation_rows(annotations, frames, skip_missing=True)
            self.assertEqual(stats, {"reminders": 1, "without_reminder": 1, "missing_frame": 1})
            self.assertEqual(result[0]["image"], str(frame.resolve()))
            self.assertEqual(result[0]["solution"], rows[1]["alter"])
            self.assertEqual(result[0]["keywords"], rows[1]["keywords"])
            self.assertEqual(result[0]["prompt"][0]["content"][0]["type"], "image")
            self.assertNotIn("keywords", str(result[0]["prompt"]))
            self.assertEqual(load_navigation_rows(annotations, frames, limit=1)[1]["reminders"], 1)
            rows[1].pop("keywords")
            annotations.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "require a non-empty keywords array"):
                load_navigation_rows(annotations, frames, skip_missing=True)


class KeywordContractTests(unittest.TestCase):
    def test_wad_json_lines_and_v4_array(self):
        with tempfile.TemporaryDirectory() as root:
            wad = Path(root) / "train.json"  # The extension does not imply a JSON array.
            raw = {"frame_path": "clip/1", "alter": "Pass the traffic cone on your left."}
            wad.write_text(json.dumps({"frame_path": "clip/0"}) + "\n" + json.dumps(raw) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"row 2 \(clip/1\)"):
                check(wad, "annotated")
            fallback = check(wad, "annotated_or_text")
            self.assertEqual((fallback["rows"], fallback["without_reminder"], fallback["reminder_rows"]), (2, 1, 1))

            v4 = Path(root) / "v4.json"
            record = {"frame_path": "clip/1", "reminder": raw["alter"], "keywords": ["traffic cone", "left"]}
            v4.write_text(json.dumps([record]), encoding="utf-8")
            annotated = check(v4, "annotated")
            self.assertEqual(annotated["reminder_rows"], 1)
            self.assertEqual(annotated["by_source"], {"keywords": 1})
            self.assertEqual(check(v4, "annotated_or_text")["by_source"], annotated["by_source"])
            self.assertEqual(fallback["by_source"], {"text:alter": 1})
            v4.write_text(json.dumps([raw, record]), encoding="utf-8")
            self.assertEqual(check(v4, "annotated_or_text")["by_source"], {"text:alter": 1, "keywords": 1})

    def test_no_trainable_rows_or_missing_frame_path(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.json"
            path.write_text('[{"frame_path": "clip/0"}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no reminder rows"):
                check(path, "annotated")
            path.write_text('[{"reminder": "Look ahead"}]', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frame_path"):
                check(path, "annotated")

    def test_each_completion_receives_its_own_complete_list(self):
        rows = [
            {"solution": "first", "prompt": [], "keywords": ["traffic cone", "left"]},
            {"solution": "second", "prompt": [{"content": [{"keywords": ["step", "right"]}]}]},
        ]
        result = expand_reward_inputs(rows, 2)
        self.assertEqual(result["solution"], ["first", "first", "second", "second"])
        self.assertEqual(result["keywords"], [["traffic cone", "left"], ["traffic cone", "left"],
                                              ["step", "right"], ["step", "right"]])
        self.assertIsNot(result["keywords"][0], result["keywords"][1])
        with self.assertRaisesRegex(ValueError, "list"):
            expand_reward_inputs([{"keywords": "traffic cone"}], 2)

    def test_multimodal_generation_batch_guard(self):
        require_single_prompt(1)
        for size in (0, 2):
            with self.assertRaisesRegex(ValueError, "per-device batch size 1"):
                require_single_prompt(size)


class _RowTensor:
    """Minimal stand-in for a one-row tensor, keeping these tests torch-free."""
    def __init__(self, values):
        self.values = tuple(values)
        self.shape = (1, len(self.values))

    def new_full(self, shape, value):
        return _RowTensor([value] * shape[-1])

    @staticmethod
    def cat(rows, dim):
        if dim != -1:
            raise ValueError("expected concatenation along the token axis")
        return _RowTensor(value for row in rows for value in row.values)


class RewardCallbackTests(unittest.TestCase):
    def test_simplicity_keeps_negative_and_empty_scores(self):
        reward = make_simplicity_reward(target_words=20, max_reward=0.5)
        completions = [[{"content": "step " * 20}], "left " * 10, "step " * 60, "  "]
        self.assertEqual(reward(completions=completions, prompts=[[]] * 4), [0.5, 0.25, -3.5, -0.5])
        self.assertEqual(make_simplicity_reward()(completions=[" "], solution=["turn left"]), [0.0])

    def test_fluency_uses_one_ngram_order_and_decreases_with_ppl(self):
        text = "step step left"
        diversity = 2 / 3
        self.assertAlmostEqual(fluency_score(text, 4), diversity / (diversity + 4))
        self.assertAlmostEqual(fluency_score(text, 4, ngram_order=2), 1 / 5)
        self.assertEqual(fluency_score(text, 4, ngram_order=4), 0)
        self.assertLess(fluency_score(text, 8), fluency_score(text, 4))
        for invalid in (math.nan, math.inf, -1, 0):
            with self.subTest(invalid=invalid):
                self.assertEqual(fluency_score(text, invalid), 0)

    def test_fluency_converts_subword_nll_to_word_ppl_with_bos_or_eos(self):
        text = "step step left"
        ids = _RowTensor([1, 2, 3, 4, 5, 6])
        mask = _RowTensor([1] * 6)
        torch = SimpleNamespace(no_grad=nullcontext, cat=_RowTensor.cat)
        for bos, eos, start in ((0, 99, 0), (None, 99, 99)):
            with self.subTest(bos=bos), patch.dict(sys.modules, torch=torch):
                tokenizer = Mock(bos_token_id=bos, eos_token_id=eos,
                                 return_value={"input_ids": ids, "attention_mask": mask, "token_type_ids": mask})
                model = Mock(device=None, return_value=SimpleNamespace(loss=Mock(item=lambda: math.log(2))))
                reward = make_fluency_reward(model, tokenizer, ngram_order=2)
                scores = reward(completions=[[{"content": text}], "  "], keywords=[[], []])
                self.assertEqual(len(scores), 2)
                self.assertAlmostEqual(scores[0], 1 / (1 + 4))  # exp(log(2) * 6 / 3) = 4.
                self.assertEqual(scores[1], 0)
                tokenizer.assert_called_once_with(text, return_tensors="pt", add_special_tokens=False)
                model.assert_called_once()
                model_inputs = model.call_args.kwargs
                self.assertEqual(model_inputs["input_ids"].values, (start, *ids.values))
                self.assertEqual(model_inputs["attention_mask"].values, (1,) * 7)
                self.assertNotIn("token_type_ids", model_inputs)
                self.assertIs(model_inputs["labels"], model_inputs["input_ids"])

    def test_word_ppl_without_start_token_omits_first_subword_loss(self):
        ids = _RowTensor([1, 2, 3])
        tokenizer = Mock(bos_token_id=None, eos_token_id=None, return_value={"input_ids": ids})
        model = Mock(device=None, return_value=SimpleNamespace(loss=Mock(item=lambda: math.log(4))))
        with patch.dict(sys.modules, torch=SimpleNamespace(no_grad=nullcontext)):
            self.assertAlmostEqual(compute_perplexity("step left", model, tokenizer), 4)
            tokenizer.return_value = {"input_ids": _RowTensor([1])}
            self.assertEqual(compute_perplexity("left", model, tokenizer), math.inf)
        model.assert_called_once_with(input_ids=ids, labels=ids)

    def test_accuracy_adds_cosine_and_compares_positions_over_generated_words(self):
        reward = make_accuracy_reward(str, lambda a, b: 0.25)
        samples = [{"solution": "turn left", "keywords": []}, {"solution": "keep right", "keywords": []}]
        kwargs = expand_reward_inputs(samples, 2)
        completions = [[{"content": "turn left now"}], "turn left", "right keep", "keep"]
        self.assertEqual(reward(completions=completions, **kwargs), [0.25 + 2 / 3, 1.25, 0.25, 1.25])
        self.assertEqual(mean_token_accuracy(" ", "turn left"), 0)
        self.assertEqual(make_accuracy_reward(str, lambda a, b: -0.5)(["stop"], ["left"]), [-0.5])

    def test_keyword_callback_receives_full_sample_lists_and_long_phrases(self):
        samples = [{"keywords": ["cone", "turn left", "at the traffic light"]},
                   {"keywords": ["kerb", "bus"]}]
        reward = make_keywords_reward(str, lambda a, b: 0.0)
        kwargs = expand_reward_inputs(samples, 2)
        completions = [[{"content": "Cone, TURN-LEFT; at the traffic light!"}], "turn left", "kerb BUS", "BUS"]
        self.assertEqual(reward(completions=completions, **kwargs), [1, 1 / 3, 1, 0.5])
        reordered = expand_reward_inputs([{"keywords": samples[0]["keywords"][::-1]}, samples[1]], 2)
        self.assertEqual(reward(completions=completions, **reordered), reward(completions, **kwargs))
        self.assertEqual(reward(["Cone"], [[]]), [0.0])

    def test_keywords_count_repeated_synonyms_independently_for_each_reference(self):
        def similarity(candidate, reference):
            pairs = {("stop", "cone"), ("stop", "stop sign"), ("halt now", "bus")}
            return 0.9 if (candidate, reference) in pairs else 0.0

        text = "STOP, stop; HALT now, halt now."
        keywords = [["cone", "bus", "stop sign", "CONE!"]]
        self.assertEqual(make_keywords_reward(str, similarity)([text], keywords), [2.0])
        self.assertEqual(make_keywords_reward(str, similarity, threshold=0.91)([text], keywords), [0.0])
        reward = make_keywords_reward(str, lambda a, b: float((a, b) == ("come to rest", "stop")))
        self.assertEqual(reward(["come to rest"], [["stop", "at the traffic light"]]), [0.5])

    def test_keywords_respect_word_boundaries_and_numeric_tokens(self):
        reward = make_keywords_reward(str, lambda a, b: 0.0)
        self.assertEqual(reward(["The carpet is clear."], [["car"]]), [0.0])
        self.assertEqual(reward(["A kerb!", "Turn o’clock"], [["KERB"], ["o'clock"]]), [1.0, 1.0])
        reward = make_keywords_reward(str, lambda a, b: 1.0)
        values = ["10", "1.5", "1,000", "-1", "A1", "12:30", "1.5m", "1%", "（１）"]
        self.assertEqual(reward(values, [["1"] for _ in values]), [0.0] * 8 + [1.0])
        self.assertEqual(reward(["Take 3 steps"], [["2 steps"]]), [0.0])

    def test_reward_metadata_shape_does_not_silently_truncate(self):
        accuracy = make_accuracy_reward(str, lambda a, b: 0.0)
        keywords = make_keywords_reward(str, lambda a, b: 0.0)
        for bad in ([], ["left", "right"], "x", [None]):
            with self.subTest(solution=bad), self.assertRaisesRegex(ValueError, "solution string per completion"):
                accuracy(completions=["Stop"], solution=bad)
        for bad in ([], ["cone"], [["cone"], ["bus"]], [[None]]):
            with self.subTest(keywords=bad), self.assertRaisesRegex(ValueError, "per completion"):
                keywords(completions=["Stop"], keywords=bad)

    def test_embedding_caches_are_local_to_each_callback_invocation(self):
        encode = Mock(side_effect=str)
        accuracy = make_accuracy_reward(encode, lambda a, b: 0.0)
        for calls in (2, 4):
            accuracy(["halt", "halt"], ["stop", "stop"])
            self.assertEqual(encode.call_count, calls)
        encode.reset_mock()
        keywords = make_keywords_reward(encode, lambda a, b: 1.0)
        for calls in (2, 4):
            self.assertEqual(keywords(["halt", "halt"], [["stop"], ["stop"]]), [1.0, 1.0])
            self.assertEqual(encode.call_count, calls)

    def test_main_returns_lazy_training_entry_result(self):
        train_main = Mock(return_value=17)
        name = "vlm_grpo_template.src.open_r1.train_navigation"
        with patch.dict(sys.modules, {name: SimpleNamespace(main=train_main)}):
            self.assertEqual(reward_main(), 17)
        train_main.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
