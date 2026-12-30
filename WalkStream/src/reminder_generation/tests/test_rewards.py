"""Offline regression tests for the reward code (no models or training stack required)."""

import math
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from open_r1.reward_utils import (
    compute_ngram_diversity, compute_perplexity, fluency_score, keyword_density, keywords_for_generations,
    mean_token_accuracy, score_accuracy_rows, score_keyword_rows, simplicity_score,
)


class SimplicityTests(unittest.TestCase):
    def test_quadratic_score_keeps_negative_and_empty_scores(self):
        self.assertEqual(simplicity_score("step " * 20), 1.0)
        self.assertEqual(simplicity_score("step\tleft", target_words=4, max_reward=0.5), 0.25)
        self.assertEqual(simplicity_score("step " * 60, max_reward=0.5), -3.5)
        self.assertEqual(simplicity_score(" \t", max_reward=0.5), -0.5)
        with self.assertRaisesRegex(ValueError, "target_words"):
            simplicity_score("step", target_words=0)


class _RowTensor:
    def __init__(self, values):
        self.values = tuple(values)
        self.shape = (1, len(self.values))

    def new_full(self, shape, value):
        return _RowTensor([value] * shape[-1])

    @staticmethod
    def cat(tensors, dim):
        assert dim == -1
        return _RowTensor(value for tensor in tensors for value in tensor.values)


class FluencyTests(unittest.TestCase):
    def test_equation_and_monotonicity(self):
        # Unigrams: 2/3 distinct; bigrams: 2/2 distinct. Use one order at a time.
        text = "step step left"
        diversity = 2 / 3
        self.assertEqual(compute_ngram_diversity(text), 1.0)
        self.assertAlmostEqual(fluency_score(text, 4), diversity / (diversity + 4))
        self.assertAlmostEqual(fluency_score(text, 4, ngram_order=2), 1 / 5)
        self.assertEqual(fluency_score(text, 4, ngram_order=4), 0)
        self.assertLess(fluency_score(text, 8), fluency_score(text, 4))
        self.assertLess(fluency_score("step step step", 4), fluency_score(text, 4))

    def test_invalid_or_empty(self):
        self.assertEqual(fluency_score("  ", 3), 0)
        for invalid in (math.nan, math.inf, -math.inf, -1, 0):
            with self.subTest(perplexity=invalid):
                self.assertEqual(fluency_score("step left", invalid), 0)
        for order in (0, -1, 1.5):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "ngram_order"):
                fluency_score("step left", 4, ngram_order=order)

    def test_perplexity_scores_first_subword_with_bos_or_eos(self):
        torch = SimpleNamespace(no_grad=nullcontext, cat=_RowTensor.cat)
        cases = ((0, 99, 0, "turn\tleft", [1, 2, 3, 4], 4),
                 (None, 99, 99, "left", [1], 2))
        for bos, eos, start, text, tokens, expected in cases:
            with self.subTest(bos=bos), patch.dict(sys.modules, torch=torch):
                ids, mask = _RowTensor(tokens), _RowTensor([1] * len(tokens))
                tokenizer = Mock(bos_token_id=bos, eos_token_id=eos, return_value={
                    "input_ids": ids, "attention_mask": mask, "token_type_ids": mask,
                })
                model = Mock(device=None, return_value=SimpleNamespace(loss=Mock(item=lambda: math.log(2))))
                self.assertAlmostEqual(compute_perplexity(text, model, tokenizer), expected)
                tokenizer.assert_called_once_with(text, return_tensors="pt", add_special_tokens=False)
                model.assert_called_once()
                inputs = model.call_args.kwargs
                self.assertEqual(inputs["input_ids"].values, (start, *tokens))
                self.assertEqual(inputs["attention_mask"].values, (1,) * (len(tokens) + 1))
                self.assertNotIn("token_type_ids", inputs)
                self.assertIs(inputs["labels"], inputs["input_ids"])

    def test_perplexity_has_no_empty_target(self):
        model, tokenizer = Mock(), Mock(bos_token_id=None, eos_token_id=None)
        self.assertTrue(math.isinf(compute_perplexity("\t", model, tokenizer)))
        tokenizer.assert_not_called()
        for count in (0, 1):
            tokenizer.return_value = {"input_ids": _RowTensor(range(count))}
            self.assertTrue(math.isinf(compute_perplexity("left", model, tokenizer)))
        model.assert_not_called()

    def test_word_normalization_without_a_start_token_and_invalid_losses(self):
        ids = _RowTensor([1, 2, 3, 4])
        tokenizer = Mock(bos_token_id=None, eos_token_id=None, return_value={"input_ids": ids})
        # Without BOS/EOS, there are three subword loss targets for two words.
        for nll, expected in ((math.log(4), 8), (math.nan, math.inf), (math.inf, math.inf), (1000, math.inf)):
            model = Mock(device=None, return_value=SimpleNamespace(loss=Mock(item=lambda: nll)))
            with self.subTest(nll=nll), patch.dict(sys.modules, torch=SimpleNamespace(no_grad=nullcontext)):
                self.assertAlmostEqual(compute_perplexity("step left", model, tokenizer), expected)
                model.assert_called_once_with(input_ids=ids, labels=ids)


class AccuracyTests(unittest.TestCase):
    def test_strict_word_matches_use_generated_positions_and_denominator(self):
        self.assertEqual(mean_token_accuracy("turn left now", "turn left"), 2 / 3)
        self.assertEqual(mean_token_accuracy("left turn", "turn left"), 0)
        self.assertEqual(mean_token_accuracy("turn", "turn left"), 1)
        self.assertEqual(mean_token_accuracy("Turn left!", "turn left"), 0)
        self.assertEqual(mean_token_accuracy(" \t", "turn left"), 0)

    def test_only_a_whole_wrapped_solution_is_unwrapped(self):
        completions = [[{"content": "turn left now"}], "<answer>stop</answer>", "use caution"]
        solution = ["<answer>turn\nleft</answer>", "<answer>stop</answer>", "use <answer>caution</answer>"]
        cosine = Mock(side_effect=[0.25, -0.5, 0.125])
        self.assertEqual(score_accuracy_rows(completions, solution, str, cosine),
                         [0.25 + 2 / 3, -0.5, 0.625])
        self.assertEqual([call.args for call in cosine.call_args_list], [
            ("turn left now", "turn\nleft"), ("<answer>stop</answer>", "stop"),
            ("use caution", "use <answer>caution</answer>"),
        ])

    def test_reject_misaligned_or_non_string_solutions(self):
        for solution in (None, [], "left", ["left", "right"], [None], [["left"]]):
            with self.subTest(solution=solution), self.assertRaisesRegex(ValueError, "solution string per completion"):
                score_accuracy_rows(["left"], solution, Mock(), Mock())


class KeywordTests(unittest.TestCase):
    def test_grouped_completions_only_match_their_own_keywords(self):
        samples = [
            {"prompt": [{"content": [{"type": "image"}, {"text": "prompt"},
                                     {"keywords": ["kerb", "  turn left  ", "", " ", None]}]}]},
            {"keywords": ["bus"]},
        ]
        rows = keywords_for_generations(samples, 2)
        self.assertEqual(rows, [["kerb", "turn left"], ["kerb", "turn left"], ["bus"], ["bus"]])
        self.assertIsNot(rows[0], rows[1])
        completions = [[{"content": "Turn left!"}], "bus", "turn left", "BUS"]
        def score(text, phrases):
            return keyword_density(text, phrases, str, lambda a, b: 0.89)

        self.assertEqual(score_keyword_rows(completions, rows, score), [1 / 2, 0, 0, 1])

    def test_empty_labels_and_completions(self):
        samples = [{"keywords": [], "prompt": [{"content": [{"keywords": ["not a fallback"]}]}]},
                   {"prompt": [{"content": [{"text": "prompt"}]}]}]
        self.assertEqual(keywords_for_generations(samples, 2), [[], [], [], []])
        density = Mock(side_effect=AssertionError("should not encode"))
        self.assertEqual(score_keyword_rows(["a", " "], [["", None], ["x"]], density), [0, 0])
        self.assertEqual(score_keyword_rows(["a"], None, density), [0])
        self.assertEqual(score_keyword_rows([], [], density), [])
        self.assertEqual(keyword_density("...!", ["x"], density, density), 0)

    def test_reject_misaligned_or_flat_rows(self):
        for rows in ([["left", "right"]], ["left", "right"], []):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "one keyword list per completion"):
                score_keyword_rows(["first", "second"], rows, Mock())

    def test_repeated_synonyms_count_for_each_distinct_reference(self):
        def similarity(candidate, reference):
            matches = {("stop", "cone"), ("stop", "stop sign"), ("halt now", "bus")}
            return 0.9 if (candidate, reference) in matches else 0.0

        text = "STOP, stop; HALT now, halt now."
        references = ["cone", "bus", "stop sign", "ＣＯＮＥ！", "..."]
        self.assertEqual(keyword_density(text, references, str, similarity), 2.0)
        self.assertEqual(keyword_density(text, references, str, similarity, threshold=0.91), 0.0)
        self.assertEqual(keyword_density("step step step", ["step"], str, lambda a, b: 0.0), 3.0)

    def test_matches_long_phrases_and_synonyms_of_different_lengths(self):
        references = ["cone", "turn left", "at the traffic light", "o'clock"]
        text = "TURN-LEFT; at the traffic light! It’s one o’clock."
        score = keyword_density(text, references, str, lambda a, b: 0.0)
        self.assertEqual(score, 3 / 4)
        self.assertEqual(keyword_density(text, references[::-1], str, lambda a, b: 0.0), score)

        def similarity(candidate, reference):
            return float((candidate, reference) == ("come to rest", "stop"))

        self.assertEqual(keyword_density("come to rest", ["stop", "at the traffic light"], str, similarity), 0.5)
        self.assertEqual(keyword_density("carpet", ["car"], str, lambda a, b: 0.0), 0.0)

    def test_numeric_fragments_do_not_match_even_with_high_cosine(self):
        def score(text, references):
            return keyword_density(text, references, str, lambda a, b: 1.0)

        for text in ("10", "1.5", "1,000", "−1", "+1", "A1", "12:30", "1.5m", "1%"):
            with self.subTest(text=text):
                self.assertEqual(score(text, ["1"]), 0.0)
        self.assertEqual(score("（１）", ["1"]), 1.0)
        self.assertEqual(score("Take 3 steps", ["2 steps"]), 0.0)


if __name__ == "__main__":
    unittest.main()
