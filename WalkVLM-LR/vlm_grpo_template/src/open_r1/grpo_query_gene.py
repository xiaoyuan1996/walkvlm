"""WalkVLM-LR GRPO rewards, importable without training dependencies."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import re
import unicodedata


# Keep punctuation inside numbers (e.g. 1.5, 1,000, 12:30) so that a
# fragment of a number is never mistaken for a separate lexical match.
_KEYWORD_TOKEN = re.compile(
    r"(?<!\w)[+\-]?(?:\d+(?:[.,:/]\d+)*|[.,]\d+)(?:[^\W\d_]+[^\W_]*)?%?"
    r"|[^\W_]+(?:'[^\W_]+|(?<=\d)[.,:/](?=\d)[^\W_]+)*"
)
_DIGIT = re.compile(r"\d")


def _completion_text(completion):
    return completion if isinstance(completion, str) else completion[0]["content"]


def simplicity_score(text, target_words=20, max_reward=1.0):
    """Eq. (1): score all word counts, with no clipping at zero."""
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    return max_reward - ((len(text.split()) - target_words) / target_words) ** 2


def make_simplicity_reward(target_words=20, max_reward=1.0):
    def simplicity_reward(completions, **kwargs):
        return [simplicity_score(_completion_text(completion), target_words, max_reward)
                for completion in completions]

    return simplicity_reward


def simplicity_score_v2(text, target_words=20, max_reward=1.0):
    """Clipped Eq. (1) in [0, max_reward], so all rewards share one scale."""
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    return max(0.0, min(max_reward, simplicity_score(text, target_words, max_reward)))


def make_simplicity_reward_v2(target_words=20, max_reward=1.0):
    def simplicity_reward(completions, **kwargs):
        return [simplicity_score_v2(_completion_text(completion), target_words, max_reward)
                for completion in completions]

    return simplicity_reward


def _validate_ngram_order(ngram_order):
    if not isinstance(ngram_order, int) or ngram_order < 1:
        raise ValueError("ngram_order must be a positive integer")


def _ngram_diversity(words, n):
    count = len(words) - n + 1
    if count <= 0:
        return 0.0
    return len({tuple(words[i:i + n]) for i in range(count)}) / count


def fluency_score(text, perplexity, ngram_order=1):
    """Eqs. (3–4): use diversity at a single order n in D_n / (D_n + PPL)."""
    _validate_ngram_order(ngram_order)
    if not math.isfinite(perplexity) or perplexity <= 0:
        return 0.0
    diversity = _ngram_diversity(text.split(), ngram_order)
    return diversity / (diversity + perplexity)


def compute_perplexity(text, model, tokenizer):
    """Eq. (2): exponentiate the total causal NLL per whitespace-delimited word.

    Prefix BOS (or EOS as the start marker) so GPT-2 also scores the first
    subword. Without either marker, the first subword has no target loss.
    """
    word_count = len(text.split())
    if not word_count:
        return math.inf
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    inputs = {key: encoded[key] for key in ("input_ids", "attention_mask") if key in encoded}
    token_count = inputs["input_ids"].shape[-1]
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        bos = getattr(tokenizer, "eos_token_id", None)
    targets = token_count if bos is not None else token_count - 1
    if targets <= 0:
        return math.inf

    import torch

    if bos is not None:
        for key, start in (("input_ids", bos), ("attention_mask", 1)):
            if key in inputs:
                tensor = inputs[key]
                inputs[key] = torch.cat((tensor.new_full((1, 1), start), tensor), dim=-1)
    device = getattr(model, "device", None)
    if device is not None:
        inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        mean_nll = model(**inputs, labels=inputs["input_ids"]).loss.item()
    if not math.isfinite(mean_nll):
        return math.inf
    try:
        return math.exp(mean_nll * targets / word_count)
    except OverflowError:
        return math.inf


def make_fluency_reward(model, tokenizer, ngram_order=1):
    """Bind a causal language model to the trainer's reward callback interface."""
    _validate_ngram_order(ngram_order)

    def fluency_reward(completions, **kwargs):
        texts = map(_completion_text, completions)
        return [fluency_score(text, compute_perplexity(text, model, tokenizer), ngram_order)
                for text in texts]

    return fluency_reward


def fluency_score_v2(text, perplexity, ngram_order=1):
    """Recalibrated Eqs. (2-4) in [0, 1] using PPL * 1e-4 sigmoid scaling.

    diversity * gpt_reward keeps both diversity and low perplexity rewarding,
    so higher PPL always lowers the score (unlike dividing by gpt_reward).
    """
    _validate_ngram_order(ngram_order)
    words = text.split()
    if not words or not math.isfinite(perplexity) or perplexity <= 0:
        return 0.0
    diversity = 0.7 * _ngram_diversity(words, 1) + 0.3 * _ngram_diversity(words, 2)
    gpt_reward = 0.9 / (1.0 + math.exp(min(50.0, perplexity * 1e-4))) + 0.1
    return max(0.0, min(1.0, diversity * gpt_reward))


def make_fluency_reward_v2(model, tokenizer, ngram_order=1):
    def fluency_reward(completions, **kwargs):
        texts = map(_completion_text, completions)
        return [fluency_score_v2(text, compute_perplexity(text, model, tokenizer), ngram_order)
                for text in texts]

    return fluency_reward


def mean_token_accuracy(text, reference):
    """Eq. (6): strict position-wise word matching, over all generated words."""
    words = text.split()
    if not words:
        return 0.0
    return sum(a == b for a, b in zip(words, reference.split())) / len(words)


def make_accuracy_reward(encode, similarity):
    """Eqs. (5–7): add embedding cosine and strict word accuracy."""
    def accuracy_reward(completions, solution, **kwargs):
        if (not isinstance(solution, (list, tuple)) or len(solution) != len(completions)
                or not all(isinstance(text, str) for text in solution)):
            raise ValueError("Expected one solution string per completion")
        cached_encode = lru_cache(maxsize=512)(encode)
        texts = map(_completion_text, completions)
        return [float(similarity(cached_encode(text), cached_encode(reference)))
                + mean_token_accuracy(text, reference) for text, reference in zip(texts, solution)]

    return accuracy_reward


def make_accuracy_reward_v2(encode, similarity):
    """Bounded Eqs. (5-7): mean of clipped cosine and strict word accuracy in [0, 1]."""
    def accuracy_reward(completions, solution, **kwargs):
        if (not isinstance(solution, (list, tuple)) or len(solution) != len(completions)
                or not all(isinstance(text, str) for text in solution)):
            raise ValueError("Expected one solution string per completion")
        cached_encode = lru_cache(maxsize=512)(encode)
        texts = map(_completion_text, completions)
        scores = []
        for text, reference in zip(texts, solution):
            cos = max(0.0, min(1.0, float(similarity(cached_encode(text), cached_encode(reference)))))
            scores.append(0.5 * (cos + mean_token_accuracy(text, reference)))
        return scores

    return accuracy_reward


def _keyword_tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("−", "-")
    return tuple(_KEYWORD_TOKEN.findall(text))


def _numeric_tokens(words):
    return tuple(word for word in words if _DIGIT.search(word))


def keyword_density(text, keywords, encode, similarity, threshold=0.9):
    """Eq. (8): mean synonym occurrence count per distinct reference phrase.

    Exact phrases match directly; a cosine threshold approximates synonyms
    of any candidate length without conflating different numeric tokens.
    """
    words = _keyword_tokens(text)
    references = tuple(dict.fromkeys(filter(None, map(_keyword_tokens, keywords))))
    if not words or not references:
        return 0.0

    # Keep counts of repeated spans. Match every candidate against every
    # reference, not only the first reference or those of the same length.
    longest = min(len(words), max(2, max(map(len, references))))
    occurrences = Counter(words[i:i + n] for n in range(1, longest + 1)
                          for i in range(len(words) - n + 1))
    candidates = [(candidate, count, _numeric_tokens(candidate)) for candidate, count in occurrences.items()]
    matches = 0
    for reference in references:
        numbers = _numeric_tokens(reference)
        for candidate, count, candidate_numbers in candidates:
            if candidate == reference or (
                candidate_numbers == numbers
                and similarity(encode(" ".join(candidate)), encode(" ".join(reference))) >= threshold
            ):
                matches += count
    return matches / len(references)


def make_keywords_reward(encode, similarity, threshold=0.9):
    """Bind an encoder and scalar cosine function to the trainer's reward interface."""
    def keywords_reward(completions, keywords, **kwargs):
        if not isinstance(keywords, (list, tuple)) or len(keywords) != len(completions):
            raise ValueError("Expected one keyword list per completion")
        for row in keywords:
            if not isinstance(row, (list, tuple)) or not all(isinstance(term, str) for term in row):
                raise ValueError("Expected one list of keyword phrases per completion")
        cached_encode = lru_cache(maxsize=512)(encode)
        return [keyword_density(_completion_text(completion), row, cached_encode, similarity, threshold)
                for completion, row in zip(completions, keywords)]

    return keywords_reward


def keyword_density_v2(text, keywords, encode, similarity, threshold=0.9, penalty=0.1):
    """Normalized Eq. (8) in [0, 1] with the original redundancy penalty restored.

    Each distinct reference phrase contributes at most one coverage unit, counted
    from its best-matching n-gram occurrences (exact or CLIP-synonym); extra
    occurrences are penalized by ``penalty`` each, as in the original release.
    """
    words = _keyword_tokens(text)
    references = tuple(dict.fromkeys(filter(None, map(_keyword_tokens, keywords))))
    if not words or not references:
        return 0.0
    occurrences = Counter(words[i:i + n] for n in range(1, min(len(words), 6) + 1)
                          for i in range(len(words) - n + 1))
    by_len = {}
    for candidate, count in occurrences.items():
        by_len.setdefault(len(candidate), []).append(
            (candidate, count, _numeric_tokens(candidate))
        )
    hits = 0
    total_matches = 0
    for reference in references:
        numbers = _numeric_tokens(reference)
        best = 0
        for candidate, count, candidate_numbers in by_len.get(len(reference), []):
            if candidate == reference or (
                candidate_numbers == numbers
                and similarity(encode(" ".join(candidate)), encode(" ".join(reference))) >= threshold
            ):
                best = max(best, count)
        total_matches += best
        if best > 0:
            hits += 1
    coverage = hits / len(references)
    redundancy = penalty * max(0, total_matches - len(references))
    return max(0.0, min(1.0, coverage - redundancy))


def make_keywords_reward_v2(encode, similarity, threshold=0.9, penalty=0.1):
    def keywords_reward(completions, keywords, **kwargs):
        if not isinstance(keywords, (list, tuple)) or len(keywords) != len(completions):
            raise ValueError("Expected one keyword list per completion")
        for row in keywords:
            if not isinstance(row, (list, tuple)) or not all(isinstance(term, str) for term in row):
                raise ValueError("Expected one list of keyword phrases per completion")
        cached_encode = lru_cache(maxsize=512)(encode)
        return [keyword_density_v2(_completion_text(completion), row, cached_encode,
                                   similarity, threshold, penalty)
                for completion, row in zip(completions, keywords)]

    return keywords_reward


def main() -> int:
    from .train_navigation import main as train_main

    return train_main()


if __name__ == "__main__":
    raise SystemExit(main())
