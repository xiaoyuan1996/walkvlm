"""WalkStream reward math and the sample-major keyword contract used by GRPO."""

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache


# Preserve numeric units and punctuation so fragments cannot match on their own.
_KEYWORD_TOKEN = re.compile(
    r"(?<!\w)[+\-]?(?:\d+(?:[.,:/]\d+)*|[.,]\d+)(?:[^\W\d_]+[^\W_]*)?%?"
    r"|[^\W_]+(?:'[^\W_]+|(?<=\d)[.,:/](?=\d)[^\W_]+)*"
)
_DIGIT = re.compile(r"\d")
_ANSWER_WRAPPER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def completion_text(completion):
    return completion if isinstance(completion, str) else completion[0]["content"]


def simplicity_score(text, target_words=20, max_reward=1.0):
    """Eq. (1): score all word counts without clipping at zero."""
    if target_words <= 0:
        raise ValueError("target_words must be positive")
    return max_reward - ((len(text.split()) - target_words) / target_words) ** 2


def compute_ngram_diversity(text, n=2):
    words = text.split()
    count = len(words) - n + 1
    if count <= 0:
        return 0.0
    return len({tuple(words[i:i + n]) for i in range(count)}) / count


def fluency_score(text, perplexity, ngram_order=1):
    """Eqs. (3–4): use a single order n in D_n / (D_n + PPL)."""
    if not isinstance(ngram_order, int) or ngram_order < 1:
        raise ValueError("ngram_order must be a positive integer")
    if not math.isfinite(perplexity) or perplexity <= 0:
        return 0.0
    diversity = compute_ngram_diversity(text, ngram_order)
    return diversity / (diversity + perplexity)


def compute_perplexity(text, model, tokenizer):
    """Eq. (2): exponentiate the total causal NLL per whitespace-delimited word.

    Start with BOS (or EOS) to include the first subword in the loss.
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


def mean_token_accuracy(text, reference):
    """Eq. (6): exact position-wise matches divided by all generated words."""
    words = text.split()
    if not words:
        return 0.0
    return sum(a == b for a, b in zip(words, reference.split())) / len(words)


def score_accuracy_rows(completions, solution, encode, similarity):
    """Eqs. (5–7): combine embedding cosine and strict word accuracy."""
    if (not isinstance(solution, (list, tuple)) or len(solution) != len(completions)
            or not all(isinstance(text, str) for text in solution)):
        raise ValueError("Expected one solution string per completion")
    cached_encode = lru_cache(maxsize=512)(encode)
    rewards = []
    for completion, reference in zip(completions, solution):
        text = completion_text(completion)
        match = _ANSWER_WRAPPER.fullmatch(reference)
        if match:
            reference = match.group(1)
        rewards.append(float(similarity(cached_encode(text), cached_encode(reference)))
                       + mean_token_accuracy(text, reference))
    return rewards


def clean_keywords(words):
    """Clean a single sample's phrases without splitting them into individual words."""
    if words is None:
        return []
    if isinstance(words, str):
        words = [words]
    if not isinstance(words, (list, tuple)):
        raise TypeError("expected a list of keyword phrases")
    if any(word is not None and not isinstance(word, str) for word in words):
        raise TypeError("each keyword must be a string")
    return list(dict.fromkeys(word.strip() for word in words if word and word.strip()))


def keywords_for_generations(samples, num_generations):
    """Expand [A, B] into [A, A, ..., B, B, ...], one keyword list per completion."""
    rows = []
    for sample in samples:
        if "keywords" in sample:
            words = sample["keywords"]
        else:
            # Older prepared conversations stored the annotations in a user content block.
            prompt = sample["prompt"]
            blocks = prompt[-1].get("content", []) if isinstance(prompt, list) and prompt else []
            words = next((b["keywords"] for b in blocks if isinstance(b, dict) and "keywords" in b), [])
        words = clean_keywords(words)
        rows.extend(words.copy() for _ in range(num_generations))
    return rows


def _keyword_tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("−", "-")
    return tuple(_KEYWORD_TOKEN.findall(text))


def _numeric_tokens(words):
    return tuple(word for word in words if _DIGIT.search(word))


def keyword_density(text, keywords, encode, similarity, threshold=0.9):
    """Eq. (8): mean synonym occurrence count per distinct reference phrase."""
    words = _keyword_tokens(text)
    references = tuple(dict.fromkeys(filter(None, map(_keyword_tokens, keywords))))
    if not words or not references:
        return 0.0

    # Match each reference against all candidate lengths, retaining repeated spans.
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


def score_keyword_rows(completions, keywords, density):
    """Call the density function on only this completion's keyword phrases."""
    if keywords is None:
        return [0.0] * len(completions)
    if len(keywords) != len(completions):
        raise ValueError("expected one keyword list per completion")
    rewards = []
    for completion, row in zip(completions, keywords):
        if not isinstance(row, (list, tuple)):
            raise ValueError("expected one keyword list per completion, not a flat keyword list")
        text, words = completion_text(completion), clean_keywords(row)
        rewards.append(float(density(text, words)) if words and text.strip() else 0.0)
    return rewards
