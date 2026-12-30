"""Reward metadata for the archived LR trainer; no model or dataset dependencies."""


def require_single_prompt(batch_size):
    # The trainer generates one prompt at a time and repeats its visual patches
    # for every sampled completion. It does not batch distinct prompts.
    if batch_size != 1:
        raise ValueError(
            "The archived WalkVLM-LR trainer requires per-device batch size 1 "
            f"(got {batch_size}); multiple generations of that prompt are supported."
        )


def _sample_keywords(example):
    if "keywords" in example:
        terms = example["keywords"]
    else:
        # The old LR conversation builder stored the list on a content block
        # of the last user message rather than in a dataset column.
        prompt = example["prompt"]
        content = prompt[-1].get("content", []) if isinstance(prompt, list) and prompt else []
        terms = next((block["keywords"] for block in content
                      if isinstance(block, dict) and "keywords" in block), [])
    if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
        raise ValueError("Expected a list of non-empty keyword strings for each prompt")
    return terms


def expand_reward_inputs(examples, num_generations):
    """Expand complete keyword lists and references in prompt-major generation order."""
    kwargs = {key: [example[key] for example in examples for _ in range(num_generations)]
              for key in examples[0] if key not in ("prompt", "completion", "keywords")}
    kwargs["keywords"] = [list(terms) for terms in map(_sample_keywords, examples)
                          for _ in range(num_generations)]
    return kwargs
