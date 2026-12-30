"""Resolve explicit keyword annotations separately from optional text heuristics."""

import re


STOPWORDS = set('a an and are at be by for from in into is it of on or the to with this that there here'.split())
LABEL_FIELDS = ('keywords', 'keyword', 'tags', 'tag')
TEXT_FIELDS = ('reminder', 'alter', 'answer', 'caption', 'query')
MODES = ('annotated', 'annotated_or_text')


def resolve_keywords(example, mode='annotated'):
    """Return (phrases, source field). Inferred sources are prefixed with 'text:'."""
    if mode not in MODES:
        raise ValueError('keyword_source must be one of: ' + ', '.join(MODES))
    for field in LABEL_FIELDS:
        value = example.get(field)
        if value is None:
            continue
        if isinstance(value, str):
            value = re.split(r'[#;,，；、/|\n\t]+', value)
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f'{field} must be a string or a list of strings')
        # A list item is one annotation, including multi-word phrases such as 'five steps'.
        phrases = list(dict.fromkeys(item.strip() for item in value if item.strip()))
        if phrases:
            return phrases, field
    if mode == 'annotated_or_text':
        for field in TEXT_FIELDS:
            text = example.get(field)
            if not isinstance(text, str) or not text.strip():
                continue
            tokens = re.findall(r'[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9_-]{2,}', text.lower())
            phrases = list(dict.fromkeys(t for t in tokens if t not in STOPWORDS))[:12]
            if phrases:
                return phrases, 'text:' + field
        raise ValueError('no usable keyword annotations or reference text for inference')
    raise ValueError('missing nonempty keyword annotations; use an annotated split or explicitly set '
                     '--keyword_source annotated_or_text for a heuristic baseline')
