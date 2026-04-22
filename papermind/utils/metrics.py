from __future__ import annotations

import re
from collections import Counter


def rough_token_count(text: str) -> int:
    # Lightweight estimator for local benchmarking.
    if not text:
        return 0
    return max(1, int(len(text) / 2))


def jaccard_similarity(a: str, b: str) -> float:
    def _mixed_tokens(text: str) -> set[str]:
        lowered = text.lower()
        word_tokens = set(re.findall(r"[a-z0-9_\-]{2,}", lowered))

        cjk_chars = [ch for ch in lowered if "\u4e00" <= ch <= "\u9fff"]
        cjk_tokens: set[str] = set(cjk_chars)
        cjk_tokens.update(
            "".join(cjk_chars[i : i + 2])
            for i in range(len(cjk_chars) - 1)
        )

        return word_tokens | cjk_tokens

    a_tokens = _mixed_tokens(a)
    b_tokens = _mixed_tokens(b)
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    inter = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    return inter / union


def keyword_recall(answer: str, reference: str) -> float:
    ref_tokens = re.findall(r"[\w\u4e00-\u9fff]+", reference.lower())
    if not ref_tokens:
        return 0.0
    top = [tok for tok, _ in Counter(ref_tokens).most_common(20)]
    if not top:
        return 0.0
    hit = sum(1 for tok in top if tok in answer.lower())
    return hit / len(top)
