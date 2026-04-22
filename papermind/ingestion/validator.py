from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ValidationThreshold:
    min_chars: int = 120
    min_alpha_ratio: float = 0.15
    max_reference_hint_ratio: float = 0.45
    max_noisy_char_ratio: float = 0.3


REFERENCE_HINTS = ["references", "参考文献", "et al.", "doi", "arxiv"]
ADMIN_SECTION_HINTS = [
    "评分表",
    "评审项目",
    "权重",
    "导师（或导师组）对本题的评价",
    "评审小组",
    "签字",
    "工作量估计",
    "起止日期",
    "阶段成果形式",
]


def _alpha_ratio(text: str) -> float:
    if not text:
        return 0.0
    alpha_count = sum(1 for ch in text if ch.isalpha())
    return alpha_count / max(1, len(text))


def _reference_hint_ratio(text: str) -> float:
    if not text:
        return 0.0
    lowered = text.lower()
    hits = sum(lowered.count(h.lower()) for h in REFERENCE_HINTS)
    return hits / max(1, len(re.findall(r"\w+", lowered)))


def _noisy_char_ratio(text: str) -> float:
    if not text:
        return 1.0

    keep_re = re.compile(r"[\w\u4e00-\u9fff\s，。！？；：“”‘’（）()\[\]{}<>《》—…,.!?;:'\-_/\\@#%&*+=|~`$]")
    noisy = sum(1 for ch in text if not keep_re.match(ch))
    return noisy / max(1, len(text))


def _digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    digit_count = sum(1 for ch in text if ch.isdigit())
    return digit_count / max(1, len(text))


def _short_line_ratio(text: str) -> float:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    short_lines = sum(1 for line in lines if len(line) <= 12)
    return short_lines / len(lines)


def _admin_hint_count(text: str) -> int:
    lowered = text.casefold()
    return sum(1 for hint in ADMIN_SECTION_HINTS if hint.casefold() in lowered)


def validate_chunks(
    chunks: list[dict[str, Any]],
    threshold: ValidationThreshold | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    threshold = threshold or ValidationThreshold()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for chunk in chunks:
        text = str(chunk.get("text", "")).strip()
        alpha_ratio = _alpha_ratio(text)
        ref_ratio = _reference_hint_ratio(text)
        noisy_ratio = _noisy_char_ratio(text)
        digit_ratio = _digit_ratio(text)
        short_line_ratio = _short_line_ratio(text)
        admin_hint_count = _admin_hint_count(text)
        reason = None

        if len(text) < threshold.min_chars:
            reason = "too_short"
        elif noisy_ratio > threshold.max_noisy_char_ratio:
            reason = "noisy_text"
        elif alpha_ratio < threshold.min_alpha_ratio:
            reason = "low_alpha_ratio"
        elif ref_ratio > threshold.max_reference_hint_ratio:
            reason = "reference_like"
        elif admin_hint_count >= 2:
            reason = "administrative_page"
        elif admin_hint_count >= 1 and short_line_ratio >= 0.45 and digit_ratio >= 0.06:
            reason = "administrative_page"

        row = {
            **chunk,
            "alpha_ratio": round(alpha_ratio, 4),
            "reference_hint_ratio": round(ref_ratio, 4),
            "noisy_char_ratio": round(noisy_ratio, 4),
            "digit_ratio": round(digit_ratio, 4),
            "short_line_ratio": round(short_line_ratio, 4),
            "admin_hint_count": admin_hint_count,
        }
        if reason:
            row["reject_reason"] = reason
            rejected.append(row)
        else:
            accepted.append(row)

    return accepted, rejected
