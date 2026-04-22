from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz

from papermind.config import settings


_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_extracted_text(text: str) -> str:
    """Normalize PDF extracted text to reduce prompt-breaking artifacts."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\ufeff", "").replace("\x00", "")
    normalized = _CTRL_CHARS_RE.sub("", normalized)

    # Collapse long blank regions common in OCR/noisy extraction results.
    normalized = _MULTI_BLANK_LINES_RE.sub("\n\n", normalized)

    # Remove zero-width and replacement artifacts that often indicate decoding issues.
    normalized = (
        normalized.replace("\u200b", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\ufffd", "")
    )

    return normalized.strip()


def _ocr_page_with_pytesseract(page: fitz.Page) -> tuple[str, str | None]:
    try:
        import pytesseract
        from PIL import Image
    except Exception:
        return "", "ocr_dependency_missing"

    try:
        zoom = settings.ocr_zoom
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        ocr_text = pytesseract.image_to_string(image, lang=settings.ocr_languages)
        return clean_extracted_text(ocr_text), None
    except Exception as exc:  # noqa: BLE001
        return "", f"ocr_failed:{exc}"


def parse_pdf_text(pdf_path: Path) -> list[dict[str, str | int]]:
    pages: list[dict[str, Any]] = []
    with fitz.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            text = clean_extracted_text(raw_text)
            ocr_attempted = 0
            ocr_success = 0
            ocr_error = ""

            if (not text) and settings.enable_ocr_fallback:
                ocr_attempted = 1
                ocr_text, error = _ocr_page_with_pytesseract(page)
                if ocr_text:
                    text = ocr_text
                    ocr_success = 1
                elif error:
                    ocr_error = error

            pages.append(
                {
                    "source": str(pdf_path),
                    "page": idx,
                    "text": text,
                    "char_count": len(text),
                    "is_empty_page": int(len(text) == 0),
                    "ocr_attempted": ocr_attempted,
                    "ocr_success": ocr_success,
                    "ocr_error": ocr_error,
                }
            )
    return pages


def parse_pdf_dir(pdf_dir: Path) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        rows.extend(parse_pdf_text(pdf_path))
    return rows
