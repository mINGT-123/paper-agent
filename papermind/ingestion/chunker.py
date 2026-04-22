from __future__ import annotations

from typing import Any

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # Backward compatibility for older LangChain versions.
    from langchain.text_splitter import RecursiveCharacterTextSplitter


def build_splitter(chunk_size: int = 900, chunk_overlap: int = 150) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    splitter = build_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[dict[str, Any]] = []

    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        split_texts = splitter.split_text(text)
        for c_idx, chunk in enumerate(split_texts):
            chunks.append(
                {
                    "text": chunk,
                    "source": page.get("source", ""),
                    "page": page.get("page", -1),
                    "chunk_id": f"{page.get('source', '')}::p{page.get('page', -1)}::c{c_idx}",
                    "char_count": len(chunk),
                }
            )
    return chunks
