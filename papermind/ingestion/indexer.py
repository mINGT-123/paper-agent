from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from langchain_chroma import Chroma
except ImportError:  # pragma: no cover - compatibility path
    from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from papermind.config import settings


def to_documents(chunks: list[dict[str, Any]]) -> list[Document]:
    docs: list[Document] = []
    for chunk in chunks:
        docs.append(
            Document(
                page_content=str(chunk["text"]),
                metadata={
                    "source": str(chunk.get("source", "")),
                    "page": int(chunk.get("page", -1)),
                    "chunk_id": str(chunk.get("chunk_id", "")),
                },
            )
        )
    return docs


def build_vector_store(
    chunks: list[dict[str, Any]],
    collection_name: str,
    persist_dir: Path | None = None,
) -> Chroma:
    if not chunks:
        raise ValueError("No valid chunks to index. Please check PDF parsing and chunk validation results.")

    persist_dir = persist_dir or settings.chroma_dir
    embeddings = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    docs = to_documents(chunks)
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(persist_dir),
        collection_name=collection_name,
    )


def load_vector_store(collection_name: str, persist_dir: Path | None = None) -> Chroma:
    persist_dir = persist_dir or settings.chroma_dir
    embeddings = OllamaEmbeddings(
        model=settings.ollama_embed_model,
        base_url=settings.ollama_base_url,
    )
    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
        collection_name=collection_name,
    )
