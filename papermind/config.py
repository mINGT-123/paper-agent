from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def _default_chroma_dir() -> Path:
    env_value = os.getenv("PAPERMIND_CHROMA_DIR")
    if env_value:
        return Path(env_value)

    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "PaperMind" / "chroma_db"

    xdg_cache_home = os.getenv("XDG_CACHE_HOME")
    if xdg_cache_home:
        return Path(xdg_cache_home) / "papermind" / "chroma_db"

    return Path.home() / ".cache" / "papermind" / "chroma_db"


@dataclass(slots=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:4b")
    ollama_embed_model: str = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    ollama_timeout_sec: int = int(os.getenv("OLLAMA_TIMEOUT_SEC", "90"))
    ollama_num_predict: int = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
    ollama_retry_num_predict: int = int(os.getenv("OLLAMA_RETRY_NUM_PREDICT", "1536"))
    rag_max_context_chars_per_chunk: int = int(os.getenv("RAG_MAX_CONTEXT_CHARS_PER_CHUNK", "1200"))
    rag_max_total_context_chars: int = int(os.getenv("RAG_MAX_TOTAL_CONTEXT_CHARS", "2200"))
    rag_focus_max_sentences: int = int(os.getenv("RAG_FOCUS_MAX_SENTENCES", "10"))
    enable_ocr_fallback: bool = os.getenv("PAPERMIND_ENABLE_OCR_FALLBACK", "0") in {"1", "true", "True"}
    ocr_languages: str = os.getenv("PAPERMIND_OCR_LANGUAGES", "chi_sim+eng")
    ocr_zoom: float = float(os.getenv("PAPERMIND_OCR_ZOOM", "2.0"))
    disable_vector_store: bool = os.getenv("PAPERMIND_DISABLE_VECTOR_STORE", "0") in {"1", "true", "True"}
    data_dir: Path = Path(os.getenv("PAPERMIND_DATA_DIR", "./data"))
    chroma_dir: Path = _default_chroma_dir()
    default_collection: str = os.getenv("PAPERMIND_DEFAULT_COLLECTION", "top_papers")
    default_top_k: int = int(os.getenv("PAPERMIND_DEFAULT_TOP_K", "4"))


settings = Settings()
