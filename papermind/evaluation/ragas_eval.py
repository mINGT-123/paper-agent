from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from papermind.config import settings
from papermind.rag.retriever import retrieve_context
from papermind.utils.metrics import jaccard_similarity


@dataclass(slots=True)
class RetrievalEvalResult:
    sample_count: int
    avg_context_recall: float
    avg_context_relevance: float
    ragas_context_recall: float | None = None
    ragas_context_relevance: float | None = None


def _safe_ragas_eval(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import context_recall, context_precision

        ds = Dataset.from_list(rows)
        result = evaluate(dataset=ds, metrics=[context_recall, context_precision])
        data = result.to_pandas().mean(numeric_only=True).to_dict()
        return {
            "context_recall": float(data.get("context_recall", 0.0)),
            "context_relevance": float(data.get("context_precision", 0.0)),
        }
    except Exception:
        return None


def evaluate_retrieval_from_df(
    df: pd.DataFrame,
    collection_name: str,
    top_k: int | None = None,
) -> tuple[RetrievalEvalResult, pd.DataFrame]:
    required_cols = {"question", "reference"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")

    records: list[dict[str, Any]] = []
    ragas_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        question = str(row["question"])
        reference = str(row["reference"])
        source_hint = str(row.get("source_hint", "")).strip() if "source_hint" in df.columns else ""
        row_top_k = int(row.get("top_k", top_k or settings.default_top_k)) if "top_k" in df.columns else (top_k or settings.default_top_k)

        contexts = retrieve_context(
            question,
            collection_name=collection_name,
            top_k=row_top_k,
            source_hint=source_hint or None,
        )
        context_texts = [ctx["content"] for ctx in contexts]
        merged = "\n".join(context_texts)
        retrieved_sources = [str(ctx.get("source", "")) for ctx in contexts]
        source_hit = 1.0
        if source_hint:
            lowered_hint = source_hint.casefold()
            source_hit = 1.0 if any(lowered_hint in s.casefold() for s in retrieved_sources) else 0.0

        recall = jaccard_similarity(reference, merged)
        relevance = max([jaccard_similarity(reference, c) for c in context_texts] or [0.0])

        records.append(
            {
                "question": question,
                "reference": reference,
                "context_recall_heuristic": recall,
                "context_relevance_heuristic": relevance,
                "source_hint": source_hint,
                "source_hit": source_hit,
                "retrieved_sources": " | ".join(retrieved_sources),
            }
        )

        ragas_rows.append(
            {
                "question": question,
                "ground_truth": reference,
                "contexts": context_texts,
                "answer": reference,
            }
        )

    detail_df = pd.DataFrame(records)
    avg_recall = float(detail_df["context_recall_heuristic"].mean()) if not detail_df.empty else 0.0
    avg_rel = float(detail_df["context_relevance_heuristic"].mean()) if not detail_df.empty else 0.0

    ragas_score = _safe_ragas_eval(ragas_rows)
    if ragas_score:
        detail_df["ragas_context_recall"] = ragas_score["context_recall"]
        detail_df["ragas_context_relevance"] = ragas_score["context_relevance"]

    summary = RetrievalEvalResult(
        sample_count=len(detail_df),
        avg_context_recall=round(avg_recall, 4),
        avg_context_relevance=round(avg_rel, 4),
        ragas_context_recall=round(ragas_score["context_recall"], 4) if ragas_score else None,
        ragas_context_relevance=round(ragas_score["context_relevance"], 4) if ragas_score else None,
    )
    return summary, detail_df


def evaluate_retrieval_dataset(
    dataset_path: Path,
    collection_name: str,
    output_path: Path | None = None,
    top_k: int | None = None,
) -> RetrievalEvalResult:
    df = pd.read_csv(dataset_path)
    summary, detail = evaluate_retrieval_from_df(df, collection_name=collection_name, top_k=top_k)

    output_path = output_path or (settings.data_dir / "reports" / "retrieval_eval.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_path, index=False, encoding="utf-8-sig")

    return summary
