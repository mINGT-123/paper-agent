from __future__ import annotations

from pathlib import Path

import pandas as pd

from papermind.config import settings
from papermind.rag.qa import answer_question
from papermind.utils.metrics import keyword_recall


def run_ab_test(
    dataset_path: Path,
    collection_name: str,
    prompt_file: Path,
    prompt_a: str,
    prompt_b: str,
    output_path: Path | None = None,
    top_k: int | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    required_cols = {"question", "reference"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")

    rows: list[dict[str, object]] = []
    for _, item in df.iterrows():
        question = str(item["question"])
        reference = str(item["reference"])

        a = answer_question(
            question=question,
            collection_name=collection_name,
            prompt_version=prompt_a,
            prompt_file=prompt_file,
            top_k=top_k,
        )
        b = answer_question(
            question=question,
            collection_name=collection_name,
            prompt_version=prompt_b,
            prompt_file=prompt_file,
            top_k=top_k,
        )

        rows.append(
            {
                "question": question,
                "reference": reference,
                "a_prompt": prompt_a,
                "a_latency_sec": a["latency_sec"],
                "a_total_tokens_est": a["total_tokens_est"],
                "a_faithfulness_heuristic": keyword_recall(str(a["answer"]), reference),
                "b_prompt": prompt_b,
                "b_latency_sec": b["latency_sec"],
                "b_total_tokens_est": b["total_tokens_est"],
                "b_faithfulness_heuristic": keyword_recall(str(b["answer"]), reference),
            }
        )

    out_df = pd.DataFrame(rows)
    output_path = output_path or (settings.data_dir / "reports" / "ab_test.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return out_df
