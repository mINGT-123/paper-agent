from __future__ import annotations

import json
from pathlib import Path

import click

from papermind.config import settings
from papermind.evaluation.ab_test import run_ab_test
from papermind.evaluation.ragas_eval import evaluate_retrieval_dataset
from papermind.ingestion.chunker import chunk_pages
from papermind.ingestion.indexer import build_vector_store
from papermind.ingestion.parser import parse_pdf_dir
from papermind.ingestion.validator import validate_chunks
from papermind.rag.prompt_manager import PromptManager
from papermind.rag.qa import answer_question
from papermind.utils.io import write_jsonl


@click.group()
def main() -> None:
    """PaperMind CLI."""


@main.command("list-prompts")
@click.option("--prompt-file", type=click.Path(path_type=Path), default=Path("prompts/prompt_versions.yaml"))
def list_prompts(prompt_file: Path) -> None:
    pm = PromptManager(prompt_file=prompt_file)
    for name in pm.list_versions():
        click.echo(name)


@main.command("ingest")
@click.option("--pdf-dir", type=click.Path(path_type=Path), default=Path("data/pdfs"))
@click.option("--collection", default=settings.default_collection, show_default=True)
@click.option("--chunk-size", default=900, show_default=True, type=int)
@click.option("--chunk-overlap", default=150, show_default=True, type=int)
def ingest(pdf_dir: Path, collection: str, chunk_size: int, chunk_overlap: int) -> None:
    pages = parse_pdf_dir(pdf_dir)
    empty_pages = sum(1 for p in pages if int(p.get("is_empty_page", 0)) == 1)
    ocr_attempted = sum(1 for p in pages if int(p.get("ocr_attempted", 0)) == 1)
    ocr_success = sum(1 for p in pages if int(p.get("ocr_success", 0)) == 1)
    ocr_failed = max(0, ocr_attempted - ocr_success)
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    accepted, rejected = validate_chunks(chunks)

    processed_dir = settings.data_dir / "processed"
    write_jsonl(processed_dir / "accepted_chunks.jsonl", accepted)
    write_jsonl(processed_dir / "rejected_chunks.jsonl", rejected)

    vector_store_built = False
    vector_store_error = ""
    if settings.disable_vector_store:
        click.echo("Vector store disabled via PAPERMIND_DISABLE_VECTOR_STORE; skipped vector index build.")
    elif accepted:
        try:
            build_vector_store(accepted, collection_name=collection)
            vector_store_built = True
        except Exception as exc:  # noqa: BLE001
            vector_store_error = str(exc)
            click.echo(
                "Warning: vector index build failed; lexical fallback retrieval will remain available. "
                f"error={vector_store_error}"
            )
    else:
        click.echo("No valid chunks after validation; skipped vector index build.")

    if empty_pages:
        click.echo(
            f"Warning: {empty_pages} page(s) extracted as empty text. "
            "These pages are likely scanned images and may require OCR preprocessing."
        )
    if ocr_attempted:
        click.echo(
            f"OCR fallback attempted on {ocr_attempted} empty page(s): "
            f"success={ocr_success}, failed={ocr_failed}."
        )

    click.echo(
        json.dumps(
            {
                "pages": len(pages),
                "pages_empty_text": empty_pages,
                "ocr_attempted": ocr_attempted,
                "ocr_success": ocr_success,
                "ocr_failed": ocr_failed,
                "chunks_total": len(chunks),
                "chunks_accepted": len(accepted),
                "chunks_rejected": len(rejected),
                "collection": collection,
                "vector_store_built": vector_store_built,
                "vector_store_error": vector_store_error,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@main.command("ask")
@click.option("--question", required=True)
@click.option("--collection", default=settings.default_collection, show_default=True)
@click.option("--prompt-version", default="baseline", show_default=True)
@click.option("--prompt-file", type=click.Path(path_type=Path), default=Path("prompts/prompt_versions.yaml"))
@click.option("--top-k", default=settings.default_top_k, type=int, show_default=True)
@click.option("--source-hint", default="", help="Optional source filename keyword, e.g. 开题报告")
def ask(question: str, collection: str, prompt_version: str, prompt_file: Path, top_k: int, source_hint: str) -> None:
    result = answer_question(
        question=question,
        collection_name=collection,
        prompt_version=prompt_version,
        prompt_file=prompt_file,
        top_k=top_k,
        source_hint=source_hint or None,
    )
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@main.command("evaluate-retrieval")
@click.option("--dataset", "dataset_path", type=click.Path(path_type=Path), required=True)
@click.option("--collection", default=settings.default_collection, show_default=True)
@click.option("--top-k", default=settings.default_top_k, type=int, show_default=True)
@click.option("--output", "output_path", type=click.Path(path_type=Path), default=None)
def evaluate_retrieval(dataset_path: Path, collection: str, top_k: int, output_path: Path | None) -> None:
    summary = evaluate_retrieval_dataset(
        dataset_path=dataset_path,
        collection_name=collection,
        output_path=output_path,
        top_k=top_k,
    )
    click.echo(
        f"samples={summary.sample_count}, avg_context_recall={summary.avg_context_recall}, "
        f"avg_context_relevance={summary.avg_context_relevance}"
    )
    if summary.ragas_context_recall is not None and summary.ragas_context_relevance is not None:
        click.echo(
            f"ragas_context_recall={summary.ragas_context_recall}, "
            f"ragas_context_relevance={summary.ragas_context_relevance}"
        )


@main.command("ab-test")
@click.option("--dataset", "dataset_path", type=click.Path(path_type=Path), required=True)
@click.option("--collection", default=settings.default_collection, show_default=True)
@click.option("--prompt-file", type=click.Path(path_type=Path), default=Path("prompts/prompt_versions.yaml"))
@click.option("--a", "prompt_a", required=True)
@click.option("--b", "prompt_b", required=True)
@click.option("--top-k", default=settings.default_top_k, type=int, show_default=True)
@click.option("--output", "output_path", type=click.Path(path_type=Path), default=None)
def ab_test(
    dataset_path: Path,
    collection: str,
    prompt_file: Path,
    prompt_a: str,
    prompt_b: str,
    top_k: int,
    output_path: Path | None,
) -> None:
    out_df = run_ab_test(
        dataset_path=dataset_path,
        collection_name=collection,
        prompt_file=prompt_file,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        output_path=output_path,
        top_k=top_k,
    )

    summary = {
        "rows": len(out_df),
        "a_avg_latency": round(float(out_df["a_latency_sec"].mean()), 4),
        "b_avg_latency": round(float(out_df["b_latency_sec"].mean()), 4),
        "a_avg_tokens": round(float(out_df["a_total_tokens_est"].mean()), 2),
        "b_avg_tokens": round(float(out_df["b_total_tokens_est"].mean()), 2),
        "a_avg_faithfulness": round(float(out_df["a_faithfulness_heuristic"].mean()), 4),
        "b_avg_faithfulness": round(float(out_df["b_faithfulness_heuristic"].mean()), 4),
    }
    click.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@main.command("pipeline")
@click.option("--pdf-dir", type=click.Path(path_type=Path), default=Path("data/pdfs"))
@click.option("--dataset", "dataset_path", type=click.Path(path_type=Path), required=True)
@click.option("--collection", default=settings.default_collection, show_default=True)
@click.option("--prompt-file", type=click.Path(path_type=Path), default=Path("prompts/prompt_versions.yaml"))
@click.option("--a", "prompt_a", default="baseline", show_default=True)
@click.option("--b", "prompt_b", default="cot", show_default=True)
def pipeline(
    pdf_dir: Path,
    dataset_path: Path,
    collection: str,
    prompt_file: Path,
    prompt_a: str,
    prompt_b: str,
) -> None:
    ctx = click.get_current_context()
    ctx.invoke(ingest, pdf_dir=pdf_dir, collection=collection, chunk_size=900, chunk_overlap=150)
    ctx.invoke(evaluate_retrieval, dataset_path=dataset_path, collection=collection, top_k=settings.default_top_k, output_path=None)
    ctx.invoke(
        ab_test,
        dataset_path=dataset_path,
        collection=collection,
        prompt_file=prompt_file,
        prompt_a=prompt_a,
        prompt_b=prompt_b,
        top_k=settings.default_top_k,
        output_path=None,
    )


if __name__ == "__main__":
    main()
