from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

from papermind.config import settings
from papermind.ingestion.indexer import load_vector_store


LOW_VALUE_HINTS = [
    "评分表",
    "评审项目",
    "导师（或导师组）对本题的评价",
    "评审小组",
    "签字",
    "工作量估计",
    "起止日期",
    "阶段成果形式",
    "score sheet",
    "review criteria",
    "evaluation form",
    "signature",
    "review committee",
]

QUERY_EXPANSIONS = {
    "研究内容": {"研究内容", "主要内容", "研究方案", "实施方案", "技术路线"},
    "主要内容": {"研究内容", "主要内容", "研究方案", "技术路线"},
    "技术路线": {"技术路线", "研究方案", "实施方案"},
    "研究目的": {"研究目的", "研究目标", "目的", "目标"},
    "研究目标": {"研究目标", "研究目的", "目的", "目标", "预期目标"},
    "预期成果": {"预期成果", "预期目标", "预期达到", "阶段成果"},
    "实施方案": {"实施方案", "研究方案", "技术路线"},
    "开题报告": {"开题报告", "选题报告"},
    "作者": {"作者", "姓名"},
    "方法": {"方法", "模型", "框架"},
    "创新点": {"创新点", "贡献", "核心创新"},
    "结论": {"结论", "总结", "可行性分析"},
    "可行性分析": {"可行性分析", "可行性", "应用前景"},
    "摘要": {"摘要", "abstract"},
    "method": {"method", "methods", "approach", "framework", "model"},
    "methods": {"method", "methods", "approach", "framework", "model"},
    "contribution": {"contribution", "contributions", "novelty", "innovation"},
    "contributions": {"contribution", "contributions", "novelty", "innovation"},
    "objective": {"objective", "goal", "aim", "purpose"},
    "aim": {"objective", "goal", "aim", "purpose"},
    "purpose": {"objective", "goal", "aim", "purpose"},
    "result": {"result", "results", "finding", "findings", "outcome"},
    "results": {"result", "results", "finding", "findings", "outcome"},
    "conclusion": {"conclusion", "conclusions", "summary"},
    "abstract": {"abstract", "summary"},
    "author": {"author", "authors", "name"},
    "authors": {"author", "authors", "name"},
    "feasibility": {"feasibility", "practicality", "viability"},
    "implementation": {"implementation", "plan", "pipeline", "workflow"},
}

SECTION_CUES = [
    "研究内容",
    "研究目的",
    "研究目标",
    "技术路线",
    "主要内容",
    "结论",
    "摘要",
    "目的",
    "预期成果",
    "实施方案",
    "可行性分析",
    "abstract",
    "introduction",
    "method",
    "methods",
    "approach",
    "framework",
    "results",
    "conclusion",
    "objective",
    "aim",
]


def _normalize_text(text: str) -> str:
    return text.strip().casefold()


def _compact_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", _normalize_text(text))


def _contains_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _contains_english(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def _infer_source_hint(question: str) -> str | None:
    patterns = [
        r"《([^》]{2,80})》",
        r"[\"']([^\"']{2,80})(?:\.pdf)?[\"']",
    ]
    for pattern in patterns:
        match = re.search(pattern, question)
        if match:
            return match.group(1).strip()

    if "开题报告" in question:
        return "开题报告"
    if "选题报告" in question:
        return "选题报告"

    return None


def _source_matches(source: str, hint: str) -> bool:
    source_norm = _compact_text(source)
    hint_norm = _compact_text(hint)
    return bool(hint_norm and hint_norm in source_norm)


def _doc_key(doc: Any) -> str:
    chunk_id = str(doc.metadata.get("chunk_id", "")).strip()
    if chunk_id:
        return chunk_id
    return f"{doc.metadata.get('source', '')}::{doc.metadata.get('page', -1)}::{hash(doc.page_content)}"


def _load_hint_docs_from_jsonl(effective_hint: str, limit: int) -> list[Any]:
    jsonl_path = settings.data_dir / "processed" / "accepted_chunks.jsonl"
    if not jsonl_path.exists():
        return []

    docs: list[Any] = []
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                source = str(row.get("source", ""))
                if effective_hint and not _source_matches(source, effective_hint):
                    continue

                docs.append(
                    SimpleNamespace(
                        page_content=str(row.get("text", "")),
                        metadata={
                            "source": source,
                            "page": row.get("page", -1),
                            "chunk_id": row.get("chunk_id", ""),
                        },
                    )
                )
                if len(docs) >= limit:
                    break
    except Exception:
        return []

    return docs


def _query_terms(question: str) -> set[str]:
    lowered = question.lower()
    terms: set[str] = set(re.findall(r"[a-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,8}", lowered))
    for trigger, extra_terms in QUERY_EXPANSIONS.items():
        if trigger in lowered or trigger in question:
            terms.update(extra_terms)
    return terms


def _is_low_value_chunk(doc: Any) -> bool:
    compact = _compact_text(str(doc.page_content or ""))
    return any(_compact_text(hint) in compact for hint in LOW_VALUE_HINTS)


def _split_segments(text: str) -> list[str]:
    if not text.strip():
        return []
    segments = re.split(r"(?<=[。！？.!?])|\n+", text)
    return [segment.strip() for segment in segments if segment.strip()]


def _candidate_snippets(text: str) -> list[str]:
    snippets = _split_segments(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for idx in range(len(lines)):
        window = "\n".join(lines[idx : idx + 3]).strip()
        if window:
            snippets.append(window)

    deduped: list[str] = []
    seen: set[str] = set()
    for snippet in snippets:
        compact = _compact_text(snippet)
        if not compact or compact in seen:
            continue
        seen.add(compact)
        deduped.append(snippet)
    return deduped


def _lexical_score(question: str, doc: Any, source_hint: str = "") -> int:
    terms = _query_terms(question)
    if not terms:
        return 0

    source = str(doc.metadata.get("source", ""))
    content = str(doc.page_content or "")
    source_compact = _compact_text(source)
    content_compact = _compact_text(content)
    haystack_compact = f"{source_compact}\n{content_compact}"

    score = 0
    for term in terms:
        term_compact = _compact_text(term)
        if not term_compact:
            continue
        if term_compact in content_compact:
            score += 3
        elif term_compact in haystack_compact:
            score += 2
        if term_compact in source_compact:
            score += 3

    if _contains_chinese(question):
        content_terms = set(re.findall(r"[\u4e00-\u9fff]{2,8}", content))
        score += len({term for term in terms if term in content_terms}) * 2

    if _contains_english(question):
        content_terms_en = set(re.findall(r"[a-z0-9_\-]{3,}", content.lower()))
        score += len({term for term in terms if term.lower() in content_terms_en}) * 2

    question_lower = question.lower()
    content_lower = content.lower()
    for cue in SECTION_CUES:
        if cue in question_lower or cue in question:
            if cue in content_lower or cue in content:
                score += 6

    if source_hint and _source_matches(source, source_hint):
        score += 12

    page = int(doc.metadata.get("page", -1))
    if source_hint and page in {1, 2, 3, 4, 15, 16}:
        score += 1

    if _is_low_value_chunk(doc):
        score -= 8

    return score


def _segment_score(segment: str, question: str, source_hint: str = "") -> int:
    doc = SimpleNamespace(page_content=segment, metadata={"source": source_hint, "page": -1, "chunk_id": ""})
    score = _lexical_score(question, doc, source_hint=source_hint)

    question_lower = question.lower()
    segment_lower = segment.lower()
    if ("作者" in question) or ("姓名" in question) or ("author" in question_lower):
        if any(marker in segment_lower for marker in ["author", "authors", "name"]) or any(
            marker in segment for marker in ["姓名", "作者"]
        ):
            score += 8

    if any(marker in question_lower for marker in ["objective", "aim", "purpose"]) or any(
        marker in question for marker in ["研究目的", "研究目标"]
    ):
        if any(marker in segment_lower for marker in ["objective", "aim", "purpose", "in this study"]) or any(
            marker in segment for marker in ["研究目的", "研究目标", "本课题致力于"]
        ):
            score += 8

    if ("实施方案" in question) or ("implementation" in question_lower) or ("plan" in question_lower):
        if ("实施方案" in segment) or any(marker in segment_lower for marker in ["implementation", "plan", "workflow"]):
            score += 8

    if ("可行性分析" in question) or ("feasibility" in question_lower):
        if ("可行性分析" in segment) or ("feasibility" in segment_lower):
            score += 8

    return score


def _focus_content(question: str, doc: Any, source_hint: str = "") -> str:
    text = str(doc.page_content or "").strip()
    snippets = _candidate_snippets(text)
    if len(snippets) <= 2:
        return text

    scored_snippets = [(snippet, _segment_score(snippet, question, source_hint=source_hint)) for snippet in snippets]
    scored_snippets = [pair for pair in scored_snippets if pair[1] > 0]
    if not scored_snippets:
        return text

    scored_snippets.sort(key=lambda pair: pair[1], reverse=True)
    picked: list[str] = []
    for snippet, _ in scored_snippets[:3]:
        if snippet not in picked:
            picked.append(snippet)

    focused = "\n".join(picked)
    question_lower = question.lower()
    if ("作者" in question) or ("姓名" in question) or ("author" in question_lower):
        return focused if focused else text
    return focused if len(focused) >= 40 else text


def _load_lexical_docs_from_jsonl(question: str, limit: int, source_hint: str = "") -> list[Any]:
    jsonl_path = settings.data_dir / "processed" / "accepted_chunks.jsonl"
    if not jsonl_path.exists():
        return []

    candidates: list[Any] = []

    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                source = str(row.get("source", ""))
                if source_hint and not _source_matches(source, source_hint):
                    continue

                candidates.append(
                    SimpleNamespace(
                        page_content=str(row.get("text", "")),
                        metadata={
                            "source": source,
                            "page": row.get("page", -1),
                            "chunk_id": row.get("chunk_id", ""),
                        },
                    )
                )
    except Exception:
        return []

    scored = [(doc, _lexical_score(question, doc, source_hint=source_hint)) for doc in candidates]
    scored = [pair for pair in scored if pair[1] > 0]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _ in scored[:limit]]


def retrieve_context(
    question: str,
    collection_name: str,
    top_k: int | None = None,
    source_hint: str | None = None,
) -> list[dict[str, Any]]:
    top_k = top_k or settings.default_top_k
    fetch_k = max(top_k, top_k * 6)
    vector_store = None
    vector_store_error = ""
    if settings.disable_vector_store:
        vector_store_error = "vector_store_disabled"
    else:
        try:
            vector_store = load_vector_store(collection_name=collection_name)
        except Exception as exc:  # noqa: BLE001
            vector_store_error = str(exc)

    inferred_hint = _infer_source_hint(question)
    effective_hint = (source_hint or "").strip() or inferred_hint or ""

    docs: list[Any] = []
    seen: set[str] = set()

    def _add_docs(candidates: list[Any]) -> None:
        for candidate in candidates:
            key = _doc_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            docs.append(candidate)

    if effective_hint:
        _add_docs(_load_hint_docs_from_jsonl(effective_hint=effective_hint, limit=fetch_k * 8))
        _add_docs(_load_lexical_docs_from_jsonl(question=question, limit=fetch_k * 6, source_hint=effective_hint))

    if vector_store is not None:
        try:
            _add_docs(vector_store.similarity_search(question, k=fetch_k))
            if effective_hint:
                _add_docs(vector_store.similarity_search(effective_hint, k=fetch_k))
        except Exception as exc:  # noqa: BLE001
            vector_store_error = str(exc)
            vector_store = None

    _add_docs(_load_lexical_docs_from_jsonl(question=question, limit=fetch_k * 4, source_hint=""))

    filtered: list[Any] = docs
    retrieval_mode = "semantic" if vector_store_error == "" else "lexical_fallback"
    if effective_hint:
        hinted = [doc for doc in docs if _source_matches(str(doc.metadata.get("source", "")), effective_hint)]
        if hinted:
            filtered = hinted
            retrieval_mode = "source_hint_filtered" if vector_store_error == "" else "source_hint_lexical_fallback"
        else:
            retrieval_mode = "source_hint_fallback" if vector_store_error == "" else "source_hint_lexical_fallback"

    filtered = [doc for doc in filtered if not _is_low_value_chunk(doc)] or filtered
    reranked = list(enumerate(filtered))
    reranked.sort(
        key=lambda pair: (_lexical_score(question, pair[1], source_hint=effective_hint), -pair[0]),
        reverse=True,
    )
    docs = [doc for _, doc in reranked[:top_k]]

    rows: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        focused_content = _focus_content(question, doc, source_hint=effective_hint)
        rows.append(
            {
                "rank": idx + 1,
                "content": focused_content,
                "raw_content": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", -1),
                "chunk_id": doc.metadata.get("chunk_id", ""),
                "retrieval_mode": retrieval_mode,
                "source_hint": effective_hint,
                "rerank_score": _lexical_score(question, doc, source_hint=effective_hint),
                "vector_store_error": vector_store_error,
            }
        )
    return rows
