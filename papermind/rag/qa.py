from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import re
import time
from pathlib import Path
from typing import Any

from langchain_ollama import ChatOllama

from papermind.config import settings
from papermind.ingestion.parser import clean_extracted_text
from papermind.rag.prompt_manager import PromptManager
from papermind.rag.retriever import retrieve_context
from papermind.utils.metrics import rough_token_count


def _is_chinese_query(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _answer_language(question: str) -> str:
    return "zh" if _is_chinese_query(question) else "en"


def _tokenize_for_match(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_\-]+|[\u4e00-\u9fff]{1,8}", text.lower()))


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"[。！？；.!?;\n]", text)
    out: list[str] = []
    for part in parts:
        sentence = re.sub(r"\s+", " ", part).strip(" -—:：;；,.，")
        if len(sentence) >= 12 or len(sentence.split()) >= 4:
            out.append(sentence)
    return out


def _select_relevant_snippets(question: str, context_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q_tokens = _tokenize_for_match(question)
    candidates: list[dict[str, Any]] = []

    structural_cues = [
        "研究",
        "方法",
        "结果",
        "结论",
        "技术路线",
        "主要",
        "目的",
        "内容",
        "method",
        "methods",
        "result",
        "results",
        "conclusion",
        "objective",
        "aim",
        "abstract",
        "framework",
    ]

    for row in context_rows:
        content = clean_extracted_text(str(row.get("content", "")))
        for sentence in _split_sentences(content):
            s_tokens = _tokenize_for_match(sentence)
            overlap = len(q_tokens & s_tokens)

            bonus = 0
            sentence_lower = sentence.lower()
            if any(k in sentence for k in structural_cues[:8]) or any(k in sentence_lower for k in structural_cues[8:]):
                bonus += 1

            score = overlap + bonus
            if score <= 0:
                continue

            candidates.append(
                {
                    "score": score,
                    "sentence": sentence,
                    "source": row.get("source", ""),
                    "page": row.get("page", -1),
                }
            )

    candidates.sort(key=lambda x: int(x["score"]), reverse=True)
    max_sentences = max(1, settings.rag_focus_max_sentences)

    dedup: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        key = str(item["sentence"])
        if key in seen:
            continue
        seen.add(key)
        dedup.append(item)
        if len(dedup) >= max_sentences:
            break

    return dedup


def _build_context_block(question: str, context_rows: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    max_chars = settings.rag_max_context_chars_per_chunk
    max_total = settings.rag_max_total_context_chars

    snippets = _select_relevant_snippets(question=question, context_rows=context_rows)
    if snippets:
        total = 0
        for idx, item in enumerate(snippets, start=1):
            sent = str(item["sentence"])[:280]
            line = f"[S{idx}] source={item['source']} page={item['page']}\n{sent}"
            if max_total > 0 and total + len(line) > max_total:
                break
            blocks.append(line)
            total += len(line)

        if blocks:
            return "\n\n".join(blocks)

    total = 0
    for row in context_rows:
        content = clean_extracted_text(str(row["content"]))
        if max_chars > 0 and len(content) > max_chars:
            content = content[:max_chars].rstrip() + "\n...[truncated]"
        line = f"[R{row['rank']}] source={row['source']} page={row['page']}\n{content}"
        if max_total > 0 and total + len(line) > max_total:
            break
        blocks.append(line)
        total += len(line)
    return "\n\n".join(blocks)


def _build_generation_style_instruction(question: str) -> str:
    if _answer_language(question) == "zh":
        return (
            "\n\n写作要求：\n"
            "1) 使用1-2段连贯自然语言回答，不要只罗列关键词。\n"
            "2) 必须基于给定上下文，不编造。\n"
            "3) 若证据不足，明确说明缺失点。\n"
            "4) 默认跟随提问语言作答。"
        )
    return (
        "\n\nWriting requirements:\n"
        "1) Answer in 1-2 coherent paragraphs instead of keyword lists.\n"
        "2) Use only the provided context and do not fabricate facts.\n"
        "3) If evidence is insufficient, say so explicitly.\n"
        "4) By default, answer in the same language as the question."
    )


def _is_visible_answer(text: str) -> bool:
    if not text:
        return False
    cleaned = clean_extracted_text(text)
    return bool(re.search(r"[A-Za-z0-9\u4e00-\u9fff]", cleaned))


def _generate_natural_fallback_answer(question: str, context_rows: list[dict[str, Any]]) -> str:
    snippets = _select_relevant_snippets(question=question, context_rows=context_rows)[:6]
    if not snippets:
        return ""

    evidence_lines = [f"- p{item['page']}: {str(item['sentence'])[:160]}" for item in snippets]
    evidence = "\n".join(evidence_lines)
    answer_language = _answer_language(question)

    llm = ChatOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        num_predict=max(256, settings.ollama_num_predict),
    )
    if answer_language == "zh":
        messages = [
            (
                "system",
                "你是学术助手。请基于证据写一段连贯中文回答，禁止编造；若证据不足请明确指出。",
            ),
            (
                "human",
                (
                    f"问题：{question}\n\n"
                    f"证据片段：\n{evidence}\n\n"
                    "请用2-4句自然段回答，并在句末用括号标注页码，例如（p9）。"
                ),
            ),
        ]
    else:
        messages = [
            (
                "system",
                "You are an academic assistant. Write a concise English answer grounded only in the evidence. If evidence is insufficient, say so clearly.",
            ),
            (
                "human",
                (
                    f"Question: {question}\n\n"
                    f"Evidence snippets:\n{evidence}\n\n"
                    "Answer in 2-4 natural sentences and cite page numbers like (p9) when helpful."
                ),
            ),
        ]

    try:
        resp = _invoke_with_timeout(
            llm=llm,
            messages=messages,
            timeout_sec=max(20, int(settings.ollama_timeout_sec * 0.8)),
        )
        ans = _extract_answer_text(resp)
        return ans if _is_visible_answer(ans) else ""
    except Exception:  # noqa: BLE001
        return ""


def _extractive_fallback_answer(question: str, context_rows: list[dict[str, Any]]) -> str:
    q_lower = question.lower()
    answer_language = _answer_language(question)

    if ("作者" in question) or ("author" in q_lower):
        author_patterns = [
            re.compile(r"作者\s*[:：]\s*([^\n，。,；;]{2,40})"),
            re.compile(r"Author[s]?\s*[:：]\s*([^\n,.;]{2,80})", re.IGNORECASE),
            re.compile(r"学生姓名\s*[:：]\s*([^\n，。,；;]{2,40})"),
            re.compile(r"姓\s*名\s*[:：]?\s*([^\n，。,；;\s]{2,40})"),
        ]
        for row in context_rows:
            content = str(row.get("content", ""))
            compact = re.sub(r"\s+", "", content)

            compact_match = re.search(
                r"(?:作者|学生姓名|姓名)[:：]?([\u4e00-\u9fffA-Za-z·]{2,20}?)(?:专业|学院|导师|学号|选题时间|$)",
                compact,
            )
            if compact_match:
                value = compact_match.group(1).strip()
                if value:
                    return f"作者是 {value}。" if answer_language == "zh" else f"The author is {value}."

            for pattern in author_patterns:
                match = pattern.search(content)
                if match:
                    value = match.group(1).strip()
                    if value:
                        return f"作者是 {value}。" if answer_language == "zh" else f"The author is {value}."

    if (
        ("主要内容" in question)
        or ("研究内容" in question)
        or ("内容" in question and "开题报告" in question)
        or ("main content" in q_lower)
        or ("research content" in q_lower)
    ):
        normalized_sentences: list[str] = []

        for row in context_rows:
            content = clean_extracted_text(str(row.get("content", "")))
            pieces = re.split(r"[。！？.!?\n]", content)
            for piece in pieces:
                sentence = re.sub(r"\s+", " ", piece).strip(" -—:：;；,.，")
                if len(sentence) < 12 and len(sentence.split()) < 4:
                    continue
                normalized_sentences.append(sentence)

        deduped: list[str] = []
        seen: set[str] = set()
        for sentence in normalized_sentences:
            if sentence in seen:
                continue
            seen.add(sentence)
            deduped.append(sentence)
            if len(deduped) >= 30:
                break

        def _pick_sentence(candidates: list[str], keywords: list[str], used: set[str]) -> str:
            for sentence in candidates:
                if sentence in used:
                    continue
                sentence_lower = sentence.lower()
                if any(keyword in sentence or keyword in sentence_lower for keyword in keywords):
                    return sentence
            return ""

        used_slots: set[str] = set()
        objective = _pick_sentence(
            deduped,
            ["研究目的", "课题目标", "核心目标", "research objective", "objective", "aim", "purpose"],
            used_slots,
        )
        if objective:
            used_slots.add(objective)
        route = _pick_sentence(
            deduped,
            ["技术路线", "研究内容", "关键技术", "方法", "模型", "框架", "method", "framework", "approach"],
            used_slots,
        )
        if route:
            used_slots.add(route)
        outcome = _pick_sentence(
            deduped,
            ["预期", "成果", "应用价值", "理论意义", "评估", "验证", "result", "outcome", "evaluation"],
            used_slots,
        )
        if outcome:
            used_slots.add(outcome)

        used = {value for value in [objective, route, outcome] if value}
        for sentence in deduped:
            if sentence in used:
                continue
            if not objective:
                objective = sentence
            elif not route:
                route = sentence
            elif not outcome:
                outcome = sentence
            if objective and route and outcome:
                break

        if objective or route or outcome:
            if answer_language == "zh":
                return (
                    "根据检索上下文，主要内容可归纳为：\n"
                    f"1) 研究目标：{(objective or '未在命中片段中明确提取到')[:120]}\n"
                    f"2) 方法或路线：{(route or '未在命中片段中明确提取到')[:120]}\n"
                    f"3) 预期结果：{(outcome or '未在命中片段中明确提取到')[:120]}"
                )
            return (
                "Based on the retrieved context, the main content can be summarized as:\n"
                f"1) Objective: {(objective or 'Not clearly extracted from the matched snippets.')[:160]}\n"
                f"2) Method or route: {(route or 'Not clearly extracted from the matched snippets.')[:160]}\n"
                f"3) Expected outcome: {(outcome or 'Not clearly extracted from the matched snippets.')[:160]}"
            )

    if any(keyword in q_lower for keyword in ["contribution", "contributions", "novelty", "main contribution"]):
        snippets = _select_relevant_snippets(question=question, context_rows=context_rows)
        if snippets:
            top = snippets[:3]
            merged = " ".join(str(item["sentence"]).strip() for item in top)
            return f"Based on the retrieved context, the paper's main contribution is: {merged[:360]}"

    snippets = _select_relevant_snippets(question=question, context_rows=context_rows)
    if snippets:
        top = snippets[:3]
        if answer_language == "zh":
            answer_lines = ["根据检索上下文，相关信息如下："]
            for idx, item in enumerate(top, start=1):
                answer_lines.append(f"{idx}) {str(item['sentence'])[:120]}（p{item['page']}）")
        else:
            answer_lines = ["Based on the retrieved context, the most relevant evidence is:"]
            for idx, item in enumerate(top, start=1):
                answer_lines.append(f"{idx}) {str(item['sentence'])[:160]} (p{item['page']})")
        return "\n".join(answer_lines)

    return "根据当前检索内容无法确定。" if answer_language == "zh" else "The answer cannot be determined from the current retrieved context."


def _extract_answer_text(resp: Any) -> str:
    content = getattr(resp, "content", resp)

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        fragments: list[str] = []
        for item in content:
            if isinstance(item, str):
                fragments.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    fragments.append(text)
        return "\n".join(x for x in fragments if x).strip()

    additional = getattr(resp, "additional_kwargs", {}) or {}
    for key in ("response", "text", "content", "message"):
        value = additional.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def _invoke_with_timeout(llm: ChatOllama, messages: list[tuple[str, str]], timeout_sec: int) -> Any:
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(llm.invoke, messages)
    try:
        return future.result(timeout=timeout_sec)
    except FuturesTimeoutError as exc:
        future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"LLM generation timed out after {timeout_sec}s") from exc
    finally:
        if future.done():
            executor.shutdown(wait=False, cancel_futures=True)


def answer_question(
    question: str,
    collection_name: str,
    prompt_version: str,
    prompt_file: Path,
    top_k: int | None = None,
    source_hint: str | None = None,
) -> dict[str, Any]:
    pm = PromptManager(prompt_file=prompt_file)
    context_rows = retrieve_context(
        question=question,
        collection_name=collection_name,
        top_k=top_k,
        source_hint=source_hint,
    )
    context_text = _build_context_block(question=question, context_rows=context_rows)
    prompt_order = [prompt_version]
    if prompt_version != "baseline" and "baseline" in pm.list_versions():
        prompt_order.append("baseline")

    answer = ""
    latency = 0.0
    total_latency = 0.0
    used_prompt = prompt_version
    generation_status = "ok"
    generation_error = ""
    input_tokens_est = 0
    used_num_predict = settings.ollama_num_predict

    for idx, candidate_prompt_version in enumerate(prompt_order):
        prompt = pm.get(candidate_prompt_version)
        user_text = prompt.user_template.format(question=question, context=context_text)
        user_text += _build_generation_style_instruction(question)
        messages = [
            ("system", prompt.system),
            ("human", user_text),
        ]

        start = time.perf_counter()
        try:
            for attempt_num_predict in (
                settings.ollama_num_predict,
                settings.ollama_retry_num_predict,
            ):
                if attempt_num_predict <= 0:
                    continue

                llm = ChatOllama(
                    model=settings.ollama_chat_model,
                    base_url=settings.ollama_base_url,
                    temperature=0,
                    num_predict=attempt_num_predict,
                )
                resp = _invoke_with_timeout(
                    llm=llm,
                    messages=messages,
                    timeout_sec=settings.ollama_timeout_sec,
                )
                latency = time.perf_counter() - start
                total_latency += latency
                start = time.perf_counter()

                answer = _extract_answer_text(resp)
                input_tokens_est = rough_token_count(prompt.system + "\n" + user_text)
                done_reason = (getattr(resp, "response_metadata", {}) or {}).get("done_reason", "")
                used_num_predict = attempt_num_predict

                if _is_visible_answer(answer):
                    used_prompt = candidate_prompt_version
                    if idx > 0:
                        generation_status = "fallback_success"
                        generation_error = ""
                    break

                if answer and not _is_visible_answer(answer):
                    generation_status = "non_visible_response"
                    generation_error = "LLM returned non-visible text content."
                    answer = ""

                generation_status = "empty_response"
                generation_error = (
                    f"LLM returned empty content. done_reason={done_reason or 'unknown'}, "
                    f"num_predict={attempt_num_predict}"
                )

                if done_reason == "length" and attempt_num_predict < settings.ollama_retry_num_predict:
                    continue

                break

            if answer:
                break
        except TimeoutError as exc:
            latency = time.perf_counter() - start
            total_latency += latency
            generation_status = "timeout"
            generation_error = str(exc)
            input_tokens_est = rough_token_count(prompt.system + "\n" + user_text)
        except Exception as exc:  # noqa: BLE001
            latency = time.perf_counter() - start
            total_latency += latency
            generation_status = "error"
            generation_error = str(exc)
            input_tokens_est = rough_token_count(prompt.system + "\n" + user_text)

    if not _is_visible_answer(answer):
        generated_fallback = _generate_natural_fallback_answer(question=question, context_rows=context_rows)
        if _is_visible_answer(generated_fallback):
            answer = generated_fallback
            generation_status = "fallback_generation"
        else:
            answer = _extractive_fallback_answer(question=question, context_rows=context_rows)
            if generation_status in {"empty_response", "non_visible_response"}:
                generation_status = "fallback_extractive"

    output_tokens_est = rough_token_count(answer)

    return {
        "question": question,
        "answer": answer,
        "context": context_rows,
        "prompt_version": used_prompt,
        "latency_sec": round(total_latency, 4),
        "input_tokens_est": input_tokens_est,
        "output_tokens_est": output_tokens_est,
        "total_tokens_est": input_tokens_est + output_tokens_est,
        "num_predict": used_num_predict,
        "generation_status": generation_status,
        "generation_error": generation_error,
        "source_hint": source_hint or "",
        "retrieval_mode": context_rows[0].get("retrieval_mode", "semantic") if context_rows else "semantic",
    }
