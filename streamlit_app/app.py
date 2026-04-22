from __future__ import annotations

from pathlib import Path

import streamlit as st

from papermind.config import settings
from papermind.rag.prompt_manager import PromptManager
from papermind.rag.qa import answer_question
from papermind.utils.io import read_jsonl


def _load_source_options() -> list[str]:
    path = settings.data_dir / "processed" / "accepted_chunks.jsonl"
    if not path.exists():
        return []

    try:
        rows = read_jsonl(path)
    except Exception:
        return []

    return sorted({str(row.get("source", "")).strip() for row in rows if str(row.get("source", "")).strip()})


st.set_page_config(page_title="PaperMind Console", page_icon="📚", layout="wide")

st.title("PaperMind 控制台")
st.caption("本地论文阅读助手 | RAG + 数据质量门控 + Prompt A/B")

prompt_file = Path("prompts/prompt_versions.yaml")
pm = PromptManager(prompt_file=prompt_file)
versions = pm.list_versions()
source_options = _load_source_options()

with st.sidebar:
    st.header("参数面板")
    collection = st.text_input("Collection", value=settings.default_collection)
    selected_source = st.selectbox(
        "限定文档（可选）",
        options=["（全部文档）"] + source_options,
        index=0,
    )
    source_hint_text = st.text_input(
        "来源关键词（可选）",
        value="",
        placeholder="例如：开题报告",
    )
    prompt_version = st.selectbox("Prompt 版本", options=versions, index=0 if versions else None)
    top_k = st.slider("Top-K", min_value=1, max_value=12, value=settings.default_top_k)

effective_source_hint = ""
if selected_source and selected_source != "（全部文档）":
    source_name = Path(selected_source).stem
    effective_source_hint = source_name or selected_source
elif source_hint_text.strip():
    effective_source_hint = source_hint_text.strip()

question = st.text_area(
    "输入问题",
    height=120,
    placeholder="例如：这篇论文的方法创新点是什么？",
)
submit = st.button("开始问答", type="primary")

if submit and question.strip():
    with st.spinner("正在检索并生成回答..."):
        result = answer_question(
            question=question.strip(),
            collection_name=collection,
            prompt_version=prompt_version,
            prompt_file=prompt_file,
            top_k=top_k,
            source_hint=effective_source_hint or None,
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Latency (s)", result["latency_sec"])
    c2.metric("Input Tokens (est)", result["input_tokens_est"])
    c3.metric("Output Tokens (est)", result["output_tokens_est"])

    retrieval_mode = result.get("retrieval_mode", "semantic")
    if retrieval_mode == "source_hint_filtered":
        st.success("已按来源关键词过滤检索结果。")
    elif retrieval_mode == "source_hint_fallback":
        st.warning("来源关键词未命中，已退回到常规语义检索。")
    elif retrieval_mode == "source_hint_lexical_fallback":
        st.warning("向量库不可用，已按来源关键词走词法 fallback 检索。")
    elif retrieval_mode == "lexical_fallback":
        st.info("当前使用词法 fallback 检索。")

    status = result.get("generation_status", "ok")
    if status == "fallback_success":
        st.info("当前 Prompt 生成失败，已自动回退到 baseline 并成功返回结果。")
    elif status == "fallback_extractive":
        st.warning("模型未返回可见文本，已使用检索内容进行抽取式兜底回答。")
    elif status in {"timeout", "empty_response", "error"}:
        error_text = result.get("generation_error") or "未知错误"
        st.error(f"生成阶段异常：{status} | {error_text}")

    st.subheader("回答")
    st.write(result["answer"])

    st.subheader("检索上下文")
    for row in result["context"]:
        with st.expander(f"R{row['rank']} | p{row['page']} | {row['source']}"):
            st.write(row["content"])

elif submit:
    st.warning("请先输入问题。")
