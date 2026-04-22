# PaperMind

本地论文阅读助手，围绕 RAG 检索、数据质量门控和 Prompt A/B 测试构建了一套可评估、可迭代的论文阅读流程。

当前支持中文与英文文档，并默认按用户提问语言返回答案。

## 技术栈

- Python
- LangChain
- ChromaDB
- Ollama
- Streamlit
- RAGAS
- PyMuPDF
- Click

## 核心能力

1. 自动化入库流程

- 自动完成 PDF 解析、切块、质量过滤和向量索引构建。
- 支持批量处理多个 PDF 文档。

2. 数据质量门控

- 自动过滤低质量 chunk，例如过短片段、噪声片段、参考文献页和管理表格页。
- 支持通过检索评估结果持续迭代索引质量。

3. 检索质量评估

- 支持评估上下文召回率与相关性。
- 可结合 `source_hint` 将问题限定到指定文档。

4. Prompt A/B 测试

- 比较不同 Prompt 版本在延迟、Token 开销和启发式忠实度上的差异。

5. 可视化控制台

- 使用 Streamlit 提供交互式问答界面。
- 支持切换 Prompt 版本、Top-K 和来源限定。

## 快速开始

### 1) 安装

```bash
cd F:/PaperMind
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

### 2) 启动 Ollama 并拉取模型

```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

### 3) 准备环境变量

```bash
copy .env.example .env
```

常用配置项：

- `OLLAMA_TIMEOUT_SEC`：单次生成超时时间。
- `OLLAMA_NUM_PREDICT`：首轮生成的最大 token 数。
- `OLLAMA_RETRY_NUM_PREDICT`：空响应或截断时的重试上限。
- `PAPERMIND_CHROMA_DIR`：向量索引持久化目录。默认写入系统本地缓存目录，避免外接盘或网络盘上的 SQLite I/O 问题。
- `PAPERMIND_DISABLE_VECTOR_STORE`：设为 `1` 时关闭 Chroma，仅使用词法 fallback 检索。

### 4) 一键入库

将 PDF 放到 `data/pdfs` 后执行：

```bash
papermind ingest --pdf-dir data/pdfs --collection top_papers
```

如果输出中 `pages_empty_text > 0`，说明部分页面可能是扫描图像页，建议先做 OCR 预处理。

可选启用 OCR fallback：

```bash
set PAPERMIND_ENABLE_OCR_FALLBACK=1
set PAPERMIND_OCR_LANGUAGES=chi_sim+eng
papermind ingest --pdf-dir data/pdfs --collection top_papers
```

说明：OCR fallback 依赖 `pytesseract` 和本机 `Tesseract OCR`。

### 5) 运行问答

```bash
papermind ask --question "这篇论文的主要贡献是什么？" --prompt-version baseline
```

英文文档也可以直接用英文提问：

```bash
papermind ask --question "What is the main contribution of this paper?" --source-hint "Explainable framework" --prompt-version baseline
```

如果要优先命中特定文档：

```bash
papermind ask --question "开题报告的作者是谁？" --source-hint "开题报告" --prompt-version baseline
```

### 6) 检索质量评估

```bash
papermind evaluate-retrieval --dataset data/processed/eval_dataset.csv --collection top_papers
```

建议在评估集中加入可选列 `source_hint` 和 `top_k`，减少跨文档误匹配。

### 7) Prompt A/B 测试

```bash
papermind ab-test --dataset data/processed/eval_dataset.csv --a baseline --b cot
```

### 8) 启动可视化界面

```bash
streamlit run streamlit_app/app.py
```

## 目录结构

```text
PaperMind/
  data/
  prompts/
  papermind/
    ingestion/
    evaluation/
    rag/
    utils/
  streamlit_app/
  pyproject.toml
  README.md
```

## 当前说明

- 项目默认会把 Chroma 数据库存放到系统本地缓存目录，而不是仓库目录。
- 如果当前环境不适合使用向量库，可以通过 `PAPERMIND_DISABLE_VECTOR_STORE=1` 切换到词法 fallback。

## 免责声明

本项目用于学习与工程验证，效果会受到数据集质量、模型版本、硬件性能和参数配置影响。
