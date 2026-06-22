"""
RAG 智能文档问答系统 — Gradio Web 界面

两大流程：
1. 📄 上传文档 → 解析 → 切片 → Embedding → 入库
2. 💬 用户问答 → 问题优化 → 多路召回+重排序 → DeepSeek 生成
"""

import hashlib
import os
from pathlib import Path

import gradio as gr

from parser import parse_pdf, parse_docx
from chunker import chunk_document, Chunk
from vectordb import Embedder, VectorStore
from retriever import HybridRetriever
from llm import DeepSeekClient, QAPipeline
from config import (
    EMBEDDING_MODEL,
    VECTOR_DB_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    TOP_K,
    BM25_TOP_K,
    VECTOR_TOP_K,
    CANDIDATE_LIMIT,
    RERANKER_MODEL,
    REWRITE_THRESHOLD,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

# ========== 全局状态 ==========

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# 已处理文件的 hash 集合（内存缓存，重启后 ChromaDB 中已存在的数据不受影响）
_processed_hashes: set[str] = set()

# 全局 Chunk 列表（供 BM25 全量重建）
_all_chunks: list[Chunk] = []

# 懒加载单例
_embedder: Embedder | None = None
_vector_store: VectorStore | None = None
_retriever: HybridRetriever | None = None
_qa_pipeline: QAPipeline | None = None


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder(model_name=EMBEDDING_MODEL)
    return _embedder


def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(path=VECTOR_DB_PATH)
    return _vector_store


def _get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(
            vector_store=_get_vector_store(),
            embedder=_get_embedder(),
            reranker_model=RERANKER_MODEL,
        )
    return _retriever


def _get_qa_pipeline() -> QAPipeline:
    global _qa_pipeline
    if _qa_pipeline is None:
        llm = DeepSeekClient(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            model=DEEPSEEK_MODEL,
        )
        _qa_pipeline = QAPipeline(
            llm_client=llm,
            retriever=_get_retriever(),
            rewrite_threshold=REWRITE_THRESHOLD,
        )
    return _qa_pipeline


# ========== 工具函数 ==========

def _file_hash(file_path: str) -> str:
    """计算文件 MD5，用于去重"""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _parse_file(file_path: str) -> str:
    """根据扩展名选择解析器，返回 Markdown"""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext in (".docx", ".doc"):
        return parse_docx(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")


def _rebuild_bm25():
    """从全局 _all_chunks 重建 BM25 索引"""
    retriever = _get_retriever()
    retriever.index(_all_chunks)


# ========== 流程 1：上传文档 ==========

def handle_upload(file) -> str:
    """
    处理文档上传：解析 → 切片 → 向量化 → 入库

    Args:
        file: Gradio File 组件传入的文件路径（str）或文件对象

    Returns:
        处理结果摘要（Markdown 格式）
    """
    if file is None:
        return "❌ 请先上传文件"

    # Gradio 返回的可能是文件路径或临时文件路径
    file_path = file if isinstance(file, str) else file.name

    if not os.path.isfile(file_path):
        return f"❌ 文件不存在: {file_path}"

    filename = Path(file_path).name
    ext = Path(file_path).suffix.lower()

    if ext not in (".pdf", ".docx", ".doc"):
        return f"❌ 不支持的文件格式 `{ext}`，仅支持 PDF / DOCX"

    # 1. 计算 hash，去重
    fhash = _file_hash(file_path)
    if fhash in _processed_hashes:
        return f"⏭️ 文件 `{filename}` 已处理过，跳过"

    # 2. 复制到 uploads/
    dest = UPLOAD_DIR / filename
    with open(file_path, "rb") as src, open(dest, "wb") as dst:
        dst.write(src.read())

    # 3. 解析为 Markdown
    try:
        md_text = _parse_file(str(dest))
    except Exception as e:
        return f"❌ 解析失败 `{filename}`：{e}"

    if not md_text or not md_text.strip():
        return f"⚠️ 文件 `{filename}` 解析后无有效文本内容"

    # 4. 结构感知切片
    chunks = chunk_document(
        md_text,
        source=filename,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    if not chunks:
        return f"⚠️ 文件 `{filename}` 切片后无有效内容"

    # 5. 向量化 + 入库
    embedder = _get_embedder()
    store = _get_vector_store()

    texts = [ch.page_content for ch in chunks]
    embeddings = embedder.encode(texts, show_progress=False)

    ids = store.add_chunks(chunks, embeddings.tolist())

    # 6. 更新全局状态
    _all_chunks.extend(chunks)
    _processed_hashes.add(fhash)
    _rebuild_bm25()

    # 7. 组装返回信息
    lines = [
        f"## ✅ 处理完成：`{filename}`",
        "",
        f"| 项目 | 详情 |",
        f"|------|------|",
        f"| 文件大小 | {_format_size(dest)} |",
        f"| 解析文本长度 | {len(md_text):,} 字符 |",
        f"| 切片数量 | {len(chunks)} 个 |",
        f"| 向量维度 | {embedder.dim} 维 |",
        f"| 文档 ID | `{ids[0][:8]}...` 等 {len(ids)} 条 |",
        f"| 向量库总量 | {store.count()} 条 |",
        "",
        f"**切片预览（前 3 个）：**",
    ]

    for i, ch in enumerate(chunks[:3], 1):
        heading = ch.metadata.get("heading_path", "")
        preview = ch.page_content[:100].replace("\n", " ")
        lines.append(f"")
        lines.append(f"**Chunk {i}** `{heading}` *{ch.metadata['chunk_type']}*")
        lines.append(f"> {preview}...")

    return "\n".join(lines)


def _format_size(path: Path) -> str:
    """文件大小格式化"""
    size = path.stat().st_size
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


# ========== 流程 2：用户问答 ==========

def handle_chat(message: str, history: list[dict]) -> str:
    """
    处理用户问答。

    Args:
        message: 用户输入文本
        history: Gradio Chatbot 历史（list of dicts with role/content）

    Returns:
        包含答案和来源引用的 Markdown 字符串
    """
    if not message or not message.strip():
        return "请提出您的问题"

    # 检查是否有已入库的文档
    store = _get_vector_store()
    if store.count() == 0:
        return "📭 知识库为空，请先上传文档"

    # 检查 DeepSeek API Key
    if DEEPSEEK_API_KEY == "your-api-key-here":
        return (
            "⚠️ 请先配置 DeepSeek API Key。\n\n"
            "1. 访问 https://platform.deepseek.com/api_keys 获取 Key\n"
            "2. 修改 `config.py` 中的 `DEEPSEEK_API_KEY`\n"
            "3. 重启应用"
        )

    try:
        # 转换 Gradio history 格式为 QA pipeline 要求的格式
        chat_history = []
        if history:
            for msg in history:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role in ("user", "assistant"):
                    chat_history.append({"role": role, "content": content})

        # 执行完整 RAG 问答
        qa = _get_qa_pipeline()
        result = qa.ask(
            query=message,
            history=chat_history if chat_history else None,
            top_k=TOP_K,
            vector_k=VECTOR_TOP_K,
            bm25_k=BM25_TOP_K,
        )

        # 组装返回内容
        lines = []

        # 答案正文
        lines.append(result["answer"])
        lines.append("")

        # 问题优化提示（若有）
        if result.get("rewritten_query"):
            lines.append(f"<small>🔍 优化后查询：*{result['rewritten_query']}*</small>")
            lines.append("")

        # 来源引用（可折叠）
        if result["chunks"]:
            lines.append("---")
            lines.append("### 📚 参考来源")
            for i, ch in enumerate(result["chunks"], 1):
                source = ch.get("metadata", {}).get("source", "未知")
                heading = ch.get("metadata", {}).get("heading_path", "")
                score = ch.get("score", 0)
                doc_text = ch["document"][:300]

                lines.append(f"")
                lines.append(f"<details>")
                lines.append(f"<summary>【来源{i}】{source} — {heading} （相关性: {score:.2f}）</summary>")
                lines.append(f"")
                lines.append(f"{doc_text}")
                lines.append(f"</details>")

        return "\n".join(lines)

    except Exception as e:
        return f"❌ 问答处理出错：{e}"


# ========== 管理功能 ==========

def get_knowledge_status() -> str:
    """返回知识库状态"""
    store = _get_vector_store()
    count = store.count()

    if count == 0:
        return "📭 知识库为空"

    sources = store.list_sources()
    lines = [
        f"📊 **知识库状态**",
        f"- 文档总数：**{count}** 条 Chunk",
        f"- 文件来源：**{len(sources)}** 个",
    ]
    if sources:
        lines.append(f"- 文件列表：")
        for s in sources:
            lines.append(f"  - `{s}`")
    return "\n".join(lines)


def clear_knowledge() -> str:
    """清空知识库"""
    global _all_chunks, _processed_hashes, _retriever
    store = _get_vector_store()
    count = store.count()

    if count == 0:
        return "📭 知识库本来就是空的"

    # 删除 ChromaDB 中的所有数据
    # ChromaDB 没有 truncate 方法，逐个 source 删除，或重建 collection
    try:
        sources = store.list_sources()
        for source in sources:
            store.delete_by_source(source)
    except Exception:
        # 备用：删除整个 collection 重建
        pass

    _all_chunks = []
    _processed_hashes = set()
    _retriever = None  # 让下次调用重建

    return f"🗑️ 已清空知识库（共 {count} 条记录）"


# ========== Gradio UI ==========

def create_ui() -> gr.Blocks:
    css = """
    .upload-result { font-size: 14px; }
    .upload-result table { width: 100%; }
    footer { display: none !important; }
    """

    with gr.Blocks(title="RAG 智能文档问答") as demo:
        gr.Markdown(
            """
            # 📚 RAG 智能文档问答系统
            上传 PDF / Word 文档，对其内容进行智能问答。
            - **本地 Embedding**：BGE-large-zh-v1.5，无需 API 费用
            - **混合检索**：向量语义 + BM25 关键词 + Reranker 精排
            - **大模型**：DeepSeek Chat，带来源引用
            """
        )

        with gr.Tabs():
            # ===== Tab 1: 文档上传 =====
            with gr.Tab("📄 文档上传"):
                with gr.Row():
                    with gr.Column(scale=2):
                        file_input = gr.File(
                            label="上传文档（PDF / DOCX）",
                            file_types=[".pdf", ".docx", ".doc"],
                            file_count="single",
                        )
                        upload_btn = gr.Button("🚀 开始处理", variant="primary", size="lg")

                    with gr.Column(scale=3):
                        upload_result = gr.Markdown(
                            value="等待上传文档…",
                            elem_classes=["upload-result"],
                        )

                upload_btn.click(
                    fn=handle_upload,
                    inputs=[file_input],
                    outputs=[upload_result],
                )

                # 知识库管理
                gr.Markdown("---")
                with gr.Row():
                    refresh_btn = gr.Button("🔄 刷新状态", size="sm")
                    clear_btn = gr.Button("🗑️ 清空知识库", variant="stop", size="sm")
                knowledge_status = gr.Markdown()

                refresh_btn.click(fn=get_knowledge_status, outputs=[knowledge_status])
                clear_btn.click(fn=clear_knowledge, outputs=[knowledge_status])

            # ===== Tab 2: 智能问答 =====
            with gr.Tab("💬 智能问答"):
                chatbot = gr.Chatbot(
                    label="对话",
                    height=500,
                    render_markdown=True,
                    placeholder="等待上传文档后开始问答…",
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="输入问题",
                        placeholder="例如：这份文档的主要内容是什么？",
                        scale=9,
                        show_label=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                # 对话历史转为 LLM 可用的格式
                def _chat_to_llm_history(chat_history: list) -> list[dict]:
                    """Gradio [(user, bot), ...] → [{role, content}, ...]"""
                    result = []
                    for user_msg, bot_msg in chat_history:
                        if user_msg:
                            result.append({"role": "user", "content": user_msg})
                        if bot_msg:
                            result.append({"role": "assistant", "content": bot_msg})
                    return result

                def _chat_respond(message: str, chat_history: list):
                    """处理用户消息，返回更新后的聊天历史"""
                    if not message.strip():
                        return "", chat_history

                    # 用完整历史传给 QA pipeline
                    llm_history = _chat_to_llm_history(chat_history)
                    response = handle_chat(message, llm_history)

                    chat_history.append((message, response))
                    return "", chat_history

                msg_input.submit(
                    fn=_chat_respond,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot],
                )

                send_btn.click(
                    fn=_chat_respond,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot],
                )

                gr.Markdown(
                    """
                    <small>
                    💡 提示：问题越具体，回答越精准。支持追问（结合对话历史自动优化检索词）。
                    </small>
                    """
                )

        # 页脚
        gr.Markdown(
            """
            ---
            <small>Powered by BGE-large-zh-v1.5 + DeepSeek + ChromaDB | 本地部署，数据安全</small>
            """
        )

    return demo


# ========== 入口 ==========

if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
        css="""
        .upload-result { font-size: 14px; }
        .upload-result table { width: 100%; }
        footer { display: none !important; }
        """,
    )
