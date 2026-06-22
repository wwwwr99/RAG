"""
RAG 问答流水线

流程：
1. 问题优化（可选，有历史/问题过短时触发）
2. 多路召回 + 重排序
3. 组装 Prompt → DeepSeek 生成答案
"""

from retriever.hybrid import HybridRetriever
from .deepseek_client import DeepSeekClient


class QAPipeline:
    """
    RAG 问答流水线

    Usage:
        qa = QAPipeline(llm_client, hybrid_retriever)
        result = qa.ask("如何提高销售额？")
        print(result["answer"])
        print(result["chunks"])  # 检索到的来源
    """

    def __init__(
        self,
        llm_client: DeepSeekClient,
        retriever: HybridRetriever,
        rewrite_threshold: int = 8,
    ):
        """
        Args:
            llm_client: DeepSeek API 客户端
            retriever: 混合检索器（已 build index）
            rewrite_threshold: 问题长度 ≤ 此值时触发改写（字符数）
        """
        self.llm = llm_client
        self.retriever = retriever
        self.rewrite_threshold = rewrite_threshold

    def ask(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        vector_k: int = 10,
        bm25_k: int = 10,
    ) -> dict:
        """
        执行完整 RAG 问答。

        Args:
            query: 用户问题
            history: 对话历史 [{"role": "user", "content": "..."}, ...]
            top_k: 最终返回的文档数
            vector_k: 向量召回数
            bm25_k: BM25 召回数

        Returns:
            {
                "answer": str,              # 生成的答案
                "chunks": list[dict],        # 检索到的上下文
                "rewritten_query": str | None,  # 优化后查询（若有）
                "original_query": str,
            }
        """
        # Step 1: 问题优化（条件触发）
        optimized_query = self._maybe_rewrite(query, history)

        # Step 2: 多路召回 + 重排序
        chunks = self.retriever.retrieve(
            optimized_query,
            top_k=top_k,
            vector_k=vector_k,
            bm25_k=bm25_k,
        )

        # Step 3: 组装 Prompt → 生成
        answer = self.llm.generate_answer(query, chunks)

        return {
            "answer": answer,
            "chunks": chunks,
            "rewritten_query": optimized_query if optimized_query != query else None,
            "original_query": query,
        }

    def _maybe_rewrite(
        self,
        query: str,
        history: list[dict[str, str]] | None,
    ) -> str:
        """
        判断是否需要重写问题。

        触发条件（满足任一即重写）：
        1. 存在对话历史（需要解析指代词）
        2. 问题过短（≤ rewrite_threshold 字符）
        """
        need_rewrite = False

        if history:
            need_rewrite = True
        elif len(query.strip()) <= self.rewrite_threshold:
            need_rewrite = True

        if need_rewrite:
            return self.llm.rewrite_query(query, history)

        return query.strip()

    def ask_stream(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        **kwargs,
    ):
        """
        流式问答（生成器）。

        Yields:
            增量文本片段（仅最终答案部分，不含检索）
        """
        # 检索上下文（同非流式）
        optimized_query = self._maybe_rewrite(query, history)
        chunks = self.retriever.retrieve(optimized_query, top_k=top_k, **kwargs)

        # 组装上下文
        context_parts = []
        for i, ch in enumerate(chunks, 1):
            source = ch.get("metadata", {}).get("source", "未知来源")
            heading = ch.get("metadata", {}).get("heading_path", "")
            header = f"【来源{i}：{source}，章节：{heading}】" if heading else f"【来源{i}：{source}】"
            context_parts.append(f"{header}\n{ch['document']}")
        context = "\n\n".join(context_parts)

        system_prompt = (
            "你是一个严谨的AI助手。请根据以下上下文回答问题。\n"
            "如果上下文信息不足，请明确回答'根据现有资料无法确定'，不要编造。"
        )
        user_content = f"上下文：\n{context}\n\n用户问题：{query}\n\n答案（标注引用来源）："

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        # 流式生成
        for text in self.llm.chat(messages, temperature=0.3, stream=True):
            yield text
