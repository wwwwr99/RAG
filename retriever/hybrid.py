"""
混合检索编排器

流程：
1. 向量检索（语义相似） → top_k 候选
2. BM25 检索（关键词匹配） → top_k 候选
3. 合并去重 → 候选集（15~20 条）
4. BGE Reranker 精排 → 最终 top_k
"""

import hashlib

import numpy as np

from chunker.markdown_chunker import Chunk
from vectordb.embedder import Embedder
from vectordb.store import VectorStore
from .bm25 import BM25Retriever
from .reranker import Reranker


def _content_hash(text: str) -> str:
    """内容去重指纹"""
    return hashlib.md5(text.encode()).hexdigest()


class HybridRetriever:
    """
    混合检索器 = 向量 + BM25 + Reranker

    Usage:
        hr = HybridRetriever(vector_store, embedder)
        hr.index(chunks)                    # 构建 BM25 索引
        results = hr.retrieve("查询", top_k=5)
        # → [{document, metadata, score, source}, ...]
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
        reranker_model: str = "BAAI/bge-reranker-large",
    ):
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25 = BM25Retriever()

        # Reranker 懒加载
        self._reranker: Reranker | None = None
        self._reranker_model = reranker_model

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker(self._reranker_model)
        return self._reranker

    # ========== 索引 ==========

    def index(self, chunks: list[Chunk]):
        """
        构建 BM25 索引（向量索引由 VectorStore 维护，这里只建 BM25）。

        Args:
            chunks: 全量 Chunk 列表
        """
        documents = [ch.page_content for ch in chunks]
        self.bm25.index(documents)

    # ========== 检索 ==========

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        vector_k: int = 10,
        bm25_k: int = 10,
        candidate_limit: int = 20,
    ) -> list[dict]:
        """
        混合检索完整流程。

        Args:
            query: 用户查询
            top_k: 最终返回数量
            vector_k: 向量召回数
            bm25_k: BM25 召回数
            candidate_limit: 合并后候选集上限

        Returns:
            [{document, metadata, score, source}, ...]
            按 reranker 分数降序
        """
        # Step 1: 向量召回
        vec_results = self._vector_recall(query, top_k=vector_k)

        # Step 2: BM25 召回
        bm25_results = self._bm25_recall(query, top_k=bm25_k)

        # Step 3: 合并去重
        candidates = self._merge_candidates(
            vec_results, bm25_results, limit=candidate_limit
        )

        if not candidates:
            return []

        # Step 4: Reranker 精排
        final = self._rerank(query, candidates, top_k=top_k)

        return final

    # ========== 内部方法 ==========

    def _vector_recall(self, query: str, top_k: int) -> list[dict]:
        """向量语义检索"""
        q_embedding = self.embedder.encode(query)
        results = self.vector_store.search(
            q_embedding.tolist(),
            top_k=top_k,
        )
        # 统一字段名
        for r in results:
            r["source"] = "vector"
            r["score"] = 1.0 - r["distance"]  # cosine distance → similarity
        return results

    def _bm25_recall(self, query: str, top_k: int) -> list[dict]:
        """BM25 关键词检索"""
        results = self.bm25.search(query, top_k=top_k)
        # 统一字段名
        for r in results:
            r["metadata"] = {}
            r["source"] = "bm25"
            # BM25 score 归一化到 [0, 1]（简单除以 max_score）
        if results:
            max_score = max(r["score"] for r in results)
            if max_score > 0:
                for r in results:
                    r["score"] = r["score"] / max_score
        return results

    @staticmethod
    def _merge_candidates(
        vec_results: list[dict],
        bm25_results: list[dict],
        limit: int = 20,
    ) -> list[dict]:
        """
        合并两路结果，按内容去重。

        去重策略：相同 document 取两路中较高的 score。
        合并后截取前 limit 条。
        """
        seen: dict[str, dict] = {}

        for r in vec_results + bm25_results:
            doc = r.get("document", "")
            key = _content_hash(doc)
            if key in seen:
                # 保留较高的 score
                if r.get("score", 0) > seen[key].get("score", 0):
                    seen[key] = r
            else:
                seen[key] = r

        merged = sorted(
            seen.values(),
            key=lambda x: x.get("score", 0),
            reverse=True,
        )

        return merged[:limit]

    def _rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> list[dict]:
        """Reranker 精排"""
        documents = [c["document"] for c in candidates]
        pairs = self.reranker.rerank(query, documents, top_k=top_k)

        # 重建结果（匹配回原始 candidate 的 metadata）
        doc_to_candidate = {c["document"]: c for c in candidates}
        final = []
        for doc, score in pairs:
            candidate = doc_to_candidate.get(doc, {})
            final.append({
                "document": doc,
                "metadata": candidate.get("metadata", {}),
                "score": float(score),
                "source": "reranker",
            })

        return final

    # ========== 便捷方法 ==========

    def retrieve_documents(
        self,
        query: str,
        top_k: int = 5,
        **kwargs,
    ) -> list[str]:
        """只返回文档文本列表"""
        results = self.retrieve(query, top_k=top_k, **kwargs)
        return [r["document"] for r in results]
