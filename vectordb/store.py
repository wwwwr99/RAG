"""
ChromaDB 向量存储封装

支持持久化、CRUD、按 metadata 过滤检索。
"""

import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from chunker.markdown_chunker import Chunk


class VectorStore:
    """
    ChromaDB 持久化向量库

    Usage:
        store = VectorStore("./chroma_db")
        ids = store.add_chunks(chunks, embedder)
        results = store.search(query_embedding, top_k=5)
    """

    def __init__(
        self,
        path: str = "./chroma_db",
        collection_name: str = "documents",
    ):
        """
        Args:
            path: ChromaDB 数据持久化目录
            collection_name: 集合名称
        """
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = None

    @property
    def collection(self):
        """懒获取/创建 collection"""
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},  # 配合 normalized embeddings
            )
        return self._collection

    # ========== 写入 ==========

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> list[str]:
        """
        批量写入 Chunk + 向量。

        Args:
            chunks: Chunk 列表
            embeddings: 对应向量列表（需与 chunks 等长）

        Returns:
            分配的 chunk ID 列表
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks 与 embeddings 数量不匹配: {len(chunks)} vs {len(embeddings)}"
            )

        ids = [uuid.uuid4().hex for _ in chunks]
        documents = [ch.page_content for ch in chunks]
        metadatas = [_sanitize_metadata(ch.metadata) for ch in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        return ids

    # ========== 检索 ==========

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict]:
        """
        向量相似度检索。

        Args:
            query_embedding: 查询向量
            top_k: 返回数量
            where: metadata 过滤条件（ChromaDB 语法）

        Returns:
            [{id, document, metadata, distance}, ...]
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        # 展平 ChromaDB 返回格式
        out = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                out.append({
                    "id": doc_id,
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                })
        return out

    # ========== 管理 ==========

    def delete_by_ids(self, ids: list[str]):
        """按 ID 删除文档"""
        if ids:
            self.collection.delete(ids=ids)

    def delete_by_source(self, source: str):
        """按 source 字段删除（例如删除某个文件的所有 chunk）"""
        self.collection.delete(where={"source": source})

    def count(self) -> int:
        """当前集合中的文档数"""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """列出所有已入库的文件源"""
        results = self.collection.get(include=["metadatas"])
        sources = set()
        if results["metadatas"]:
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
        return sorted(sources)


def _sanitize_metadata(meta: dict) -> dict:
    """
    ChromaDB 要求 metadata 值只能是 str / int / float / bool。
    这里做类型强制，避免写入时报错。
    """
    clean = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif v is None:
            clean[k] = ""
        else:
            clean[k] = str(v)
    return clean
