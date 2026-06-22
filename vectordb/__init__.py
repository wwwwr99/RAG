"""
向量库管理模块
- Embedder:  BGE 模型封装，文本 → 归一化向量
- VectorStore: ChromaDB 持久化存储，CRUD + 向量检索
"""

from .embedder import Embedder
from .store import VectorStore

__all__ = ["Embedder", "VectorStore"]
