"""
Embedding 模型封装（BGE 系列，sentence-transformers）

BGE-large-zh-v1.5: 1024 维，中文 SOTA，无需 query instruction prefix
首次使用自动从 HuggingFace 下载模型（约 1.3GB）
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    BGE Embedding 模型封装

    Usage:
        embedder = Embedder("BAAI/bge-large-zh-v1.5")
        vec = embedder.encode("这是一段文本")
        vecs = embedder.encode(["文本1", "文本2", ...])
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        device: str | None = None,
    ):
        """
        Args:
            model_name: HuggingFace 模型名
            device: 设备，None 为自动选择（cuda > mps > cpu）
        """
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device

    @property
    def model(self) -> SentenceTransformer:
        """懒加载模型（首次调用时下载 + 加载）"""
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
            )
        return self._model

    @property
    def dim(self) -> int:
        """Embedding 维度"""
        return self.model.get_sentence_embedding_dimension()

    def encode(
        self,
        texts: str | list[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        文本 → 归一化向量

        BGE v1.5 系列无需 query instruction prefix，
        文档和查询使用相同的编码方式。

        Args:
            texts: 单个文本或文本列表
            batch_size: 批大小
            show_progress: 是否显示进度条

        Returns:
            shape=(n, dim) 的 numpy 数组，已 L2 归一化
        """
        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )

        return np.array(embeddings)
