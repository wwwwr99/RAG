"""
重排序器（BGE-Reranker）

对多路召回的候选集进行精细排序，大幅提升最终答案质量。
使用 FlagEmbedding → FlagReranker，支持 fp16 加速。
"""

from collections.abc import Sequence

from FlagEmbedding import FlagReranker


class Reranker:
    """
    BGE Reranker 封装

    Usage:
        reranker = Reranker("BAAI/bge-reranker-large")
        scores = reranker.compute_scores(query, documents)
        top = reranker.rerank(query, documents, top_k=5)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        use_fp16: bool = True,
        device: str | None = None,
    ):
        """
        Args:
            model_name: HuggingFace 模型名
            use_fp16: 是否用 fp16（省显存，CPU 上自动忽略）
            device: 设备，None 自动检测
        """
        self.model_name = model_name
        self._model: FlagReranker | None = None

        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self._use_fp16 = use_fp16 and device == "cuda"  # fp16 仅 CUDA 有效

    @property
    def model(self) -> FlagReranker:
        """懒加载模型"""
        if self._model is None:
            self._model = FlagReranker(
                self.model_name,
                use_fp16=self._use_fp16,
                device=self.device,
            )
        return self._model

    def compute_scores(
        self,
        query: str,
        documents: Sequence[str],
        normalize: bool = True,
    ) -> list[float]:
        """
        计算 query 与每个 document 的相关性分数。

        Args:
            query: 查询文本
            documents: 候选文档列表
            normalize: 是否归一化（sigmoid）

        Returns:
            分数列表（与 documents 同序），越高越相关
        """
        if not documents:
            return []

        pairs = [[query, doc] for doc in documents]
        scores = self.model.compute_score(pairs, normalize=normalize)

        # 确保返回 list（单个文档时可能是 float）
        if isinstance(scores, float):
            scores = [scores]

        return scores

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        重排序并返回 top_k。

        Args:
            query: 查询
            documents: 候选文档列表
            top_k: 最终返回数量

        Returns:
            [(document, score), ...]  按分数降序
        """
        scores = self.compute_scores(query, documents)

        # 排序取 top_k
        import numpy as np
        indices = np.argsort(scores)[::-1][:top_k]

        return [(documents[i], scores[i]) for i in indices]
