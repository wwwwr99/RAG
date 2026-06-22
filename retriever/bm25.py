"""
BM25 关键词检索器（基于 rank_bm25）

中文按单字切分（字符级），英文按单词切分。
BM25 擅长精确关键词匹配，与向量语义检索互补。
"""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    中英混合分词。

    策略：
    - 中文字符 → 逐字拆分（字符级 BM25）
    - 英文单词 → 按词拆分（小写化）
    - 数字 → 保留连续数字
    - 标点/空格 → 跳过

    Why 字符级：中文无天然分词边界，字符级 BM25 在召回率上
    优于分词（不会因分词错误丢词），且实现简单无需额外依赖。
    """
    tokens: list[str] = []
    i = 0
    while i < len(text):
        char = text[i]
        code_point = ord(char)

        # CJK 字符（中日韩统一表意文字）
        if 0x4E00 <= code_point <= 0x9FFF or 0x3400 <= code_point <= 0x4DBF:
            tokens.append(char)
            i += 1
        # 英文/拉丁字母 → 连续收集为单词
        elif char.isalpha():
            word: list[str] = []
            while i < len(text) and text[i].isalpha():
                word.append(text[i])
                i += 1
            tokens.append("".join(word).lower())
        # 数字 → 连续收集
        elif char.isdigit():
            num: list[str] = []
            while i < len(text) and text[i].isdigit():
                num.append(text[i])
                i += 1
            tokens.append("".join(num))
        # 空格跳过，其余标点跳过
        else:
            i += 1

    return tokens


class BM25Retriever:
    """
    BM25 检索器

    Usage:
        bm25 = BM25Retriever()
        bm25.index(["文档1文本...", "文档2文本..."])
        results = bm25.search("查询文本", top_k=10)
    """

    def __init__(self):
        self._index: BM25Okapi | None = None
        self._documents: list[str] = []

    @property
    def is_indexed(self) -> bool:
        return self._index is not None

    @property
    def corpus_size(self) -> int:
        return len(self._documents)

    def index(self, documents: Sequence[str]):
        """
        构建 BM25 索引。

        Args:
            documents: 文档文本列表（通常为 chunk.page_content）
        """
        self._documents = list(documents)
        if not self._documents:
            self._index = None
            return
        tokenized = [tokenize(doc) for doc in self._documents]
        self._index = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[dict]:
        """
        BM25 检索。

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            [{index, document, score}, ...]  按 score 降序排列
        """
        if not self._index or not self._documents:
            return []

        query_tokens = tokenize(query)
        scores = self._index.get_scores(query_tokens)

        # 获取 top_k 索引
        if top_k >= len(scores):
            top_indices = range(len(scores))
        else:
            # 用 argpartition 高效取 top_k
            import numpy as np
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 过滤零分结果
                results.append({
                    "index": int(idx),
                    "document": self._documents[idx],
                    "score": float(scores[idx]),
                })

        return results
