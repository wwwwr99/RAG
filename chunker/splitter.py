"""
递归文本分割器（类 LangChain RecursiveCharacterTextSplitter）
按分隔符优先级递归切分，支持重叠。
"""

from typing import Callable


class RecursiveTextSplitter:
    """
    递归文本分割器

    按分隔符优先级依次尝试切分：
    "\\n\\n" → "\\n" → "。" → "，" → " "
    优先在段落/句子边界断开，保留语义完整性。
    """

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 120,
        separators: list[str] | None = None,
        length_function: Callable[[str], int] = len,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", "，", " "]
        self.length_function = length_function

    def split_text(self, text: str) -> list[str]:
        """入口：将文本切分为 chunk 列表"""
        if not text or not text.strip():
            return []
        return self._split_recursive(text, self.separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """递归切分核心逻辑"""
        # 文本足够短，直接返回
        if self.length_function(text) <= self.chunk_size:
            return [text]

        # 选择第一个存在于文本中的分隔符
        chosen_sep = separators[-1]  # 兜底：最后一个分隔符
        remaining_seps: list[str] = []
        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                chosen_sep = sep
                remaining_seps = separators[i + 1:]
                break

        # 按选定分隔符切分
        if chosen_sep:
            splits = text.split(chosen_sep)
        else:
            # 兜底：按字符切分
            splits = list(text)

        # 合并短片段，递归处理长片段
        return self._merge_splits(splits, chosen_sep, remaining_seps)

    def _merge_splits(
        self,
        splits: list[str],
        separator: str,
        remaining_seps: list[str],
    ) -> list[str]:
        """
        合并策略：
        - 当前片段 + 分隔符 拼接后仍 <= chunk_size → 继续累积
        - 超出 → 将累积的输出为一个 chunk，开启新累积
        - 单个片段过长 → 递归用下一级分隔符处理
        """
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for split in splits:
            split_len = self.length_function(split)

            # 单个片段就超长，递归处理
            if split_len > self.chunk_size:
                # 先输出当前累积的
                if current:
                    chunks.append(separator.join(current))
                    current = []
                    current_len = 0
                # 递归用下一级分隔符
                if remaining_seps:
                    chunks.extend(self._split_recursive(split, remaining_seps))
                else:
                    chunks.append(split)
                continue

            # 加上这个片段会不会超？
            add_len = split_len + (len(separator) if current else 0)
            if current_len + add_len <= self.chunk_size:
                current.append(split)
                current_len += add_len
            else:
                # 超了，输出当前 chunk，开新的
                if current:
                    chunks.append(separator.join(current))
                current = [split]
                current_len = split_len

        # 处理最后累积的
        if current:
            chunks.append(separator.join(current))

        # 添加重叠：在相邻 chunk 之间（后一个 chunk 包含前一个 chunk 尾部内容）
        if self.chunk_overlap > 0 and len(chunks) > 1:
            chunks = self._add_overlap(chunks, separator)

        return chunks

    def _add_overlap(
        self, chunks: list[str], separator: str
    ) -> list[str]:
        """在相邻 chunk 之间添加重叠上下文"""
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]

            # 取前一个 chunk 的尾部作为当前 chunk 的前缀
            overlap_text = prev[-self.chunk_overlap:]

            # 尝试在分隔符边界截断，避免从一个词的中间开始
            for sep in self.separators:
                idx = overlap_text.find(sep)
                if idx > self.chunk_overlap // 2:
                    overlap_text = overlap_text[idx + len(sep):]
                    break

            overlapped.append(overlap_text + separator + curr)

        return overlapped
