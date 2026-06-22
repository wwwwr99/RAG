"""
结构感知切片模块

chunk_document(md_text, source, chunk_size, chunk_overlap) → list[Chunk]
- Markdown → 结构节点 → 标题分组 → 递归分割
- 表格/代码块保持完整，不切断
- 每个 Chunk 携带 heading_path + chunk_type 元数据
"""

from .markdown_chunker import chunk_document, Chunk, split_markdown_nodes
from .splitter import RecursiveTextSplitter

__all__ = [
    "chunk_document",
    "Chunk",
    "split_markdown_nodes",
    "RecursiveTextSplitter",
]
