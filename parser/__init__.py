"""
文档解析模块
- parse_pdf():  PDF  → 结构化 Markdown（Docling，含 OCR + 表格）
- parse_docx(): Word → 结构化 Markdown（跳过图片/文本框/OLE 对象）
"""


def parse_pdf(file_path: str) -> str:
    """PDF 解析（懒加载 Docling，避免未安装时阻塞整个模块）"""
    from .pdf_parser import parse_pdf as _parse
    return _parse(file_path)


def parse_docx(file_path: str) -> str:
    """Word 解析"""
    from .word_parser import parse_docx as _parse
    return _parse(file_path)


__all__ = ["parse_pdf", "parse_docx"]
