"""
PDF 文档解析器（基于 Docling）
自动 Layout 检测 → 表格识别 → 阅读顺序重建 → Markdown 导出
图片文字通过 OCR 提取（需系统安装 Tesseract）
"""

from pathlib import Path
from docling.document_converter import DocumentConverter


# 全局单例，避免重复初始化
_converter = None


def _get_converter() -> DocumentConverter:
    """懒加载 Docling 转换器（初始化较重）"""
    global _converter
    if _converter is None:
        _converter = DocumentConverter()
    return _converter


def parse_pdf(file_path: str) -> str:
    """
    解析 PDF 文件，返回结构化 Markdown。

    Args:
        file_path: PDF 文件路径

    Returns:
        带标题层级和表格的 Markdown 字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件不是 PDF 格式
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"不支持的文件格式: {path.suffix}，仅支持 .pdf")

    converter = _get_converter()
    result = converter.convert(str(path))
    markdown = result.document.export_to_markdown()

    return markdown
