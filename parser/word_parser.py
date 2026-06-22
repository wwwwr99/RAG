"""
Word 文档解析器（基于 python-docx）
只提取段落文本和原生表格，跳过图片、文本框、OLE 对象等噪声。
输出统一的结构化 Markdown。
"""

from pathlib import Path
from docx import Document
from docx.oxml.ns import qn


def parse_docx(file_path: str) -> str:
    """
    解析 Word 文件，返回结构化 Markdown。

    避坑策略：
    - 只处理 <w:p>（段落）和 <w:tbl>（表格）
    - 自动跳过 <w:drawing>（图片）、<mc:AlternateContent>（文本框）、
      <w:object>（OLE 嵌入对象，如内嵌 Excel）

    Args:
        file_path: Word 文件路径 (.docx)

    Returns:
        结构化 Markdown 字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不支持
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")

    if path.suffix.lower() not in (".docx", ".doc"):
        raise ValueError(f"不支持的文件格式: {path.suffix}，仅支持 .docx")

    doc = Document(file_path)

    # 建立 XML 元素到 python-docx 对象的映射
    # 遍历 document body 的 XML 子元素，只处理段落和表格
    paragraphs = doc.paragraphs
    tables = doc.tables

    # 用迭代器追踪当前段落/表格的索引位置
    p_idx = 0
    t_idx = 0
    md_parts = []

    body = doc.element.body

    for child in body:
        tag = child.tag

        # 处理段落 <w:p>
        if tag == qn("w:p"):
            if p_idx < len(paragraphs):
                para = paragraphs[p_idx]
                p_idx += 1
                text = para.text.strip()
                if text:
                    # 检测标题样式
                    style_name = para.style.name if para.style else ""
                    if style_name and style_name.startswith("Heading"):
                        level = _heading_level(style_name)
                        md_parts.append("#" * level + " " + text + "\n\n")
                    else:
                        md_parts.append(text + "\n\n")

        # 处理表格 <w:tbl>
        elif tag == qn("w:tbl"):
            if t_idx < len(tables):
                table = tables[t_idx]
                t_idx += 1
                md_table = _table_to_markdown(table)
                if md_table:
                    md_parts.append(md_table + "\n\n")

        # 以下标签全部跳过（避坑）：
        # - <w:drawing> / <wp:inline> / <wp:anchor> — 图片
        # - <mc:AlternateContent> — 文本框/Shape
        # - <w:object> — OLE 嵌入对象（Excel 等）
        # - <w:sdt> — 结构化文档标签
        else:
            continue

    return "".join(md_parts)


def _heading_level(style_name: str) -> int:
    """从 Word 样式名提取标题级别，例如 'Heading 2' → 2"""
    for i in range(1, 7):
        if str(i) in style_name:
            return i
    return 1


def _table_to_markdown(table) -> str:
    """
    将 python-docx Table 对象转换为 Markdown 表格。

    处理合并单元格：展开合并区域，用空字符串填充。
    """
    rows = table.rows
    if not rows:
        return ""

    md_rows = []

    for row in rows:
        cells = []
        for cell in row.cells:
            text = cell.text.strip().replace("\n", " ")
            cells.append(text)
        md_rows.append(cells)

    if not md_rows:
        return ""

    # 确定列数（取最大列数，处理合并单元格导致的列数不一致）
    max_cols = max(len(row) for row in md_rows)
    for row in md_rows:
        while len(row) < max_cols:
            row.append("")

    # 构建 Markdown 表格
    lines = []
    # 表头（第一行）
    lines.append("| " + " | ".join(md_rows[0]) + " |")
    # 分隔线
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    # 数据行
    for row in md_rows[1:]:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)
