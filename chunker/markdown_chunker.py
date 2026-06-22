"""
结构感知 Markdown 切片器

流程：
1. Markdown → 结构节点（标题、表格、代码块、文本）
2. 标题层级分组 → 语义块（标题+内容+表格作为整体）
3. 长文本递归分割（表格/代码块不被切断）
"""

import re
from dataclasses import dataclass, field

from .splitter import RecursiveTextSplitter


# ========== 正则模式 ==========
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
CODE_FENCE_RE = re.compile(r"^```")
TABLE_ROW_RE = re.compile(r"^\|.+\|$")
TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")


# ========== 数据结构 ==========

@dataclass
class Chunk:
    """切片结果"""
    page_content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class _Node:
    """内部结构节点"""
    type: str       # 'heading' | 'table' | 'code' | 'text'
    level: int      # 标题层级（仅 heading 有效，其余为 0）
    content: str    # 节点内容


# ========== 步骤 1：Markdown → 结构节点 ==========

def split_markdown_nodes(md_text: str) -> list[_Node]:
    """
    将 Markdown 文本解析为结构节点列表。

    处理策略：
    - 标题行 → heading 节点
    - 连续 |...| 行 → table 节点
    - ```...``` 包围 → code 节点
    - 其余 → text 节点
    """
    nodes: list[_Node] = []
    lines = md_text.split("\n")
    i = 0

    while i < len(lines):
        line = lines[i]

        # 空行跳过
        if not line.strip():
            i += 1
            continue

        # 代码块 ``` ... ```
        if CODE_FENCE_RE.match(line):
            code_lines = []
            i += 1
            while i < len(lines) and not CODE_FENCE_RE.match(lines[i]):
                code_lines.append(lines[i])
                i += 1
            i += 1  # 跳过闭合的 ```
            if code_lines:
                nodes.append(_Node(
                    type="code",
                    level=0,
                    content="\n".join(code_lines),
                ))
            continue

        # 表格：连续以 | 开头的行
        if TABLE_ROW_RE.match(line):
            table_lines = [line]
            i += 1
            while i < len(lines) and TABLE_ROW_RE.match(lines[i]):
                table_lines.append(lines[i])
                i += 1
            # 过滤掉分隔行（|---|），保留表头和数据行
            clean_lines = [
                l for l in table_lines
                if not TABLE_SEP_RE.match(l)
            ]
            if clean_lines:
                nodes.append(_Node(
                    type="table",
                    level=0,
                    content="\n".join(clean_lines),
                ))
            continue

        # 标题 # ~ ######
        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            nodes.append(_Node(
                type="heading",
                level=level,
                content=title,
            ))
            i += 1
            continue

        # 普通文本：累积连续的非特殊行
        text_lines = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            if not nxt.strip():
                text_lines.append(nxt)  # 保留段落内空行
                i += 1
                continue
            if (HEADING_RE.match(nxt) or
                CODE_FENCE_RE.match(nxt) or
                TABLE_ROW_RE.match(nxt)):
                break
            text_lines.append(nxt)
            i += 1

        text_content = "\n".join(text_lines).strip()
        if text_content:
            nodes.append(_Node(
                type="text",
                level=0,
                content=text_content,
            ))

    return nodes


# ========== 步骤 2：构建语义块 ==========

def _build_heading_path(
    stack: list[tuple[int, str]], new_level: int, new_title: str
) -> list[str]:
    """
    维护标题层级栈。
    new_level=2 时保留 level=1，替换旧的 level=2 及更深。

    Example:
        stack: [(1, "Ch1"), (2, "1.1"), (3, "1.1.1")]
        new_level=2, new_title="1.2"
        → 结果: [(1, "Ch1"), (2, "1.2")]
        → 路径: ["Ch1", "1.2"]
    """
    while stack and stack[-1][0] >= new_level:
        stack.pop()
    stack.append((new_level, new_title))
    return [title for _, title in stack]


def _build_semantic_blocks(
    nodes: list[_Node],
) -> list[tuple[str, list[tuple[str, str]]]]:
    """
    将节点列表按标题层级分组为语义块。

    每个语义块 = (标题路径, [ (内容类型, 内容文本), ... ])

    Returns:
        [(heading_path, [(type, content), ...]), ...]
    """
    blocks: list[tuple[str, list[tuple[str, str]]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_parts: list[tuple[str, str]] = []

    def _flush():
        """输出当前累积的块"""
        nonlocal current_parts
        if current_parts:
            path = " > ".join(title for _, title in heading_stack) if heading_stack else ""
            blocks.append((path, current_parts))
            current_parts = []

    for node in nodes:
        if node.type == "heading":
            _flush()
            _build_heading_path(heading_stack, node.level, node.content)
            # 标题本身作为块内容的前缀
            current_parts.append(("heading", node.content))
        elif node.type in ("text", "table", "code"):
            current_parts.append((node.type, node.content))

    _flush()  # 最后一个块
    return blocks


# ========== 步骤 3：递归分割 + 组装 ==========

def _determine_chunk_type(parts: list[tuple[str, str]]) -> str:
    """根据块内容确定 chunk_type"""
    types = {t for t, _ in parts}
    if "table" in types:
        return "table"
    if "code" in types:
        return "code"
    return "text"


def _chunk_semantic_blocks(
    blocks: list[tuple[str, list[tuple[str, str]]]],
    splitter: RecursiveTextSplitter,
    source: str,
) -> list[Chunk]:
    """
    将语义块转为最终 Chunk 列表。

    策略：
    - 表格/代码块 → 永不拆分，作为独立部分嵌入
    - 文本部分 → 递归分割
    - 标题路径 → 作为 metadata 写入每个 chunk
    """
    chunks: list[Chunk] = []

    for heading_path, parts in blocks:
        # 分离文本部分和非文本部分
        text_parts: list[str] = []
        non_text_parts: list[tuple[int, str, str]] = []  # (插入位置, type, content)

        pos = 0
        has_heading = False
        for ptype, content in parts:
            if ptype == "heading":
                has_heading = True
                continue  # 标题用作 metadata，不重复放入 content
            elif ptype == "text":
                text_parts.append(content)
            else:
                # 表格/代码块：记录插入位置
                non_text_parts.append((pos, ptype, content))
            pos += 1

        # 构建块的前缀（标题行）
        prefix = ""
        if heading_path:
            prefix_parts = heading_path.split(" > ")
            # 用 Markdown 标题格式重建
            for j, title in enumerate(prefix_parts):
                level = min(j + 1, 6)
                prefix += "#" * level + " " + title + "\n"
            prefix += "\n"

        # 合并所有文本部分
        full_text = "\n\n".join(text_parts).strip()

        # 递归分割文本部分
        text_chunks = splitter.split_text(full_text) if full_text else [""]

        # 为每个文本 chunk 添加前缀和非文本部分
        for tc in text_chunks:
            content_parts = []

            if prefix:
                content_parts.append(prefix)

            if tc.strip():
                content_parts.append(tc)

            # 将表格/代码块追加到所属 chunk
            # （跟在文本内容后面）
            for _, ptype, pcontent in non_text_parts:
                if ptype == "table":
                    content_parts.append("\n" + pcontent)
                elif ptype == "code":
                    content_parts.append("\n```\n" + pcontent + "\n```")

            page_content = "\n".join(content_parts).strip()
            if not page_content:
                continue

            chunk_type = _determine_chunk_type(parts)

            chunks.append(Chunk(
                page_content=page_content,
                metadata={
                    "source": source,
                    "heading_path": heading_path,
                    "chunk_type": chunk_type,
                },
            ))

    return chunks


# ========== 公共 API ==========

def chunk_document(
    md_text: str,
    source: str = "",
    chunk_size: int = 600,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """
    将 Markdown 文档切分为语义完整的 Chunk 列表。

    Args:
        md_text: 结构化 Markdown 文本
        source: 来源文件名（写入 metadata）
        chunk_size: 文本部分的最大长度（字符数）
        chunk_overlap: 相邻 chunk 的重叠量

    Returns:
        Chunk 列表，每个 Chunk 包含 page_content 和 metadata
    """
    # 1. 解析为结构节点
    nodes = split_markdown_nodes(md_text)

    # 2. 构建语义块（按标题分组）
    blocks = _build_semantic_blocks(nodes)

    # 3. 递归分割 + 组装
    splitter = RecursiveTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return _chunk_semantic_blocks(blocks, splitter, source)
