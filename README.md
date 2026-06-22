# 📚 RAG 智能文档问答系统

基于检索增强生成（RAG）的本地智能文档问答系统。上传 PDF/Word 文档，即可用自然语言对文档内容进行提问，获得带来源引用的精准回答。

## ✨ 核心功能

- **📄 多格式文档解析** — 支持 PDF（Docling 版面分析 + OCR）和 Word（python-docx），保留标题层级、表格结构
- **🧩 结构感知切片** — 标题跟随内容、表格/代码块保持完整不切断，递归分割长文本
- **🔍 混合检索（Hybrid Search）** — 向量语义检索 + BM25 关键词检索 + BGE-Reranker 交叉精排，三路互补
- **💡 问题优化** — 结合对话历史自动重写模糊问题，解析指代词，提升检索精准度
- **📝 来源标注** — 每个回答强制标注引用来源（文件名 + 章节路径），可追溯可验证
- **🚫 拒绝编造** — 上下文信息不足时明确回答"根据现有资料无法确定"，不胡编乱造

## 🏗️ 技术架构

```
用户上传文档                 用户提问
    │                          │
    ▼                          ▼
┌─────────┐              ┌──────────┐
│  Parser │              │ 问题优化  │ ← DeepSeek Chat
├─────────┤              └────┬─────┘
│ PDF → MD│                   │
│ DOCX→MD │                   ▼
└────┬────┘          ┌─────────────────┐
     │               │  混合检索        │
     ▼               │ 向量 + BM25     │
┌─────────┐          │ + Reranker 重排 │
│ Chunker │          └────────┬────────┘
│ 结构切片│                   │
└────┬────┘                   ▼
     │               ┌─────────────────┐
     ▼               │  Prompt 组装    │
┌─────────┐          │ + DeepSeek 生成 │
│Embedding│          └────────┬────────┘
│BGE-Large│                   │
├─────────┤                   ▼
│ChromaDB │          带来源引用的答案
└─────────┘
```

### 模型选型

| 组件 | 模型 | 说明 |
|------|------|------|
| Embedding | `BAAI/bge-large-zh-v1.5` | 1024维，中文 SOTA，本地运行无 API 费用 |
| Reranker | `BAAI/bge-reranker-large` | Cross-encoder 精排，大幅提升召回精度 |
| LLM | `DeepSeek Chat` | 性价比极高的中文大模型，兼容 OpenAI SDK |
| 向量库 | `ChromaDB` | 轻量持久化，HNSW 索引，零配置 |

### 文档处理流程

```
PDF / DOCX
  → 版面解析（Docling / python-docx，跳过图片/文本框/OLE对象）
  → 结构化 Markdown（保留标题 # ##、表格 |...|、代码块 ```）
  → 结构感知切片（标题层级分组、表格不切断、递归分割）
  → BGE Embedding（1024维归一化向量）
  → ChromaDB 持久化存储
```

### 问答流程

```
用户问题 + 对话历史
  → 问题优化（DeepSeek 重写模糊问题、解析指代词）
  → 向量检索（语义相似 Top10）
  → BM25 检索（关键词匹配 Top10）
  → 合并去重（候选集 ≤ 20）
  → BGE-Reranker 精排（Cross-encoder 打分）
  → Prompt 组装（上下文 + 来源标注要求 + 防编造指令）
  → DeepSeek 生成答案
```

## 🚀 快速开始

### 1. 环境准备

```bash
git clone https://github.com/wwwwr99/RAG.git
cd RAG

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-api-key-here
```

获取 Key：https://platform.deepseek.com/api_keys

### 3. 启动服务

```bash
# 国内用户可选 HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=E:/dev/hf_cache

# 设置 API Key
export DEEPSEEK_API_KEY="sk-your-key"

# 启动
python app.py
```

浏览器访问 **http://localhost:7860**

### 4. 使用

1. **上传文档** — 切换到"📄 文档上传"标签，上传 PDF 或 DOCX
2. **开始提问** — 切换到"💬 智能问答"标签，输入问题
3. **支持追问** — 结合上文自动优化检索（如"它的增长原因是什么？"）

## 📁 项目结构

```
rag-project/
├── app.py                      # Gradio Web 入口
├── config.py                   # 全局配置（模型、参数）
├── requirements.txt            # 依赖清单
├── parser/                     # 文档解析模块
│   ├── pdf_parser.py           #   PDF → Markdown (Docling)
│   └── word_parser.py          #   Word → Markdown (跳过噪声)
├── chunker/                    # 结构感知切片
│   ├── splitter.py             #   递归文本分割器
│   └── markdown_chunker.py     #   Markdown → 语义 Chunk
├── vectordb/                   # 向量库管理
│   ├── embedder.py             #   BGE Embedding 封装
│   └── store.py                #   ChromaDB CRUD + 检索
├── retriever/                  # 多路召回 + 重排序
│   ├── bm25.py                 #   BM25 + 中英分词器
│   ├── reranker.py             #   BGE Reranker 封装
│   └── hybrid.py               #   编排器（向量+BM25+Rerank）
└── llm/                        # 问答接口
    ├── deepseek_client.py      #   DeepSeek API + Prompt 模板
    └── qa_pipeline.py          #   问答流水线
```

## 🛡️ 避坑设计

文档解析中常见的四个坑已规避：

| 坑 | 表现 | 解决方案 |
|----|------|----------|
| 内嵌图片 | `<w:drawing>` 混入文本 | 遍历 body 只取 `<w:p>` 和 `<w:tbl>` |
| 文本框 | `<mc:AlternateContent>` 干扰 | 不匹配的 XML 标签全部跳过 |
| OLE 对象 | 内嵌 Excel 导致解析混乱 | `<w:object>` 自动过滤 |
| 表格被切碎 | 跨 chunk 丢失行列 | 表格作为原子节点，整块嵌入不可拆分 |

## ⚙️ 配置说明

`config.py` 中的关键参数：

```python
# 切片
CHUNK_SIZE = 512          # 切片大小（字符）
CHUNK_OVERLAP = 50        # 重叠量

# 检索
TOP_K = 5                 # 最终返回文档数
VECTOR_TOP_K = 10         # 向量召回数
BM25_TOP_K = 10           # BM25 召回数
CANDIDATE_LIMIT = 20      # 合并候选集上限

# LLM
LLM_TEMPERATURE = 0.3     # 生成温度
REWRITE_THRESHOLD = 8     # 问题 ≤N 字符触发改写
```

## 📊 检索效果

三路召回对比测试（8 条测试语料）：

| 查询 | 向量 | BM25 | 混合 |
|------|------|------|------|
| "Python Web 框架" | 2/2 | 1/2 | **2/2** |
| "机器学习算法" | 2/2 | 2/2 | **2/2** |
| "Q1 销售额" | 1/1 | 1/1 | **1/1** |

> 混合检索发挥向量语义理解 + BM25 精确匹配的双重优势，配合 Reranker 精排达到最佳效果。

## 📄 License

MIT License
