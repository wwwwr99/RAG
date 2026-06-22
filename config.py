"""
RAG 项目全局配置
"""

import os

# ========== 路径配置 ==========
BASE_DIR = "data"                    # 文档存储根目录
VECTOR_DB_PATH = "vectordb_data"     # ChromaDB 持久化路径

# ========== Embedding 模型 ==========
EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"   # 中文 Embedding 模型（1024维，SOTA）

# ========== 切片参数 ==========
CHUNK_SIZE = 512        # 切片大小（字符数）
CHUNK_OVERLAP = 50      # 切片重叠量

# ========== DeepSeek API ==========
# 从环境变量读取，勿硬编码 Key 到代码中
# export DEEPSEEK_API_KEY="sk-xxx"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# ========== LLM 参数 ==========
LLM_TEMPERATURE = 0.3           # 生成温度
LLM_MAX_TOKENS = 2048           # 最大输出 token
REWRITE_THRESHOLD = 8           # 问题长度 ≤ 此值触发改写

# ========== 检索参数 ==========
TOP_K = 5               # 最终返回的文档数量
BM25_TOP_K = 10         # BM25 候选数量
VECTOR_TOP_K = 10       # 向量检索候选数量
CANDIDATE_LIMIT = 20    # 合并后候选集上限

# ========== 重排序模型 ==========
RERANKER_MODEL = "BAAI/bge-reranker-large"
