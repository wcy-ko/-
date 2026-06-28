"""
配置中心 —— 所有模块的单一配置来源。

职责:
    - 加载 .env 文件中的环境变量
    - 验证必需的配置项（API Key等）
    - 定义所有可调参数，方便统一修改
"""

import os
from dotenv import load_dotenv

# ============================================================
# 加载 .env 文件
# ============================================================
load_dotenv()

# ============================================================
# DeepSeek API 配置
# ============================================================
# 兼容两种环境变量名（用户可能用 OPENAI_API_KEY 或 DEEPSEEK_API_KEY）
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"

# ============================================================
# 模型配置
# ============================================================
# DeepSeek 聊天模型（兼容 OpenAI SDK）
LLM_MODEL: str = "deepseek-chat"

# 本地向量化（纯本地计算，零下载）
EMBEDDING_MODEL_NAME: str = "tfidf"
# TF-IDF 特征维度
EMBEDDING_DIM: int = 800

# ============================================================
# 文本分块配置
# ============================================================
CHUNK_SIZE: int = 800       # 每块最大 token 数
CHUNK_OVERLAP: int = 100    # 相邻块之间的重叠 token 数

# ============================================================
# 检索配置
# ============================================================
TOP_K: int = 6              # 每次检索返回的最相关文本块数量

# ============================================================
# 文件限制
# ============================================================
MAX_FILE_SIZE_MB: int = 20      # 单文件最大大小
SUPPORTED_EXTENSIONS: tuple = (".txt", ".pdf", ".md", ".py")

# ============================================================
# ChromaDB 配置
# ============================================================
CHROMA_PERSIST_DIR: str = "./chroma_db"
COLLECTION_NAME: str = "documents"


def validate_config() -> bool:
    """
    验证配置是否完整。

    在应用启动时调用，如果配置不完整则给出明确的提示信息。

    Returns:
        True 如果配置有效，否则 False
    """
    if not DEEPSEEK_API_KEY:
        print("=" * 60)
        print("[ERROR] 未找到 DeepSeek API Key！")
        print("=" * 60)
        print()
        print("请按以下步骤操作:")
        print("  1. 访问 https://platform.deepseek.com/api_keys")
        print("  2. 注册/登录 DeepSeek 账号")
        print("  3. 创建 API Key")
        print("  4. 将 .env.example 复制为 .env")
        print("  5. 将 API Key 填入 .env 文件:")
        print("     DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx")
        print()
        print("=" * 60)
        return False
    return True


# ============================================================
# 验证：模块加载时自动检查（仅在直接运行时）
# ============================================================
if __name__ == "__main__":
    if validate_config():
        print("[OK] 配置验证通过！")
        print(f"   LLM 模型:          {LLM_MODEL}")
        print(f"   Embedding 模型:    {EMBEDDING_MODEL_NAME}")
        print(f"   向量维度:          {EMBEDDING_DIM}")
        print(f"   分块大小:          {CHUNK_SIZE} tokens")
        print(f"   重叠大小:          {CHUNK_OVERLAP} tokens")
        print(f"   检索数量:          Top-{TOP_K}")
        print(f"   最大文件:          {MAX_FILE_SIZE_MB} MB")
        print(f"   ChromaDB:          {CHROMA_PERSIST_DIR}")
    else:
        exit(1)
