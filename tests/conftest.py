"""
测试配置和共享 fixtures。
"""

import sys
import os
import pytest

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- Fixtures ----

@pytest.fixture
def sample_text():
    """示例文本：用于测试分块和处理。"""
    return "人工智能是计算机科学的重要分支。它研究如何让计算机模拟人类智能。深度学习是人工智能的核心技术之一。"


@pytest.fixture
def long_text():
    """长文本：用于测试分块行为。"""
    return "RAG是一种结合检索和生成的AI技术。\n\n它的工作流程包括问题向量化、语义检索、上下文增强和答案生成。\n\nRAG的主要优点是减少幻觉、实时更新和可追溯。"


@pytest.fixture
def sample_file_path():
    """示例 TXT 文件路径。"""
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "fixtures",
        "sample.txt",
    )


@pytest.fixture
def sample_chunks():
    """模拟的文本块列表。"""
    return [
        {
            "text": "RAG是一种结合检索和生成的AI技术。",
            "metadata": {"chunk_index": 0, "token_count": 15},
        },
        {
            "text": "它的工作流程包括问题向量化和语义检索。",
            "metadata": {"chunk_index": 1, "token_count": 12},
        },
        {
            "text": "RAG的主要优点是减少幻觉和可追溯。",
            "metadata": {"chunk_index": 2, "token_count": 10},
        },
    ]


@pytest.fixture
def mock_embedding():
    """模拟的 1536 维向量。"""
    import random
    random.seed(42)
    return [random.random() for _ in range(1536)]


@pytest.fixture
def mock_embeddings():
    """模拟的批量向量。"""
    import random
    random.seed(42)
    return [[random.random() for _ in range(1536)] for _ in range(3)]
