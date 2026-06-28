"""
测试 vector_store.py —— ChromaDB 增删查操作。
"""

import pytest
import os
from vector_store import (
    get_collection,
    add_documents,
    search,
    reset_collection,
    get_collection_stats,
)


class TestVectorStore:
    """测试 ChromaDB 向量存储。"""

    def test_get_collection_creates(self):
        """首次获取集合会自动创建。"""
        collection = get_collection("test_get_create")
        stats = get_collection_stats(collection)
        assert stats["name"] == "test_get_create"
        assert stats["count"] == 0

    def test_add_and_search(self, sample_chunks, mock_embeddings):
        """添加文档后可以搜索到。"""
        collection = get_collection("test_add_search")

        # 清空开始
        reset_collection("test_add_search")
        collection = get_collection("test_add_search")

        # 添加
        count = add_documents(collection, sample_chunks, mock_embeddings)
        assert count == 3

        # 搜索
        results = search(collection, mock_embeddings[0], top_k=2)
        assert len(results) == 2
        assert "text" in results[0]
        assert "score" in results[0]

    def test_search_empty_collection(self):
        """空集合搜索返回空。"""
        collection = get_collection("test_empty_search")
        reset_collection("test_empty_search")
        collection = get_collection("test_empty_search")

        import random
        dummy_vec = [random.random() for _ in range(1536)]
        results = search(collection, dummy_vec)
        assert results == []

    def test_reset_clears_all(self, sample_chunks, mock_embeddings):
        """清空后文档数为0。"""
        collection = get_collection("test_reset")
        add_documents(collection, sample_chunks, mock_embeddings)
        assert collection.count() > 0

        reset_collection("test_reset")
        collection = get_collection("test_reset")
        assert collection.count() == 0

    def test_stats_accurate(self, sample_chunks, mock_embeddings):
        """统计信息准确。"""
        collection = get_collection("test_stats")
        reset_collection("test_stats")
        collection = get_collection("test_stats")

        add_documents(collection, sample_chunks, mock_embeddings)
        stats = get_collection_stats(collection)
        assert stats["count"] == 3

    def test_mismatched_chunks_embeddings(self, sample_chunks):
        """块数与向量数不匹配时抛出错误。"""
        collection = get_collection("test_mismatch")
        import random
        too_few_embeddings = [[random.random() for _ in range(1536)]]

        with pytest.raises(ValueError, match="不匹配"):
            add_documents(collection, sample_chunks, too_few_embeddings)
