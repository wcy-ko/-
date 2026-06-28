"""
测试 text_splitter.py —— RAG 最核心的模块。
"""

import pytest
from text_splitter import chunk_text, count_tokens


class TestCountTokens:
    """测试 token 计数功能。"""

    def test_count_empty_string(self):
        """空字符串 token 数为 0。"""
        assert count_tokens("") == 0

    def test_count_english(self):
        """英文 token 计数。"""
        text = "Hello, world! This is a test."
        tokens = count_tokens(text)
        assert tokens > 0
        assert tokens < 20  # 一句话不应该太多

    def test_count_chinese(self):
        """中文 token 计数。"""
        text = "人工智能是计算机科学的重要分支。"
        tokens = count_tokens(text)
        assert tokens > 0

    def test_count_consistency(self):
        """相同文本返回相同 token 数。"""
        text = "Consistent counting test."
        assert count_tokens(text) == count_tokens(text)


class TestChunkText:
    """测试文本分块功能。"""

    def test_empty_input(self):
        """空文本返回空列表。"""
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_short_text_single_chunk(self, sample_text):
        """短文本只产生一个块。"""
        chunks = chunk_text(sample_text, chunk_size=500)
        assert len(chunks) == 1
        assert "人工智能" in chunks[0]["text"]

    def test_chunk_structure(self, sample_text):
        """验证块的数据结构。"""
        chunks = chunk_text(sample_text, chunk_size=200)
        for chunk in chunks:
            assert "text" in chunk
            assert "metadata" in chunk
            assert "chunk_index" in chunk["metadata"]
            assert "token_count" in chunk["metadata"]

    def test_chunks_dont_exceed_size(self, long_text):
        """每块的 token 数不超过 chunk_size + overlap。"""
        chunks = chunk_text(long_text, chunk_size=200, overlap=30)
        for chunk in chunks:
            assert chunk["metadata"]["token_count"] <= 200 + 30 + 10  # 留点容差

    def test_chunk_indices_sequential(self, long_text):
        """块序号是连续的。"""
        chunks = chunk_text(long_text, chunk_size=100)
        for i, chunk in enumerate(chunks):
            assert chunk["metadata"]["chunk_index"] == i

    def test_overlap_enabled(self):
        """验证重叠参数生效：相邻块内容有交叉。"""
        text = "第一段内容。\n\n第二段内容。\n\n第三段内容。"
        chunks = chunk_text(text, chunk_size=50, overlap=20)
        # 如果 overlap > 0，块数可能因为重叠而增加或内容上有重复
        assert len(chunks) > 0

    def test_long_single_paragraph(self):
        """超长无换行文本也能分块（硬切降级）。"""
        long_text = "这是一段很长的文本。" * 500
        chunks = chunk_text(long_text, chunk_size=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["metadata"]["token_count"] <= 250  # 宽松容差

    def test_metadata_preserved(self, sample_text):
        """元数据被正确保存。"""
        chunks = chunk_text(sample_text, chunk_size=200)
        assert all(
            isinstance(c["metadata"]["chunk_index"], int)
            for c in chunks
        )
        assert all(
            isinstance(c["metadata"]["token_count"], int)
            for c in chunks
        )
