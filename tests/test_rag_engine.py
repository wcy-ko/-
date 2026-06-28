"""
测试 rag_engine.py —— RAG 完整流水线。
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestRagEngine:
    """测试 RAG 引擎的错误处理路径（不实际调用 Embedding 模型）。"""

    def test_ingest_nonexistent_file(self):
        """入库不存在的文件返回错误。"""
        from rag_engine import ingest_document
        result = ingest_document("/nonexistent/file.pdf")
        assert result["status"] == "error"

    def test_ingest_unsupported_format(self):
        """不支持的格式在文档提取阶段就返回错误，不会触发 Embedding。"""
        from rag_engine import ingest_document

        # 创建一个 .xyz 后缀的文件（不支持）
        fake_path = os.path.join(
            os.path.dirname(__file__), "fixtures", "fake.xyz"
        )
        with open(fake_path, "w", encoding="utf-8") as f:
            f.write("test content")

        try:
            result = ingest_document(fake_path)
            assert result["status"] == "error"
        finally:
            os.unlink(fake_path)

    def test_ask_without_document(self):
        """没有文档时提问返回错误。"""
        from rag_engine import ask_question, clear_documents
        clear_documents()
        result = ask_question("测试问题")
        assert result["status"] == "error"
        assert "上传文档" in result.get("message", "")

    def test_clear_documents(self):
        """清空文档成功。"""
        from rag_engine import clear_documents
        result = clear_documents()
        assert result["status"] == "ok"
