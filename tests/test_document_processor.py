"""
测试 document_processor.py —— 文档加载和文本提取。
"""

import os
import pytest
from document_processor import extract_text, get_file_metadata


class TestExtractText:
    """测试文本提取功能。"""

    def test_extract_txt(self, sample_file_path):
        """从 TXT 文件提取文本。"""
        text = extract_text(sample_file_path)
        assert len(text) > 0
        assert "RAG" in text

    def test_extract_py_file(self):
        """从 Python 文件提取文本（自举测试）。"""
        # 用测试文件自身来测
        text = extract_text(__file__)
        assert len(text) > 0
        assert "test_extract_py_file" in text

    def test_file_not_found(self):
        """不存在的文件抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            extract_text("/nonexistent/file.txt")

    def test_unsupported_format(self):
        """不支持的格式抛出 ValueError。"""
        # 创建一个假的 .xyz 文件
        fake_path = os.path.join(
            os.path.dirname(__file__), "fixtures", "fake.xyz"
        )
        with open(fake_path, "w") as f:
            f.write("test")
        try:
            with pytest.raises(ValueError, match="不支持"):
                extract_text(fake_path)
        finally:
            os.unlink(fake_path)

    def test_empty_file_raises(self):
        """空文件抛出错误。"""
        empty_path = os.path.join(
            os.path.dirname(__file__), "fixtures", "empty.txt"
        )
        with open(empty_path, "w") as f:
            f.write("")
        try:
            with pytest.raises(ValueError, match="空"):
                extract_text(empty_path)
        finally:
            os.unlink(empty_path)


class TestGetFileMetadata:
    """测试文件元信息获取。"""

    def test_metadata_txt(self, sample_file_path):
        """TXT 文件元信息。"""
        meta = get_file_metadata(sample_file_path)
        assert meta["name"] == "sample.txt"
        assert meta["type"] == ".txt"
        assert meta["size_bytes"] > 0
        assert "size_display" in meta

    def test_metadata_py(self):
        """Python 文件元信息。"""
        meta = get_file_metadata(__file__)
        assert meta["type"] == ".py"
        assert "pages" not in meta  # 非 PDF 没有页数
