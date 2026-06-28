"""
文档处理器 —— 从各种格式的文件中提取纯文本。

职责:
    - 根据文件扩展名分派到对应的解析器
    - 提取纯文本内容
    - 提供文件元信息

支持的格式:
    - .txt   — 纯文本（直接读取）
    - .pdf   — PDF 文档（PyPDF2）
    - .md    — Markdown（作为纯文本读取）
    - .py    — Python 代码（作为纯文本读取）
"""

import os
from pathlib import Path
from typing import Optional

import config


def extract_text(file_path: str) -> str:
    """
    从文件中提取纯文本。

    根据文件扩展名自动选择解析器。

    Args:
        file_path: 文件路径

    Returns:
        提取的纯文本字符串

    Raises:
        ValueError: 文件格式不支持
        FileNotFoundError: 文件不存在
        RuntimeError: 文件解析失败
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = Path(file_path).suffix.lower()

    if ext not in config.SUPPORTED_EXTENSIONS:
        supported = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise ValueError(
            f"不支持的文件格式 '{ext}'。\n"
            f"支持的格式: {supported}"
        )

    if ext == ".pdf":
        return _extract_from_pdf(file_path)
    else:
        # .txt, .md, .py 等都作为纯文本处理
        return _extract_from_text(file_path)


def _extract_from_text(file_path: str) -> str:
    """
    从纯文本文件中读取内容。

    尝试多种编码以防乱码。
    """
    # 尝试的编码顺序：UTF-8 → GBK → Latin-1（兜底）
    for encoding in ["utf-8", "gbk", "latin-1"]:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                text = f.read().strip()
            if not text:
                raise ValueError("文件内容为空。")
            return text
        except UnicodeDecodeError:
            continue
        except ValueError:
            raise

    raise RuntimeError("无法解码文件内容，请确认文件编码为 UTF-8。")


def _extract_from_pdf(file_path: str) -> str:
    """
    从 PDF 文件中提取文本。

    使用 PyPDF2 逐页读取并拼接。
    """
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError(
            "需要安装 PyPDF2 来读取 PDF 文件。\n"
            "请运行: pip install PyPDF2"
        )

    try:
        reader = PdfReader(file_path)
    except Exception as e:
        raise RuntimeError(f"无法打开 PDF 文件（文件可能已损坏）: {e}")

    if len(reader.pages) == 0:
        raise ValueError("PDF 文件没有页面内容。")

    text_parts: list[str] = []

    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text.strip())
        except Exception:
            # 某些页面可能无法提取文本（如图片页），跳过
            continue

    full_text = "\n\n".join(text_parts).strip()

    if not full_text:
        raise RuntimeError(
            "PDF 文件中未提取到可读文本。\n"
            "可能原因: PDF 是扫描版（图片），或内容受保护。"
        )

    return full_text


def get_file_metadata(file_path: str) -> dict:
    """
    获取文件的元信息。

    Args:
        file_path: 文件路径

    Returns:
        包含 name, size_bytes, size_display, type, pages 的字典
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    stat = os.stat(file_path)
    size_bytes = stat.st_size

    # 格式化文件大小
    if size_bytes >= 1024 * 1024:
        size_display = f"{size_bytes / (1024 * 1024):.1f} MB"
    elif size_bytes >= 1024:
        size_display = f"{size_bytes / 1024:.1f} KB"
    else:
        size_display = f"{size_bytes} B"

    metadata = {
        "name": path.name,
        "size_bytes": size_bytes,
        "size_display": size_display,
        "type": ext,
    }

    # PDF 额外统计页数
    if ext == ".pdf":
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            metadata["pages"] = len(reader.pages)
        except Exception:
            metadata["pages"] = None  # 无法读取时不报错

    return metadata


if __name__ == "__main__":
    # 简单自测：用当前文件作为测试
    print("--- 测试 TXT ---")
    text = extract_text(__file__)
    print(f"提取了 {len(text)} 个字符")
    print(f"前100字: {text[:100]}...")

    print("\n--- 元信息 ---")
    meta = get_file_metadata(__file__)
    for k, v in meta.items():
        print(f"  {k}: {v}")
