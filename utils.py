"""
工具函数 —— 通用辅助功能。

职责:
    - 文件大小校验
    - Token 数量格式化
    - 文件名清理
    - 性能计时
"""

import os
import re
import time
from pathlib import Path


def validate_file_size(file_path: str, max_size_mb: int = 20) -> tuple[bool, str]:
    """
    检查文件大小是否在限制范围内。

    Args:
        file_path: 文件路径
        max_size_mb: 最大允许大小（MB）

    Returns:
        (是否通过, 消息)
    """
    try:
        size_bytes = os.path.getsize(file_path)
        size_mb = size_bytes / (1024 * 1024)

        if size_bytes == 0:
            return False, "文件为空，请上传包含内容的文件。"

        if size_mb > max_size_mb:
            return False, f"文件过大 ({size_mb:.1f} MB)，请上传小于 {max_size_mb} MB 的文件。"

        return True, f"文件大小: {size_mb:.1f} MB"

    except OSError as e:
        return False, f"无法读取文件: {e}"


def format_token_count(count: int) -> str:
    """
    将 token 数格式化为人类可读的形式。

    Args:
        count: token 数量

    Returns:
        格式化后的字符串，如 "1.2K tokens"
    """
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M tokens"
    elif count >= 1_000:
        return f"{count / 1_000:.1f}K tokens"
    else:
        return f"{count} tokens"


def format_file_size(size_bytes: int) -> str:
    """
    将字节数格式化为人类可读的形式。

    Args:
        size_bytes: 字节数

    Returns:
        格式化后的字符串，如 "1.5 MB"
    """
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    elif size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes} B"


def sanitize_filename(filename: str) -> str:
    """
    清理文件名，移除不安全字符。

    用于生成 ChromaDB collection 名称时确保安全。

    Args:
        filename: 原始文件名

    Returns:
        清理后的文件名（只保留字母数字、下划线、连字符）
    """
    # 去掉扩展名
    name = Path(filename).stem
    # 替换非安全字符为下划线
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    # 去掉连续的下划线
    safe_name = re.sub(r"_+", "_", safe_name)
    # 去掉首尾下划线
    safe_name = safe_name.strip("_")
    # 如果清理后为空，使用默认名
    return safe_name if safe_name else "document"


class Timer:
    """
    简单的性能计时器，可用作上下文管理器。

    Usage:
        with Timer("文本分块"):
            chunks = chunk_text(text)

    输出:
        ⏱ 文本分块 耗时: 1.23s
    """

    def __init__(self, label: str = "操作"):
        self.label = label
        self.start_time: float = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.start_time
        if elapsed < 1:
            print(f"[TIMER] {self.label} 耗时: {elapsed * 1000:.0f}ms")
        else:
            print(f"[TIMER] {self.label} 耗时: {elapsed:.2f}s")


if __name__ == "__main__":
    # 简单自测
    print("--- validate_file_size ---")
    print(validate_file_size(__file__, max_size_mb=20))

    print("\n--- format_token_count ---")
    print(format_token_count(500))
    print(format_token_count(1500))
    print(format_token_count(1500000))

    print("\n--- sanitize_filename ---")
    print(sanitize_filename("My Document (v2).pdf"))
    print(sanitize_filename("!!!$$$.txt"))
    print(sanitize_filename(""))

    print("\n--- Timer ---")
    with Timer("自测"):
        time.sleep(0.5)
