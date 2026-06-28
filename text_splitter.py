"""
文本分块器 —— RAG 系统中最核心的模块。

职责:
    - 使用 tiktoken 精确计算 token 数
    - 递归地将长文本分割为固定大小的文本块
    - 块与块之间保留重叠，确保上下文连续性

算法说明 (面试重点！):
    这是一个"递归字符分割器"（Recursive Character Text Splitter），
    类似于 LangChain 的 RecursiveCharacterTextSplitter，但只有 ~60 行。

    工作原理:
    1. 定义分隔符优先级: 段落(\\n\\n) > 换行(\\n) > 句号(. ) > 空格 > 字符
    2. 先尝试用最高优先级分隔符切分文本
    3. 如果某段仍然超过 chunk_size，递归用下一个分隔符切分
    4. 当所有分隔符都试过后，按最大长度硬切（确保不超限）
    5. 相邻块之间有 overlap 个 token 的重叠，保证上下文不断裂
"""

import tiktoken
from typing import Optional

import config


def count_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """
    计算文本的 token 数量。

    使用 OpenAI 官方的 tiktoken 库，与 API 计费方式一致。

    Args:
        text: 要计算的文本
        model: 模型名称（用于选择对应的 tokenizer）

    Returns:
        token 数量
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        # 如果模型不在 tiktoken 的映射中，使用 cl100k_base（最通用的）
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[dict]:
    """
    将长文本递归分割为固定大小的文本块。

    这是 RAG 系统的核心 —— 分块质量直接影响检索和回答质量。

    Args:
        text: 要分割的原始文本
        chunk_size: 每块最大 token 数（默认 800）
        overlap: 相邻块之间的重叠 token 数（默认 100）

    Returns:
        文本块列表，每块包含:
        {
            "text": str,           # 文本块内容
            "metadata": {
                "chunk_index": int,    # 块序号（从0开始）
                "token_count": int,    # 实际 token 数
            }
        }
    """
    if not text or not text.strip():
        return []

    # ================================================================
    # 分隔符优先级：段落 → 行 → 句子 → 空格 → 字符
    # 按这个顺序尝试，优先在"自然断点"处切分
    # ================================================================
    separators = ["\n\n", "\n", "。", ". ", " ", ""]

    # ================================================================
    # 递归分割函数
    # ================================================================
    def _split_recursive(text_to_split: str, seps: list[str]) -> list[str]:
        """
        递归地用分隔符列表切分文本。

        每次取第一个分隔符尝试切分；如果某段仍超长，
        则用下一个分隔符递归切分该段。
        """
        # 取当前要用的分隔符
        separator = seps[0]
        remaining_seps = seps[1:]

        # 按当前分隔符切分
        if separator:
            parts = text_to_split.split(separator)
        else:
            # 空分隔符 = 字符级别，不能再分了
            parts = list(text_to_split)

        # 存放本轮结果
        final_chunks: list[str] = []

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # 如果这段没超长，直接保留
            if count_tokens(part) <= chunk_size:
                final_chunks.append(part)
            # 如果还有更细的分隔符，递归切分
            elif remaining_seps:
                final_chunks.extend(_split_recursive(part, remaining_seps))
            else:
                # 所有分隔符都用完了，只能硬切
                # 按字符硬切（token 层面做不到精确，用字符近似）
                final_chunks.extend(_hard_split(part))

        return final_chunks

    def _hard_split(text_to_split: str) -> list[str]:
        """
        当所有分隔符都无法切分时，按最大长度强制切分。

        这是一种"降级策略"——理论上很少触发，但保证了鲁棒性。
        """
        chunks: list[str] = []
        # 用字符数近似：假设中文 ~1 char/token, 英文 ~4 chars/token
        # 这里用 3 chars/token 作为折中估计
        max_chars = chunk_size * 3

        for i in range(0, len(text_to_split), max_chars - overlap * 3):
            chunk = text_to_split[i : i + max_chars]
            chunk = chunk.strip()
            if chunk:
                chunks.append(chunk)

        return chunks

    # ================================================================
    # 执行分割
    # ================================================================
    raw_chunks = _split_recursive(text, separators)

    # ================================================================
    # 加入重叠：每个块与前后块有 overlap token 的重叠
    # 这保证了答案可能跨越块边界时不会丢失上下文
    # ================================================================
    result_chunks: list[dict] = []

    for i, chunk_text_content in enumerate(raw_chunks):
        # 如果不是第一块，在前面加上重叠内容
        if i > 0 and overlap > 0:
            prev_chunk = raw_chunks[i - 1]
            # 取前一块的末尾部分作为重叠
            overlap_text = _get_tail_tokens(prev_chunk, overlap)
            chunk_text_content = overlap_text + "\n" + chunk_text_content

        token_count = count_tokens(chunk_text_content)

        result_chunks.append({
            "text": chunk_text_content,
            "metadata": {
                "chunk_index": i,
                "token_count": token_count,
            }
        })

    return result_chunks


def _get_tail_tokens(text: str, n_tokens: int) -> str:
    """
    获取文本末尾大约 n_tokens 的内容。

    用于生成重叠区域。

    Args:
        text: 源文本
        n_tokens: 需要的 token 数

    Returns:
        文本末尾的片段
    """
    # 简单策略：取末尾字符（字符数 ≈ token 数 * 3）
    # 这是近似计算，但对于重叠来说精度足够
    chars_to_take = min(len(text), n_tokens * 3)
    return text[-chars_to_take:]


if __name__ == "__main__":
    # ================================================================
    # 自测：用一段示例文本验证分块效果
    # ================================================================
    sample_text = """
第一章 人工智能概述

人工智能（Artificial Intelligence，简称AI）是计算机科学的一个重要分支，
旨在创建能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。

1.1 发展历程

人工智能的发展经历了多次起伏。1956年达特茅斯会议被认为是AI诞生的标志。
此后，AI经历了符号主义、连接主义和行为主义三个主要流派的发展。

深度学习是近年来AI领域最大的突破。通过多层神经网络，计算机能够从海量数据中
自动学习特征表示，在图像识别、语音识别、自然语言处理等领域取得了革命性进展。

1.2 大语言模型

大语言模型（Large Language Model, LLM）是基于Transformer架构的大规模预训练
语言模型。GPT系列、Claude系列等模型通过在海量文本数据上预训练，获得了强大
的语言理解和生成能力。

RAG（检索增强生成）是当前LLM应用的重要范式。它通过将用户问题与外部知识库
进行语义匹配，检索相关文档片段，然后让LLM基于这些片段生成准确、有来源的答案。
这种方法有效缓解了LLM的"幻觉"问题。
""".strip()

    print("=" * 60)
    print("文本分块器自测")
    print("=" * 60)

    total_tokens = count_tokens(sample_text)
    print(f"\n原文 token 总数: {total_tokens}")

    chunks = chunk_text(sample_text, chunk_size=200, overlap=30)

    print(f"\n生成 {len(chunks)} 个文本块:\n")

    for chunk in chunks:
        idx = chunk["metadata"]["chunk_index"]
        tokens = chunk["metadata"]["token_count"]
        preview = chunk["text"][:80].replace("\n", " ")
        print(f"[块 {idx}] {tokens} tokens | {preview}...")
        print(f"         {'─' * 60}")

    # 验证：每块都不应超过 chunk_size
    all_ok = all(
        c["metadata"]["token_count"] <= 200 + 30  # chunk_size + overlap 容差
        for c in chunks
    )
    print(f"\n[OK] 所有块大小合规: {all_ok}")
