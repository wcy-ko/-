"""
LLM 服务 —— 调用 DeepSeek 模型生成回答。

职责:
    - 组装 Prompt（系统指令 + 检索到的上下文 + 用户问题）
    - 调用 DeepSeek Chat API（兼容 OpenAI SDK）
    - 解析响应，提取答案和来源引用
    - 记录 token 使用量

Prompt 工程说明:
    系统指令是 RAG 质量的关键。它要求模型:
    1. 只基于提供的上下文回答（防止幻觉）
    2. 不知道时说"不知道"（诚实）
    3. 标注来源块序号（可追溯）
"""

from openai import OpenAI

import config


# DeepSeek 客户端（全局单例）
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    """获取或创建 DeepSeek 客户端实例。"""
    global _client
    if _client is None:
        if not config.DEEPSEEK_API_KEY:
            raise RuntimeError(
                "[ERROR] 未配置 DeepSeek API Key。\n"
                "请将 .env.example 复制为 .env 并填入你的 API Key。"
            )
        _client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,  # DeepSeek 的 API 地址
        )
    return _client


# ============================================================
# 系统指令 —— 这是 RAG 回答质量的"灵魂"
# ============================================================
SYSTEM_PROMPT = """你是一个专业的文档分析助手。请根据提供的文档片段回答用户的问题。

## 核心规则:
1. **尽力回答**: 即使文档片段不完整，也请基于已有信息尽力给出有帮助的回答
2. **合理推断**: 可以从上下文进行合理推断和总结，标注推断依据
3. **标注来源**: 引用具体片段时标注 [来源X]
4. **友好实用**: 用清晰、有帮助的方式回答，把文档里的关键信息提炼出来

## 回答格式:
[基于文档的综合回答]

---
**信息来源:**
- [来源1] 关键内容摘要
- [来源2] 关键内容摘要
"""


def generate_answer(
    question: str,
    context_chunks: list[dict],
    model: str | None = None,
    max_context_tokens: int = 3000,
) -> dict:
    """
    基于检索到的上下文生成回答。

    这是 RAG 流程的最后一步：检索 → 增强 → 生成。

    Args:
        question: 用户的问题
        context_chunks: 从向量库检索到的相关文本块列表
                        每块含 "text" 和 "score" 字段
        model: 使用的模型（默认 deepseek-chat）
        max_context_tokens: 上下文最大 token 数

    Returns:
        {
            "answer": str,          # 生成的回答
            "sources": list[dict],  # 使用的来源（文本块引用）
            "usage": {
                "prompt_tokens": int,
                "completion_tokens": int,
                "total_tokens": int,
            }
        }

    Raises:
        RuntimeError: API 调用失败
    """
    if model is None:
        model = config.LLM_MODEL

    # ================================================================
    # 构建上下文文本
    # ================================================================
    from text_splitter import count_tokens

    context_parts: list[str] = []
    total_context_tokens = 0

    for i, chunk in enumerate(context_chunks):
        chunk_text = chunk["text"]
        chunk_tokens = count_tokens(chunk_text)

        if total_context_tokens + chunk_tokens > max_context_tokens:
            break

        context_parts.append(
            f"[来源{i + 1}] (相似度: {chunk.get('score', 'N/A')})\n{chunk_text}"
        )
        total_context_tokens += chunk_tokens

    context_text = "\n\n---\n\n".join(context_parts)

    # ================================================================
    # 构建用户消息
    # ================================================================
    user_message = f"""## 文档上下文

{context_text}

---

## 用户问题

{question}

请基于以上文档上下文回答问题。如果上下文中找不到相关信息，请直接说"根据提供的文档，没有找到相关信息"。"""

    # ================================================================
    # 调用 DeepSeek API
    # ================================================================
    client = _get_client()

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
    except Exception as e:
        raise RuntimeError(f"DeepSeek API 调用失败: {e}")

    # ================================================================
    # 解析响应
    # ================================================================
    choice = response.choices[0]
    answer = choice.message.content or ""

    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
        "total_tokens": response.usage.total_tokens if response.usage else 0,
    }

    # 构建来源列表（传给 UI 展示）
    sources = []
    for i, chunk in enumerate(context_chunks[:len(context_parts)]):
        sources.append({
            "index": i + 1,
            "text": chunk["text"][:200] + ("..." if len(chunk["text"]) > 200 else ""),
            "score": chunk.get("score", 0),
            "metadata": chunk.get("metadata", {}),
        })

    return {
        "answer": answer,
        "sources": sources,
        "usage": usage,
    }


if __name__ == "__main__":
    if not config.validate_config():
        exit(1)

    print("--- LLM 服务自测 (DeepSeek) ---")

    mock_context = [
        {
            "text": "RAG（Retrieval-Augmented Generation）是一种结合了信息检索和文本生成的AI技术。它先检索相关文档，再让LLM基于这些文档生成回答。",
            "score": 0.95,
            "metadata": {"chunk_index": 3},
        },
        {
            "text": "RAG能有效减少大语言模型的'幻觉'问题，因为回答被限定在检索到的文档范围内。",
            "score": 0.82,
            "metadata": {"chunk_index": 5},
        },
    ]

    question = "什么是RAG？它有什么优点？"

    try:
        result = generate_answer(question, mock_context)
        print(f"\n问题: {question}")
        print(f"\n回答:\n{result['answer']}")
        print(f"\n来源数: {len(result['sources'])}")
        print(f"Token用量: {result['usage']}")
        print("\n[OK] DeepSeek LLM 服务正常！")
    except Exception as e:
        print(f"[ERROR] {e}")
