"""
RAG 引擎 —— 整个系统的编排器。

职责:
    - 串联文档入库流程: 加载 → 分块 → 向量化 → 存储
    - 串联问答流程: 向量化问题 → 语义检索 → 生成回答
    - 管理 ChromaDB 集合生命周期
    - 向 UI 层提供简洁的两方法接口
"""

import os
from typing import Optional

import config
from document_processor import extract_text, get_file_metadata
from text_splitter import chunk_text, count_tokens
from embedding_service import embed_texts, embed_single
from vector_store import (
    get_collection,
    add_documents,
    search,
    reset_collection,
    get_collection_stats,
)
from llm_service import generate_answer


# ============================================================
# 全局状态（追踪当前加载的文档）
# ============================================================
_current_file: str | None = None
_current_collection: str = config.COLLECTION_NAME


def ingest_document(file_path: str) -> dict:
    """
    文档入库：完整的 ETL 流水线。

    1. 从文件中提取纯文本
    2. 将文本递归分块
    3. 将每块转为向量
    4. 存入 ChromaDB

    Args:
        file_path: 要处理的文件路径

    Returns:
        {
            "status": "ok" | "error",
            "message": str,
            "file_metadata": dict,
            "total_tokens": int,
            "chunks_created": int,
            "collection_name": str,
        }
    """
    global _current_file

    try:
        # ---- 第1步: 提取文本 ----
        raw_text = extract_text(file_path)
        file_meta = get_file_metadata(file_path)

        # ---- 第2步: 文本分块 ----
        chunks = chunk_text(
            raw_text,
            chunk_size=config.CHUNK_SIZE,
            overlap=config.CHUNK_OVERLAP,
        )

        if not chunks:
            return {
                "status": "error",
                "message": "文本分块后没有内容。文件可能太短或为空。",
            }

        # ---- 第3步: 向量化 ----
        chunk_texts = [c["text"] for c in chunks]
        embeddings = embed_texts(chunk_texts)

        # ---- 第4步: 存储 ----
        # 新文档替换旧文档：先清空集合
        collection = get_collection(name=_current_collection)

        # 如果之前有文档，先清空
        if get_collection_stats(collection)["count"] > 0:
            reset_collection(name=_current_collection)
            collection = get_collection(name=_current_collection)

        # 批量写入
        add_documents(collection, chunks, embeddings)

        # ---- 统计信息 ----
        total_tokens = sum(c["metadata"]["token_count"] for c in chunks)

        _current_file = file_path

        return {
            "status": "ok",
            "message": f"成功处理 '{file_meta['name']}'",
            "file_metadata": file_meta,
            "total_tokens": total_tokens,
            "chunks_created": len(chunks),
            "collection_name": _current_collection,
        }

    except FileNotFoundError as e:
        return {"status": "error", "message": str(e)}
    except ValueError as e:
        return {"status": "error", "message": str(e)}
    except RuntimeError as e:
        return {"status": "error", "message": str(e)}
    except Exception as e:
        return {
            "status": "error",
            "message": f"未知错误: {type(e).__name__}: {e}",
        }


def ask_question(question: str, top_k: int | None = None) -> dict:
    """
    问答：基于已入库的文档回答用户问题。

    1. 将问题转为向量
    2. 在向量库中语义搜索相关文本块
    3. 将检索结果作为上下文，让 LLM 生成回答

    Args:
        question: 用户的问题
        top_k: 检索的相关文本块数量（默认使用配置中的值）

    Returns:
        {
            "status": "ok" | "error",
            "question": str,
            "answer": str,
            "sources": list[dict],
            "usage": dict,
        }
    """
    if top_k is None:
        top_k = config.TOP_K

    try:
        # ---- 检查是否有已入库的文档 ----
        collection = get_collection(name=_current_collection)
        stats = get_collection_stats(collection)

        if stats["count"] == 0:
            return {
                "status": "error",
                "question": question,
                "answer": "",
                "message": "还没有上传文档。请先在侧边栏上传一个 PDF 或 TXT 文件。",
            }

        # ---- 第1步: 向量化问题 ----
        query_embedding = embed_single(question)

        # ---- 第2步: 语义检索 ----
        search_results = search(collection, query_embedding, top_k=top_k)

        if not search_results:
            return {
                "status": "error",
                "question": question,
                "answer": "",
                "message": "在文档中没有找到相关内容。请尝试换个问法。",
            }

        # ---- 第3步: 生成回答 ----
        llm_result = generate_answer(question, search_results)

        return {
            "status": "ok",
            "question": question,
            "answer": llm_result["answer"],
            "sources": llm_result["sources"],
            "usage": llm_result["usage"],
        }

    except RuntimeError as e:
        return {
            "status": "error",
            "question": question,
            "answer": "",
            "message": str(e),
        }
    except Exception as e:
        return {
            "status": "error",
            "question": question,
            "answer": "",
            "message": f"未知错误: {type(e).__name__}: {e}",
        }


def clear_documents() -> dict:
    """
    清空所有已入库的文档。

    Returns:
        {"status": "ok", "message": str}
    """
    global _current_file
    try:
        reset_collection(name=_current_collection)
        _current_file = None
        return {"status": "ok", "message": "已清空所有文档。"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def get_current_file() -> str | None:
    """获取当前加载的文件路径。"""
    global _current_file
    return _current_file


if __name__ == "__main__":
    # 集成测试：用示例文本模拟完整流程
    import tempfile

    print("=" * 60)
    print("RAG 引擎集成测试")
    print("=" * 60)

    # 创建临时测试文件
    test_content = """
RAG（Retrieval-Augmented Generation）是一种结合信息检索和文本生成的技术。

RAG的工作流程如下：
1. 用户提出问题
2. 系统将问题转换为向量
3. 在知识库中检索最相关的文档片段
4. 将这些片段作为上下文，让大语言模型生成回答
5. 返回带有来源引用的答案

RAG的主要优点包括：
- 减少幻觉：回答基于真实文档
- 实时更新：知识库可以随时更新
- 可追溯：每个回答都有来源依据
- 成本低：不需要重新训练模型
""".strip()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(test_content)
        test_file = f.name

    try:
        # 测试入库
        print("\n[1] 测试文档入库...")
        result = ingest_document(test_file)
        print(f"  状态: {result.get('status')}")
        print(f"  消息: {result.get('message')}")
        print(f"  块数: {result.get('chunks_created')}")
        print(f"  Token: {result.get('total_tokens')}")

        if result["status"] != "ok":
            print(f"  [ERROR] 入库失败: {result.get('message')}")
            exit(1)

        # 测试问答
        print("\n[2] 测试问答...")
        qa_result = ask_question("什么是RAG？它有什么优点？")
        print(f"  状态: {qa_result.get('status')}")

        if qa_result["status"] == "ok":
            print(f"  回答:\n{qa_result['answer'][:300]}...")
            print(f"  来源: {len(qa_result['sources'])} 条")
            print(f"  Token: {qa_result.get('usage')}")
        else:
            print(f"  [ERROR] 问答失败: {qa_result.get('message')}")

        # 测试清空
        print("\n[3] 测试清空...")
        clear_result = clear_documents()
        print(f"  状态: {clear_result['status']}")

        print("\n[OK] 集成测试完成！")

    finally:
        os.unlink(test_file)  # 清理临时文件
