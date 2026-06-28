"""
向量存储 —— 管理 ChromaDB 中的文档向量。

职责:
    - 创建/打开 ChromaDB 持久化集合
    - 存储（文本块 + 向量 + 元数据）三元组
    - 语义相似度搜索
    - 集合管理（清空、统计）
"""

import uuid
from typing import Optional
import chromadb
from chromadb.api.client import Client
from chromadb.config import Settings

import config


# ChromaDB 客户端（全局单例）
_client: Optional[Client] = None


def _get_client() -> Client:
    """获取或创建 ChromaDB 持久化客户端。"""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection(name: str | None = None) -> chromadb.Collection:
    """
    获取或创建 ChromaDB 集合。

    集合不存在时自动创建；存在时直接获取（保留已有数据）。

    Args:
        name: 集合名称（默认使用 config 中的配置）

    Returns:
        ChromaDB Collection 对象
    """
    if name is None:
        name = config.COLLECTION_NAME

    client = _get_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},  # 余弦相似度，更适合语义搜索
    )


def add_documents(
    collection: chromadb.Collection,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> int:
    """
    将文本块及其向量存入 ChromaDB。

    Args:
        collection: ChromaDB 集合对象
        chunks: 文本块列表，每块含 "text" 和 "metadata" 字段
        embeddings: 对应的向量列表

    Returns:
        成功存储的文档数量
    """
    if not chunks or not embeddings:
        return 0

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"文本块数量 ({len(chunks)}) 与向量数量 ({len(embeddings)}) 不匹配！"
        )

    # 为每条记录生成唯一 ID
    ids = [str(uuid.uuid4()) for _ in range(len(chunks))]

    # 提取文本和元数据
    texts = [chunk["text"] for chunk in chunks]
    metadatas = [chunk.get("metadata", {}) for chunk in chunks]

    # 批量存入
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    return len(ids)


def search(
    collection: chromadb.Collection,
    query_embedding: list[float],
    top_k: int | None = None,
) -> list[dict]:
    """
    在集合中搜索与查询最相似的文本块。

    使用余弦相似度进行语义匹配。

    Args:
        collection: ChromaDB 集合对象
        query_embedding: 查询文本的向量表示
        top_k: 返回的最相关结果数量（默认使用 config 中的配置）

    Returns:
        搜索结果列表，每项包含:
        {
            "text": str,
            "score": float,     # 相似度分数（越接近1越相关）
            "metadata": dict,
        }
    """
    if top_k is None:
        top_k = config.TOP_K

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        raise RuntimeError(f"向量搜索失败: {e}")

    # 将 ChromaDB 的返回格式转换为友好格式
    search_results: list[dict] = []

    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            # ChromaDB 返回的是距离（越小越好），转换为相似度分数
            distance = results["distances"][0][i] if results["distances"] else 0
            # 余弦距离转相似度: similarity = 1 - distance/2
            # （ChromaDB 的余弦距离范围是 [0, 2]）
            similarity = 1.0 - (distance / 2.0)

            search_results.append({
                "text": results["documents"][0][i] if results["documents"] else "",
                "score": round(similarity, 4),
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
            })

    return search_results


def get_collection_stats(collection: chromadb.Collection) -> dict:
    """
    获取集合的统计信息。

    Args:
        collection: ChromaDB 集合对象

    Returns:
        包含 name 和 count 的字典
    """
    return {
        "name": collection.name,
        "count": collection.count(),
    }


def reset_collection(name: str | None = None) -> None:
    """
    清空并重建集合（删除所有已存储的文档）。

    Args:
        name: 集合名称（默认使用 config 中的配置）
    """
    if name is None:
        name = config.COLLECTION_NAME

    client = _get_client()

    try:
        client.delete_collection(name=name)
    except Exception:
        pass  # 集合不存在时忽略

    # 重新创建空集合
    client.get_or_create_collection(name=name)


if __name__ == "__main__":
    # 简单自测（不需要 API Key）
    print("--- ChromaDB 自测 ---")

    # 创建集合
    collection = get_collection("test_collection")
    print(f"集合名称: {collection.name}")
    print(f"文档数量: {collection.count()}")

    # 添加模拟数据（用随机向量代替真实 embedding）
    import random
    dummy_texts = [
        {"text": "人工智能是计算机科学的分支", "metadata": {"chunk_index": 0}},
        {"text": "深度学习使用多层神经网络", "metadata": {"chunk_index": 1}},
        {"text": "大语言模型基于Transformer架构", "metadata": {"chunk_index": 2}},
    ]
    # 生成随机 1536 维向量
    dummy_embeddings = [
        [random.random() for _ in range(1536)] for _ in range(3)
    ]

    add_documents(collection, dummy_texts, dummy_embeddings)
    print(f"添加后文档数量: {collection.count()}")

    # 搜索
    query_vec = [random.random() for _ in range(1536)]
    results = search(collection, query_vec, top_k=2)
    print(f"搜索结果数: {len(results)}")
    for r in results:
        print(f"  [{r['score']:.4f}] {r['text'][:50]}...")

    # 清空
    reset_collection("test_collection")
    # 重新获取集合引用（reset后旧引用失效）
    collection = get_collection("test_collection")
    print(f"清空后文档数量: {collection.count()}")
    print("[OK] ChromaDB 服务正常！")
