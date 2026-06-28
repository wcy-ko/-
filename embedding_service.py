"""
Embedding 服务 —— 将文本转换为向量表示。

使用 TF-IDF + 字符级 n-gram，对中文语义匹配效果良好。
纯本地计算，无需下载任何模型，毫秒级处理。
"""

import os
import pickle
import numpy as np

import config


_vectorizer = None
_VECTORIZER_PATH = os.path.join(config.CHROMA_PERSIST_DIR, "tfidf_vectorizer.pkl")


def _save_vectorizer():
    global _vectorizer
    if _vectorizer is not None:
        os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
        with open(_VECTORIZER_PATH, "wb") as f:
            pickle.dump(_vectorizer, f)


def _load_vectorizer():
    global _vectorizer
    if os.path.exists(_VECTORIZER_PATH):
        with open(_VECTORIZER_PATH, "rb") as f:
            _vectorizer = pickle.load(f)
        return True
    return False


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    将一批文本转换为向量（TF-IDF + 字符 n-gram）。
    零下载、毫秒级。

    Args:
        texts: 文本列表

    Returns:
        向量列表
    """
    global _vectorizer

    if not texts:
        return []

    from sklearn.feature_extraction.text import TfidfVectorizer

    _vectorizer = TfidfVectorizer(
        max_features=config.EMBEDDING_DIM,
        analyzer="char_wb",
        ngram_range=(1, 4),       # 1-4 字符 n-gram，提升中文匹配
        max_df=0.95,              # 忽略过于常见的词
        min_df=1,                 # 保留所有词
    )

    sparse = _vectorizer.fit_transform(texts)
    vectors = sparse.toarray().astype(np.float32)

    # L2 归一化（让余弦相似度更准确）
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors = vectors / norms

    _save_vectorizer()
    return [vec.tolist() for vec in vectors]


def embed_single(text: str) -> list[float]:
    """将单条文本转为向量。"""
    global _vectorizer

    if _vectorizer is None:
        _load_vectorizer()

    if _vectorizer is None:
        return embed_texts([text])[0]

    sparse = _vectorizer.transform([text])
    vec = sparse.toarray().astype(np.float32)[0]

    # L2 归一化
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm

    return vec.tolist()


if __name__ == "__main__":
    test_texts = [
        "人工智能是计算机科学的一个重要分支",
        "深度学习使用多层神经网络进行训练",
        "今天天气很好适合出去玩",
    ]
    embeddings = embed_texts(test_texts)
    v1, v2, v3 = [np.array(e) for e in embeddings]
    print(f"维度: {len(embeddings[0])}")
    print(f"AI vs AI:     {np.dot(v1, v2):.4f}")
    print(f"AI vs 天气:   {np.dot(v1, v3):.4f}")
    print("[OK] Embedding 就绪 (纯本地、零下载)")
