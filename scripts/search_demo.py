"""
search_demo.py
接收查询，做 query expansion，向量检索，打印 top_k 结果。
"""

import sys

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# ── 配置 ──
COLLECTION_NAME = "rag_demo"
STORAGE_PATH = "./data/qdrant_storage"
MODEL_NAME = "./models/embedding/Xorbits/bge-m3"
TOP_K = 3

# ── 同义词表 ──
SYNONYMS = {
    "西红柿": ["番茄"],
    "番茄": ["西红柿"],
    "土豆": ["马铃薯", "洋芋"],
    "马铃薯": ["土豆", "洋芋"],
}


def expand_query(query: str) -> str:
    """简单同义词扩展：在原查询后追加同义词。"""
    extras = []
    for word, syns in SYNONYMS.items():
        if word in query:
            extras.extend(syns)
    if extras:
        return query + " " + " ".join(extras)
    return query


def search(query: str, client: QdrantClient, model: SentenceTransformer):
    expanded = expand_query(query)
    print(f"原始查询: {query}")
    print(f"扩展查询: {expanded}")

    vector = model.encode([expanded], normalize_embeddings=True)[0].tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=TOP_K,
        with_payload=True,
    )

    print(f"\nTop {TOP_K} 结果:")
    print("-" * 60)
    for i, point in enumerate(results.points):
        payload = point.payload
        print(f"  [{i+1}] id={point.id}  score={point.score:.4f}")
        print(f"      text: {payload['text']}")
        print(f"      category: {payload['category']}")
        print()


def main():
    print(f"加载模型: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    client = QdrantClient(path=STORAGE_PATH)

    # 验收测试
    queries = [
        "西红柿有什么营养？",
        "西红柿可以怎么吃？",
        "黄瓜怎么吃？",
        "苹果有什么营养？",
    ]

    for q in queries:
        search(q, client, model)
        print("=" * 60)

    # 如果传了命令行参数，额外查
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        search(q, client, model)


if __name__ == "__main__":
    main()
