"""
scripts/search_kb.py
按知识库过滤检索：query expansion + 向量检索 + 打印结果。
"""

import os
import sys
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.embedding import get_model, encode, COLLECTION_NAME

STORAGE_PATH = "./data/qdrant_storage"
SYNONYMS_PATH = "./data/synonyms.json"
TOP_K = 5


def load_synonyms() -> dict[str, list[str]]:
    if os.path.exists(SYNONYMS_PATH):
        with open(SYNONYMS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def expand_query(query: str, synonyms: dict[str, list[str]]) -> str:
    extras = []
    for word, syns in synonyms.items():
        if word in query:
            extras.extend(syns)
    if extras:
        return query + " " + " ".join(extras)
    return query


def search(query: str, kb_id: str = None):
    synonyms = load_synonyms()
    expanded = expand_query(query, synonyms)

    print(f"原始查询: {query}")
    print(f"扩展查询: {expanded}")
    if kb_id:
        print(f"知识库过滤: {kb_id}")

    vector = encode([expanded])[0]

    client = QdrantClient(path=STORAGE_PATH)

    query_filter = None
    if kb_id:
        query_filter = Filter(
            must=[FieldCondition(key="knowledge_base_id", match=MatchValue(value=kb_id))]
        )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        query_filter=query_filter,
        limit=TOP_K,
        with_payload=True,
    )

    print(f"\nTop {TOP_K} 结果:")
    print("-" * 60)
    for i, point in enumerate(results.points):
        p = point.payload
        print(f"  [{i+1}] score={point.score:.4f}")
        print(f"      chunk_id: {p['chunk_id']}")
        print(f"      doc_id: {p['document_id']}")
        print(f"      kb_id: {p['knowledge_base_id']}")
        print(f"      title_path: {p.get('title_path', '')}")
        print(f"      text: {p['text']}")
        print()

    return results


def main():
    # 验收测试
    tests = [
        ("西红柿有什么营养？", "kb_food"),
        ("西红柿可以怎么吃？", "kb_food"),
        ("黄瓜怎么吃？", "kb_food"),
        ("苹果有什么营养？", "kb_food"),
    ]

    for query, kb_id in tests:
        search(query, kb_id)
        print("=" * 60)

    # 不带知识库过滤的全局搜索
    print("\n--- 全局搜索（无知识库过滤）---")
    search("番茄红素来自什么食物？")
    print("=" * 60)

    # 命令行参数
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        kb = sys.argv[2] if len(sys.argv) > 2 else None
        search(q, kb)


if __name__ == "__main__":
    main()
