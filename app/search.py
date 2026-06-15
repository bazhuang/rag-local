"""
app/search.py
检索逻辑封装：query expansion + 向量检索。
"""

from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.qdrant import get_client
from app.embedding import encode, COLLECTION_NAME
from app.keywords import load_synonyms


# def expand_query(query: str, synonyms: dict[str, list[str]] = None) -> str:
#     if synonyms is None:
#         synonyms = load_synonyms()
#     extras = []
#     for word, syns in synonyms.items():
#         if word in query:
#             extras.extend(syns[:3])  # 最多追加3个同义词
#     if extras:
#         return query + " " + " ".join(extras)
#     return query


def search(
    query: str,
    knowledge_base_id: str,
    top_k: int = 10,
    use_query_expansion: bool = True,
) -> dict:
    """检索并返回结构化结果。"""
    synonyms = load_synonyms()
    expanded = query ##expand_query(query, synonyms) if use_query_expansion else query

    vector = encode([expanded])[0]

    client = get_client()

    query_filter = Filter(
        must=[FieldCondition(key="knowledge_base_id", match=MatchValue(value=knowledge_base_id))]
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    items = []
    for point in results.points:
        p = point.payload
        items.append({
            "chunk_id": p.get("chunk_id"),
            "document_id": p.get("document_id"),
            "score": round(point.score, 4),
            "text": p.get("text"),
            "source": {
                "file_name": p.get("file_name"),
                "file_type": p.get("file_type"),
                "page_number": p.get("page_number"),
                "title_path": p.get("title_path"),
            },
        })

    return {
        "query": query,
        "expanded_query": expanded if use_query_expansion else None,
        "results": items,
    }
