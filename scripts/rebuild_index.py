"""
scripts/rebuild_index.py
一键重建向量索引：从 SQLite 现有 chunks 重新生成 embedding 并覆盖写入 Qdrant。

用途：清理历史 payload（如已废弃的 keywords 字段）或刷新向量。
特点：不需要原始文件，直接用 chunks 表里的 text；chunk 划分保持不变。
"""

import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue,
)

from app.database import list_knowledge_bases, list_documents, get_chunks_by_document
from app.embedding import get_model, encode, COLLECTION_NAME

STORAGE_PATH = "./data/qdrant_storage"


def rebuild() -> None:
    model = get_model()
    dim = model.get_embedding_dimension()
    client = QdrantClient(path=STORAGE_PATH)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"已创建 collection: {COLLECTION_NAME}, dim={dim}")

    total = 0
    for kb in list_knowledge_bases():
        kb_id = kb["id"]
        for doc in list_documents(kb_id):
            doc_id = doc["id"]
            chunks = get_chunks_by_document(doc_id)
            if not chunks:
                print(f"  跳过 {doc_id}: 无 chunks")
                continue

            # 1. 删除该文档在 Qdrant 中的旧 points（含历史 keywords payload）
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
                ),
            )

            # 2. 用现有 text 重新生成 embedding
            texts = [c["text"] for c in chunks]
            vectors = encode(texts)

            # 3. 写入新 payload（无 keywords 字段）
            points = []
            for c, vec in zip(chunks, vectors):
                points.append(PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "chunk_id": c["id"],
                        "knowledge_base_id": kb_id,
                        "document_id": doc_id,
                        "file_name": doc["file_name"],
                        "file_type": doc["file_type"],
                        "page_number": c.get("page_number"),
                        "title_path": c.get("title_path"),
                        "text": c["text"],
                        "embedding_model": "BAAI/bge-m3",
                        "index_version": 1,
                    },
                ))
            client.upsert(collection_name=COLLECTION_NAME, points=points)

            total += len(chunks)
            print(f"  重建 {doc_id} ({doc['file_name']}): {len(chunks)} chunks")

    print(f"\n完成，共重建 {total} chunks")


if __name__ == "__main__":
    rebuild()
