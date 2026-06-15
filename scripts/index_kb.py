"""
scripts/index_kb.py
完整文档入库流程：创建知识库 -> 添加文档 -> 切分 -> embedding -> 写入 Qdrant + SQLite。
"""

import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

from app.database import (
    init_db, create_knowledge_base, create_document,
    update_document_status, insert_chunk, delete_chunks_by_document,
    create_index_record,
)
from app.embedding import get_model, encode, COLLECTION_NAME

STORAGE_PATH = "./data/qdrant_storage"


def get_qdrant() -> QdrantClient:
    return QdrantClient(path=STORAGE_PATH)


def ensure_collection(client: QdrantClient):
    """确保 rag_chunks collection 存在。"""
    model = get_model()
    dim = model.get_embedding_dimension()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"已创建 collection: {COLLECTION_NAME}, dim={dim}")


def index_document(kb_id: str, doc_id: str, file_name: str, file_type: str,
                   chunks: list[dict]):
    """
    将文档的 chunks 入库到 Qdrant 和 SQLite。
    chunks: [{"text": "...", "title_path": "...", "page_number": N}, ...]
    """
    client = get_qdrant()
    ensure_collection(client)

    # 记录到 documents 表
    file_path = f"data/files/{kb_id}/{doc_id}/original.{file_type}"
    create_document(doc_id, kb_id, file_name, file_type, file_path)

    # 更新状态
    update_document_status(doc_id, "embedding")

    # 先清除该文档的旧数据（支持重建索引）
    delete_chunks_by_document(doc_id)
    # 删除 Qdrant 中旧向量
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
        ),
    )

    # 生成 embedding
    texts = [c["text"] for c in chunks]
    vectors = encode(texts)

    # 写入
    points = []
    for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
        chunk_id = f"chk_{doc_id}_{i:04d}"
        vector_id = chunk_id

        insert_chunk(
            chunk_id=chunk_id,
            kb_id=kb_id,
            doc_id=doc_id,
            chunk_index=i,
            text=chunk["text"],
            vector_id=vector_id,
            title_path=chunk.get("title_path"),
            page_number=chunk.get("page_number"),
            token_count=chunk.get("token_count"),
        )

        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "chunk_id": chunk_id,
                    "knowledge_base_id": kb_id,
                    "document_id": doc_id,
                    "file_name": file_name,
                    "file_type": file_type,
                    "page_number": chunk.get("page_number"),
                    "title_path": chunk.get("title_path"),
                    "text": chunk["text"],
                    "embedding_model": "BAAI/bge-m3",
                    "index_version": 1,
                },
            )
        )

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    # 更新状态
    update_document_status(doc_id, "indexed", chunk_count=len(chunks))

    # 记录索引
    create_index_record(
        idx_id=f"idx_{doc_id}_v1",
        kb_id=kb_id,
        doc_id=doc_id,
        embedding_model="BAAI/bge-m3",
        index_version=1,
    )

    print(f"文档 {doc_id} 索引完成: {len(chunks)} chunks")


def main():
    # 初始化
    init_db()

    # 创建测试知识库
    create_knowledge_base("kb_food", "食物知识库", "番茄、黄瓜、苹果等食物知识")

    # 测试数据：模拟两个文档
    doc_tomato_chunks = [
        {"text": "番茄是一种常见蔬果，含有番茄红素、维生素 C 和膳食纤维。", "title_path": "番茄 > 营养"},
        {"text": "番茄可以用于制作沙拉、汤、炒菜和番茄酱。", "title_path": "番茄 > 用法"},
    ]
    doc_other_chunks = [
        {"text": "黄瓜富含水分，常用于凉拌菜，也可以作为低热量食材。", "title_path": "黄瓜 > 简介"},
        {"text": "苹果含有果胶和多种维生素，是常见水果。", "title_path": "苹果 > 简介"},
    ]

    index_document("kb_food", "doc_tomato_001", "tomato.md", "md", doc_tomato_chunks)
    index_document("kb_food", "doc_other_001", "other.md", "md", doc_other_chunks)

    # 验证
    client = get_qdrant()
    info = client.get_collection(COLLECTION_NAME)
    print(f"\nQdrant rag_chunks: points_count={info.points_count}")

    from app.database import list_knowledge_bases, list_documents, get_chunks_by_document
    print(f"知识库: {list_knowledge_bases()}")
    print(f"文档: {list_documents('kb_food')}")
    print(f"doc_tomato_001 chunks: {len(get_chunks_by_document('doc_tomato_001'))}")
    print(f"doc_other_001 chunks: {len(get_chunks_by_document('doc_other_001'))}")


if __name__ == "__main__":
    main()
