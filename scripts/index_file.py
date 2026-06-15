"""
scripts/index_file.py
从文件到知识库的完整入库流程。
用法: python scripts/index_file.py <file_path> <kb_id> [doc_id]
"""

import os
import sys
import shutil
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.database import (
    init_db, create_knowledge_base, create_document,
    update_document_status, insert_chunk, delete_chunks_by_document,
    create_index_record, list_knowledge_bases,
)
from app.parser import parse_file
from app.chunker import chunk_paragraphs
from app.embedding import get_model, encode, COLLECTION_NAME

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

STORAGE_PATH = "./data/qdrant_storage"


def get_qdrant() -> QdrantClient:
    return QdrantClient(path=STORAGE_PATH)


def ensure_collection(client: QdrantClient):
    model = get_model()
    dim = model.get_embedding_dimension()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"已创建 collection: {COLLECTION_NAME}, dim={dim}")


def index_file(file_path: str, kb_id: str, doc_id: str = None):
    """
    完整入库流程：
    文件 -> 解析 -> 清洗 -> 切分 -> 关键词增强 -> embedding -> Qdrant + SQLite
    """
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return

    file_name = os.path.basename(file_path)
    file_type = os.path.splitext(file_name)[1].lstrip(".")
    if doc_id is None:
        doc_id = f"doc_{uuid.uuid4().hex[:12]}"

    # 确保知识库存在
    kbs = list_knowledge_bases()
    if not any(kb["id"] == kb_id for kb in kbs):
        create_knowledge_base(kb_id, kb_id)

    # 保存原始文件
    dest_dir = f"./data/files/{kb_id}/{doc_id}"
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"original.{file_type}")
    shutil.copy2(file_path, dest_path)
    print(f"文件已保存: {dest_path}")

    # 更新文档状态: uploaded
    create_document(doc_id, kb_id, file_name, file_type, dest_path)

    try:
        # 解析
        update_document_status(doc_id, "parsing")
        print(f"解析文件: {file_name} ({file_type})")
        paragraphs = parse_file(dest_path)
        print(f"解析结果: {len(paragraphs)} 段落")

        # 切分
        update_document_status(doc_id, "chunking")
        chunks = chunk_paragraphs(paragraphs)
        print(f"切分结果: {len(chunks)} chunks")

        if not chunks:
            update_document_status(doc_id, "failed", error_message="切分结果为空")
            return

        # 生成 embedding
        update_document_status(doc_id, "embedding")
        client = get_qdrant()
        ensure_collection(client)

        # 清除旧数据（支持重建索引）
        delete_chunks_by_document(doc_id)
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
            ),
        )

        texts = [c["text"] for c in chunks]
        vectors = encode(texts)

        # 写入
        points = []
        for chunk, vec in zip(chunks, vectors):
            chunk_id = f"chk_{doc_id}_{chunk['chunk_index']:04d}"
            vector_id = chunk_id

            insert_chunk(
                chunk_id=chunk_id,
                kb_id=kb_id,
                doc_id=doc_id,
                chunk_index=chunk["chunk_index"],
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

        update_document_status(doc_id, "indexed", chunk_count=len(chunks))
        create_index_record(
            idx_id=f"idx_{doc_id}_v1",
            kb_id=kb_id,
            doc_id=doc_id,
            embedding_model="BAAI/bge-m3",
            index_version=1,
        )

        print(f"索引完成: doc_id={doc_id}, {len(chunks)} chunks")

    except Exception as e:
        update_document_status(doc_id, "failed", error_message=str(e))
        print(f"索引失败: {e}")
        raise


def main():
    init_db()

    if len(sys.argv) < 3:
        print("用法: python scripts/index_file.py <file_path> <kb_id> [doc_id]")
        print("示例: python scripts/index_file.py ./test.md kb_food")
        sys.exit(1)

    file_path = sys.argv[1]
    kb_id = sys.argv[2]
    doc_id = sys.argv[3] if len(sys.argv) > 3 else None

    index_file(file_path, kb_id, doc_id)


if __name__ == "__main__":
    main()
