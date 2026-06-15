"""
scripts/delete_document.py
删除文档：清除 SQLite chunks + Qdrant 向量 + documents 记录。
用法: python scripts/delete_document.py <doc_id>
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.database import (
    init_db, get_connection, delete_chunks_by_document,
    get_chunks_by_document, list_documents,
)
from app.embedding import COLLECTION_NAME

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

STORAGE_PATH = "./data/qdrant_storage"


def delete_document(doc_id: str):
    client = QdrantClient(path=STORAGE_PATH)

    # 查看现有 chunks
    chunks = get_chunks_by_document(doc_id)
    print(f"文档 {doc_id} 现有 {len(chunks)} chunks")

    # 删除 Qdrant 向量
    try:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
            ),
        )
        print("Qdrant 向量已删除")
    except Exception as e:
        print(f"Qdrant 删除警告: {e}")

    # 删除 SQLite chunks
    delete_chunks_by_document(doc_id)
    print("SQLite chunks 已删除")

    # 删除 documents 记录
    conn = get_connection()
    conn.execute("DELETE FROM indexes WHERE document_id=?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()
    print("documents 和 indexes 记录已删除")

    # 删除原始文件目录
    for root, dirs, files in os.walk(f"./data/files"):
        for d in dirs:
            if d == doc_id:
                import shutil
                path = os.path.join(root, d)
                shutil.rmtree(path)
                print(f"文件目录已删除: {path}")

    print(f"文档 {doc_id} 已完全删除")


def main():
    init_db()

    if len(sys.argv) < 2:
        print("用法: python scripts/delete_document.py <doc_id>")
        print("\n现有文档:")
        docs = list_documents.__wrapped__ if hasattr(list_documents, '__wrapped__') else None
        # 简单列出所有文档
        conn = get_connection()
        rows = conn.execute("SELECT id, knowledge_base_id, file_name, status FROM documents").fetchall()
        conn.close()
        for r in rows:
            print(f"  {r[0]} | kb={r[1]} | {r[2]} | {r[3]}")
        sys.exit(1)

    doc_id = sys.argv[1]
    delete_document(doc_id)


if __name__ == "__main__":
    main()
