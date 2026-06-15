"""
app/server.py
FastAPI 服务：检索 API + 文档管理 API。
启动: uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import uuid

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from app.database import (
    init_db, create_knowledge_base, list_knowledge_bases,
    list_documents, get_chunks_by_document, get_connection,
    update_document_status,
)
from app.search import search as do_search
from app.embedding import COLLECTION_NAME
from app.qdrant import get_client

# ── 初始化 ──

app = FastAPI(title="RAG Local API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup():
    init_db()


# ── Request / Response Models ──

class SearchRequest(BaseModel):
    knowledge_base_id: str
    query: str
    top_k: int = 10
    use_query_expansion: bool = True
    use_reranker: bool = False

class CreateKBRequest(BaseModel):
    id: str
    name: str
    description: str = ""


# ── Health ──

@app.get("/api/v1/health")
def health():
    return {"status": "ok"}


# ── Knowledge Bases ──

@app.get("/api/v1/knowledge-bases")
def api_list_kbs():
    return {"items": list_knowledge_bases()}

@app.post("/api/v1/knowledge-bases")
def api_create_kb(req: CreateKBRequest):
    create_knowledge_base(req.id, req.name, req.description)
    return {"id": req.id, "name": req.name}


# ── Documents ──

@app.get("/api/v1/knowledge-bases/{kb_id}/documents")
def api_list_docs(kb_id: str):
    return {"items": list_documents(kb_id)}

@app.post("/api/v1/knowledge-bases/{kb_id}/documents")
async def api_upload_document(
    kb_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """上传文档并后台处理索引。"""
    from app.parser import parse_file
    from app.chunker import chunk_paragraphs
    from app.embedding import get_model, encode
    from app.database import (
        create_document, insert_chunk, delete_chunks_by_document,
        create_index_record,
    )
    from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
    import shutil

    file_name = file.filename
    file_type = os.path.splitext(file_name)[1].lstrip(".")
    doc_id = f"doc_{uuid.uuid4().hex[:12]}"

    # 保存文件
    dest_dir = f"./data/files/{kb_id}/{doc_id}"
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"original.{file_type}")
    with open(dest_path, "wb") as f:
        content = await file.read()
        f.write(content)

    create_document(doc_id, kb_id, file_name, file_type, dest_path)

    # 后台处理
    def process():
        try:
            update_document_status(doc_id, "parsing")
            paragraphs = parse_file(dest_path)

            update_document_status(doc_id, "chunking")
            chunks = chunk_paragraphs(paragraphs)

            if not chunks:
                update_document_status(doc_id, "failed", error_message="切分结果为空")
                return

            update_document_status(doc_id, "embedding")

            model = get_model()
            dim = model.get_embedding_dimension()
            client = get_client()

            if not client.collection_exists(COLLECTION_NAME):
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )

            delete_chunks_by_document(doc_id)
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
                ),
            )

            texts = [c["text"] for c in chunks]
            vectors = encode(texts)

            points = []
            for chunk, vec in zip(chunks, vectors):
                chunk_id = f"chk_{doc_id}_{chunk['chunk_index']:04d}"
                insert_chunk(
                    chunk_id=chunk_id, kb_id=kb_id, doc_id=doc_id,
                    chunk_index=chunk["chunk_index"], text=chunk["text"],
                    vector_id=chunk_id, title_path=chunk.get("title_path"),
                    page_number=chunk.get("page_number"),
                    token_count=chunk.get("token_count"),
                )
                points.append(PointStruct(
                    id=str(uuid.uuid4()), vector=vec,
                    payload={
                        "chunk_id": chunk_id, "knowledge_base_id": kb_id,
                        "document_id": doc_id, "file_name": file_name,
                        "file_type": file_type, "page_number": chunk.get("page_number"),
                        "title_path": chunk.get("title_path"), "text": chunk["text"],
                        "embedding_model": "BAAI/bge-m3", "index_version": 1,
                    },
                ))

            if points:
                client.upsert(collection_name=COLLECTION_NAME, points=points)

            update_document_status(doc_id, "indexed", chunk_count=len(chunks))
            create_index_record(
                idx_id=f"idx_{doc_id}_v1", kb_id=kb_id, doc_id=doc_id,
                embedding_model="BAAI/bge-m3", index_version=1,
            )

        except Exception as e:
            update_document_status(doc_id, "failed", error_message=str(e))

    background_tasks.add_task(process)

    return {"document_id": doc_id, "status": "uploaded", "file_name": file_name}


@app.get("/api/v1/documents/{doc_id}")
def api_get_document(doc_id: str):
    conn = get_connection()
    row = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "文档不存在")
    doc = dict(row)
    doc["chunks"] = get_chunks_by_document(doc_id)
    return doc

@app.delete("/api/v1/documents/{doc_id}")
def api_delete_document(doc_id: str):
    """删除文档：SQLite + Qdrant + 文件。"""
    import shutil
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from app.database import delete_chunks_by_document

    # Qdrant
    client = get_client()
    try:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
            ),
        )
    except Exception:
        pass

    # SQLite
    delete_chunks_by_document(doc_id)
    conn = get_connection()
    conn.execute("DELETE FROM indexes WHERE document_id=?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()

    # 文件
    for root, dirs, files in os.walk("./data/files"):
        for d in dirs:
            if d == doc_id:
                shutil.rmtree(os.path.join(root, d))

    return {"status": "deleted", "document_id": doc_id}


@app.post("/api/v1/documents/{doc_id}/reindex")
def api_reindex_document(doc_id: str, background_tasks: BackgroundTasks):
    """重新索引文档。"""
    conn = get_connection()
    row = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "文档不存在")

    doc = dict(row)
    file_path = doc["file_path"]
    kb_id = doc["knowledge_base_id"]

    # 复用 index_file 逻辑
    def process():
        from app.parser import parse_file
        from app.chunker import chunk_paragraphs
        from app.embedding import get_model, encode
        from app.database import (
            create_document, insert_chunk, delete_chunks_by_document,
            create_index_record,
        )
        from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

        try:
            update_document_status(doc_id, "parsing")
            paragraphs = parse_file(file_path)

            update_document_status(doc_id, "chunking")
            chunks = chunk_paragraphs(paragraphs)

            if not chunks:
                update_document_status(doc_id, "failed", error_message="切分结果为空")
                return

            update_document_status(doc_id, "embedding")

            model = get_model()
            dim = model.get_embedding_dimension()
            client = get_client()

            if not client.collection_exists(COLLECTION_NAME):
                client.create_collection(
                    collection_name=COLLECTION_NAME,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )

            delete_chunks_by_document(doc_id)
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))]
                ),
            )

            texts = [c["text"] for c in chunks]
            vectors = encode(texts)

            points = []
            for chunk, vec in zip(chunks, vectors):
                chunk_id = f"chk_{doc_id}_{chunk['chunk_index']:04d}"
                insert_chunk(
                    chunk_id=chunk_id, kb_id=kb_id, doc_id=doc_id,
                    chunk_index=chunk["chunk_index"], text=chunk["text"],
                    vector_id=chunk_id, title_path=chunk.get("title_path"),
                    page_number=chunk.get("page_number"),
                    token_count=chunk.get("token_count"),
                )
                points.append(PointStruct(
                    id=str(uuid.uuid4()), vector=vec,
                    payload={
                        "chunk_id": chunk_id, "knowledge_base_id": kb_id,
                        "document_id": doc_id, "file_name": doc["file_name"],
                        "file_type": doc["file_type"], "page_number": chunk.get("page_number"),
                        "title_path": chunk.get("title_path"), "text": chunk["text"],
                        "embedding_model": "BAAI/bge-m3", "index_version": 1,
                    },
                ))

            if points:
                client.upsert(collection_name=COLLECTION_NAME, points=points)

            update_document_status(doc_id, "indexed", chunk_count=len(chunks))
            create_index_record(
                idx_id=f"idx_{doc_id}_v2", kb_id=kb_id, doc_id=doc_id,
                embedding_model="BAAI/bge-m3", index_version=2,
            )

        except Exception as e:
            update_document_status(doc_id, "failed", error_message=str(e))

    background_tasks.add_task(process)
    return {"document_id": doc_id, "status": "reindexing"}


# ── Search ──

@app.post("/api/v1/search")
def api_search(req: SearchRequest):
    result = do_search(
        query=req.query,
        knowledge_base_id=req.knowledge_base_id,
        top_k=req.top_k,
        use_query_expansion=req.use_query_expansion,
    )
    return result
