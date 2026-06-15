"""
app/database.py
SQLite 数据库初始化与操作。
"""

import sqlite3
import os
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sqlite", "rag.sqlite3")

SCHEMA = """
create table if not exists knowledge_bases (
  id text primary key,
  name text not null,
  description text,
  created_at text not null,
  updated_at text not null
);

create table if not exists documents (
  id text primary key,
  knowledge_base_id text not null,
  file_name text not null,
  file_type text not null,
  file_path text not null,
  status text not null,
  error_message text,
  chunk_count integer default 0,
  created_at text not null,
  updated_at text not null
);

create table if not exists chunks (
  id text primary key,
  knowledge_base_id text not null,
  document_id text not null,
  chunk_index integer not null,
  text text not null,
  title_path text,
  page_number integer,
  token_count integer,
  vector_id text not null,
  created_at text not null
);

create table if not exists indexes (
  id text primary key,
  knowledge_base_id text not null,
  document_id text not null,
  embedding_model text not null,
  index_version integer not null,
  status text not null,
  created_at text not null
);
"""


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.close()
    print(f"数据库已初始化: {DB_PATH}")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── knowledge_bases ──

def create_knowledge_base(kb_id: str, name: str, description: str = ""):
    conn = get_connection()
    ts = now_iso()
    conn.execute(
        "INSERT OR IGNORE INTO knowledge_bases (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (kb_id, name, description, ts, ts),
    )
    conn.commit()
    conn.close()


def list_knowledge_bases() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM knowledge_bases ORDER BY created_at").fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── documents ──

def create_document(doc_id: str, kb_id: str, file_name: str, file_type: str, file_path: str):
    conn = get_connection()
    ts = now_iso()
    conn.execute(
        "INSERT OR REPLACE INTO documents (id, knowledge_base_id, file_name, file_type, file_path, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'uploaded', ?, ?)",
        (doc_id, kb_id, file_name, file_type, file_path, ts, ts),
    )
    conn.commit()
    conn.close()


def update_document_status(doc_id: str, status: str, error_message: str = None, chunk_count: int = None):
    conn = get_connection()
    ts = now_iso()
    if chunk_count is not None:
        conn.execute(
            "UPDATE documents SET status=?, error_message=?, chunk_count=?, updated_at=? WHERE id=?",
            (status, error_message, chunk_count, ts, doc_id),
        )
    else:
        conn.execute(
            "UPDATE documents SET status=?, error_message=?, updated_at=? WHERE id=?",
            (status, error_message, ts, doc_id),
        )
    conn.commit()
    conn.close()


def list_documents(kb_id: str) -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM documents WHERE knowledge_base_id=? ORDER BY created_at", (kb_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── chunks ──

def insert_chunk(chunk_id: str, kb_id: str, doc_id: str, chunk_index: int,
                 text: str, vector_id: str, title_path: str = None,
                 page_number: int = None, token_count: int = None):
    conn = get_connection()
    ts = now_iso()
    conn.execute(
        "INSERT INTO chunks (id, knowledge_base_id, document_id, chunk_index, text, title_path, page_number, token_count, vector_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (chunk_id, kb_id, doc_id, chunk_index, text, title_path, page_number, token_count, vector_id, ts),
    )
    conn.commit()
    conn.close()


def delete_chunks_by_document(doc_id: str):
    conn = get_connection()
    conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
    conn.commit()
    conn.close()


def get_chunks_by_document(doc_id: str) -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM chunks WHERE document_id=? ORDER BY chunk_index", (doc_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ── indexes ──

def create_index_record(idx_id: str, kb_id: str, doc_id: str, embedding_model: str, index_version: int, status: str = "active"):
    conn = get_connection()
    ts = now_iso()
    conn.execute(
        "INSERT OR REPLACE INTO indexes (id, knowledge_base_id, document_id, embedding_model, index_version, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (idx_id, kb_id, doc_id, embedding_model, index_version, status, ts),
    )
    conn.commit()
    conn.close()
