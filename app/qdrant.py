"""
app/qdrant.py
Qdrant 本地客户端单例。

全应用共享同一个客户端实例。原因：Qdrant 本地模式（path 模式）会对存储目录
加排他锁，若每次检索/索引都新建 QdrantClient，并发请求时会因抢锁抛出
AlreadyLocked（例如两个检索请求并发，或检索与后台索引并发）。
"""

from qdrant_client import QdrantClient

STORAGE_PATH = "./data/qdrant_storage"

_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path=STORAGE_PATH)
    return _client
