from qdrant_client import QdrantClient

client = QdrantClient(path="./data/qdrant_storage")
collections = client.get_collections()
print(collections)
