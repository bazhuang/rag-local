"""
index_demo.py
加载 bge-m3 embedding 模型，创建 Qdrant collection，写入测试数据。
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

# ── 配置 ──
COLLECTION_NAME = "rag_demo"
STORAGE_PATH = "./data/qdrant_storage"
MODEL_NAME = "./models/embedding/Xorbits/bge-m3"

# ── 测试数据 ──
documents = [
    {
        "id": "tomato_001",
        "text": "番茄是一种常见蔬果，含有番茄红素、维生素 C 和膳食纤维。",
        "category": "tomato",
    },
    {
        "id": "tomato_002",
        "text": "番茄可以用于制作沙拉、汤、炒菜和番茄酱。",
        "category": "tomato",
    },
    {
        "id": "cucumber_001",
        "text": "黄瓜富含水分，常用于凉拌菜，也可以作为低热量食材。",
        "category": "cucumber",
    },
    {
        "id": "apple_001",
        "text": "苹果含有果胶和多种维生素，是常见水果。",
        "category": "apple",
    },
]


def main():
    # 1. 加载模型
    print(f"加载模型: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_sentence_embedding_dimension()
    print(f"向量维度: {dim}")

    # 2. 连接 Qdrant Local Mode
    client = QdrantClient(path=STORAGE_PATH)

    # 3. 创建 collection（如已存在则重建）
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        print(f"已删除旧 collection: {COLLECTION_NAME}")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(f"已创建 collection: {COLLECTION_NAME}")

    # 4. 生成 embedding 并写入
    texts = [doc["text"] for doc in documents]
    vectors = model.encode(texts, normalize_embeddings=True)

    points = []
    for i, (doc, vec) in enumerate(zip(documents, vectors), start=1):
        points.append(
            PointStruct(
                id=i,
                vector=vec.tolist(),
                payload={
                    "document_id": doc["id"],
                    "knowledge_base_id": "demo_food",
                    "text": doc["text"],
                    "category": doc["category"],
                },
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"已写入 {len(points)} 条数据")

    # 5. 确认
    info = client.get_collection(COLLECTION_NAME)
    print(f"Collection 状态: points_count={info.points_count}")


if __name__ == "__main__":
    main()
