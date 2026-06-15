"""
app/embedding.py
Embedding 模型加载与向量生成。
"""

from sentence_transformers import SentenceTransformer

MODEL_PATH = "./models/embedding/Xorbits/bge-m3"
COLLECTION_NAME = "rag_chunks"

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"加载 embedding 模型: {MODEL_PATH} ...")
        _model = SentenceTransformer(MODEL_PATH)
        print(f"模型加载完成, 维度: {_model.get_embedding_dimension()}")
    return _model


def encode(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True)
    return vectors.tolist()
