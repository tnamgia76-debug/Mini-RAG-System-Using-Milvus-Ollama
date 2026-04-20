import json
import numpy as np
from sentence_transformers import SentenceTransformer
from config import CHUNK_JSONL_PATH, EMBEDDING_NPY_PATH, MODEL_NAME

def load_chunks(jsonl_path: str = CHUNK_JSONL_PATH):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def create_embeddings():
    chunks = load_chunks()
    texts = [item["text"] for item in chunks]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    np.save(EMBEDDING_NPY_PATH, embeddings)
    print("Da luu embeddings.")
    print("Shape:", embeddings.shape)

if __name__ == "__main__":
    create_embeddings()