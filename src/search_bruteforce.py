import json
import numpy as np
from sentence_transformers import SentenceTransformer
from config import CHUNK_JSONL_PATH, EMBEDDING_NPY_PATH, MODEL_NAME, TOP_K


def load_chunks(jsonl_path: str = CHUNK_JSONL_PATH):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


chunks = load_chunks()
embeddings = np.load(EMBEDDING_NPY_PATH)
model = SentenceTransformer(MODEL_NAME)


def search_bruteforce(query: str, top_k: int = TOP_K):
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = np.dot(embeddings, query_vec)

    top_idx = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_idx:
        item = chunks[idx]
        results.append({
            "score": float(scores[idx]),
            "id": int(item["id"]),
            "page": int(item["page"]),
            "text": item["text"]
        })

    return results


if __name__ == "__main__":
    q = "Why do we need database?"
    results = search_bruteforce(q)

    print(f"Query: {q}\n")
    for i, item in enumerate(results, start=1):
        print(f"Top {i} | score={item['score']:.4f} | page={item['page']}")
        print(item["text"])
        print("-" * 80)