import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from config import CHUNK_JSONL_PATH, MODEL_NAME

def load_chunks(jsonl_path=CHUNK_JSONL_PATH):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

chunks = load_chunks()
model = SentenceTransformer(MODEL_NAME)

def get_neighbor_chunks(center_ids, window=1):
    chunk_map = {item["id"]: item for item in chunks}
    selected = {}

    for cid in center_ids:
        for nid in range(cid - window, cid + window + 1):
            if nid in chunk_map:
                selected[nid] = chunk_map[nid]

    return [selected[k] for k in sorted(selected.keys())]

def merge_chunks(chunk_list):
    if not chunk_list:
        return ""

    texts = []
    for item in chunk_list:
        text = " ".join(str(item["text"]).split())
        texts.append(text)

    merged = " ".join(texts)
    merged = re.sub(r"\s+", " ", merged).strip()
    return merged

def split_sentences(text):
    sents = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sents if s.strip()]

def extractive_answer(query, context, max_sentences=4):
    sentences = split_sentences(context)
    if not sentences:
        return context[:500]

    sent_vecs = model.encode(sentences, normalize_embeddings=True)
    query_vec = model.encode([query], normalize_embeddings=True)[0]

    scores = np.dot(sent_vecs, query_vec)
    top_idx = np.argsort(scores)[::-1][:max_sentences]
    top_idx = sorted(top_idx)

    answer = " ".join(sentences[i] for i in top_idx)
    return answer.strip()