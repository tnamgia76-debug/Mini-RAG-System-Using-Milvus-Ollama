import json
import re
import pandas as pd
from load_pdf import load_pdf_pages
from config import CHUNK_JSONL_PATH, CHUNK_SIZE

def normalize_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def split_into_sentences(text: str):
    text = normalize_text(text)
    # tách câu đơn giản theo . ! ?
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def build_sentence_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap_sentences: int = 2):
    sentences = split_into_sentences(text)
    chunks = []

    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)

        if current_len + sent_len + 1 <= chunk_size:
            current_chunk.append(sent)
            current_len += sent_len + 1
        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            # overlap bằng vài câu cuối
            overlap = current_chunk[-overlap_sentences:] if len(current_chunk) >= overlap_sentences else current_chunk[:]
            current_chunk = overlap + [sent]
            current_len = sum(len(x) + 1 for x in current_chunk)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def build_chunks():
    pages = load_pdf_pages()
    rows = []
    chunk_id = 0

    for item in pages:
        page_num = item["page"]
        page_text = item["text"]
        page_chunks = build_sentence_chunks(page_text, chunk_size=800, overlap_sentences=2)

        for ch in page_chunks:
            rows.append({
                "id": chunk_id,
                "page": page_num,
                "text": ch
            })
            chunk_id += 1

    with open(CHUNK_JSONL_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = build_chunks()
    print(df.head())
    print(f"Tong so chunks: {len(df)}")