import requests
from config import OLLAMA_URL, OLLAMA_MODEL

def build_context(retrieved_chunks):
    parts = []
    for i, item in enumerate(retrieved_chunks, start=1):
        parts.append(f"[Source {i} | Page {item['page']}]\n{item['text']}")
    return "\n\n".join(parts)

def generate_answer(query, retrieved_chunks):
    context = build_context(retrieved_chunks)

    if not retrieved_chunks:
        return {
            "answer": "I could not find relevant information in the document.",
            "context": ""
        }

    prompt = f"""
You are a helpful assistant answering questions based ONLY on the provided context.

Question:
{query}

Context:
{context}

Instructions:
- Answer clearly and naturally.
- Use only the context above.
- If the context is not enough, say the answer is incomplete.
- Do not invent facts.
- Keep the answer concise but useful.
"""

    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        resp.raise_for_status()
        data = resp.json()

        return {
            "answer": data.get("response", "").strip(),
            "context": context
        }

    except Exception as e:
        fallback = retrieved_chunks[0]["text"]
        return {
            "answer": f"(Ollama fallback) {fallback}",
            "context": context,
            "error": str(e)
        }