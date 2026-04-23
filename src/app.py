import json
import pandas as pd
import streamlit as st

from load_pdf import load_pdf_pages
from search_milvus import setup_collection, search_milvus, get_collection_info
from rag_answer import generate_answer
from config import CHUNK_JSONL_PATH, CHUNK_SIZE, CHUNK_OVERLAP, MODEL_NAME, OLLAMA_MODEL

st.set_page_config(page_title="Milvus RAG Demo", layout="wide")

st.title("Milvus RAG Demo")
st.caption("Milvus as the retrieval layer, Ollama as the generation layer")


def load_chunks(jsonl_path=CHUNK_JSONL_PATH):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


@st.cache_data
def get_pages_cached():
    return load_pdf_pages()


@st.cache_data
def get_chunks_cached():
    return load_chunks()


# Khởi tạo Milvus một lần
if "milvus_ready" not in st.session_state:
    try:
        setup_collection()
        st.session_state["milvus_ready"] = True
        st.session_state["milvus_error"] = ""
    except Exception as e:
        st.session_state["milvus_ready"] = False
        st.session_state["milvus_error"] = str(e)

pages = get_pages_cached()
chunks = get_chunks_cached()
total_pages = len(pages)

tab1, tab2 = st.tabs(["Ask", "How it works"])


# ============================================================
# TAB 1: ASK
# ============================================================
with tab1:
    st.header("Ask the document")

    query = st.text_input(
        "Enter your question",
        value="Why do we need database?"
    )

    c1, c2 = st.columns(2)
    page_from = c1.number_input("Page from", min_value=1, value=1, step=1)
    page_to = c2.number_input("Page to", min_value=1, value=total_pages, step=1)

    ask_clicked = st.button("Ask")

    if ask_clicked:
        if not st.session_state["milvus_ready"]:
            st.error(f"Milvus not ready: {st.session_state.get('milvus_error', '')}")
            st.stop()

        with st.spinner("Retrieving relevant chunks from Milvus..."):
            retrieved = search_milvus(
                query,
                top_k=3,
                page_from=page_from,
                page_to=page_to
            )

        with st.spinner("Generating final answer with Ollama..."):
            rag_output = generate_answer(query, retrieved)

        st.subheader("Answer")
        st.success(rag_output["answer"])

        st.subheader("References")
        ref_rows = []
        for i, item in enumerate(retrieved, start=1):
            preview = item["text"][:220].strip()
            if len(item["text"]) > 220:
                preview += "..."
            ref_rows.append({
                "Source": f"Top {i}",
                "Page": item["page"],
                "Preview": preview
            })

        if ref_rows:
            st.dataframe(pd.DataFrame(ref_rows), use_container_width=True)
        else:
            st.warning("No references found.")

        with st.expander("View retrieved chunks"):
            for i, item in enumerate(retrieved, start=1):
                st.markdown(f"### Top {i}")
                st.write(f"**Page:** {item['page']}")
                st.write(item["text"])
                st.caption(f"Score: {item['score']:.4f}")

        with st.expander("View context passed to the LLM"):
            st.write(rag_output["context"])

        if "error" in rag_output:
            st.warning(f"Ollama error: {rag_output['error']}")


# ============================================================
# TAB 2: HOW IT WORKS
# ============================================================
with tab2:
    st.header("How it works")

    st.markdown("## Simple RAG pipeline")

    st.markdown(
        """
### 1. Load document
The system reads a PDF document and extracts text.

### 2. Chunking
The long document is split into smaller chunks so that retrieval becomes more precise.

### 3. Embedding
Each chunk is converted into a semantic vector using an embedding model.

### 4. Store in Milvus
These vectors are stored in Milvus together with metadata such as page number and source text.

### 5. Query embedding
When the user asks a question, the query is also converted into a vector.

### 6. Retrieval
Milvus finds the top-k most relevant chunks based on vector similarity.

### 7. Generation
The retrieved chunks are sent to Ollama, which generates a more natural final answer.
        """
    )

    st.markdown("---")

    st.subheader("Why Milvus matters in this pipeline")
    st.markdown(
        """
- Milvus stores document embeddings as a **vector database**
- It supports **semantic retrieval**
- It keeps **metadata** such as page number and source text
- It acts as the **retrieval layer** in the RAG pipeline
        """
    )

    st.markdown("---")

    st.subheader("Quick project snapshot")
    c1, c2 = st.columns(2)
    c1.metric("Pages extracted", len(pages))
    c1.metric("Chunks created", len(chunks))
    c2.metric("Chunk size", CHUNK_SIZE)
    c2.metric("Chunk overlap", CHUNK_OVERLAP)

    st.markdown("---")

    st.subheader("Models used")
    st.write(f"**Embedding model:** {MODEL_NAME}")
    st.write(f"**LLM model (Ollama):** {OLLAMA_MODEL}")

    st.markdown("---")

    st.subheader("Milvus collection overview")
    try:
        info = get_collection_info()

        st.write(f"**Collection name:** {info['collection_name']}")
        st.write(f"**Records in Milvus:** {info['num_records']}")
        st.write(f"**Vector dimension:** {info['vector_dim']}")

        with st.expander("Collection / Schema details"):
            st.dataframe(pd.DataFrame(info["fields"]), use_container_width=True)

        with st.expander("Index details"):
            st.dataframe(pd.DataFrame([info["index"]]), use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load Milvus collection info: {e}")

    st.markdown("---")

    st.info(
        "In this demo, Milvus is responsible for retrieval, while Ollama is responsible for answer generation."
    )