import streamlit as st
import pandas as pd
from search_bruteforce import search_bruteforce
from search_milvus import setup_collection, search_milvus, get_collection_info

st.set_page_config(page_title="Milvus Doc Assistant", layout="wide")

st.title("Milvus Documentation Search Assistant")
st.caption("So sánh Brute-force Search và Milvus (HNSW) Search")

if "milvus_ready" not in st.session_state:
    try:
        setup_collection()
        st.session_state["milvus_ready"] = True
        st.session_state["milvus_error"] = ""
    except Exception as e:
        st.session_state["milvus_ready"] = False
        st.session_state["milvus_error"] = str(e)

tab1, tab2 = st.tabs(["Search", "System Info"])

with tab1:
    mode = st.selectbox("Chọn chế độ tìm kiếm", ["Brute-force", "Milvus (HNSW)"])

    query = st.text_input(
        "Nhập câu hỏi",
        value="Why do we need database?"
    )

    page_from = None
    page_to = None

    if mode == "Milvus (HNSW)":
        col1, col2 = st.columns(2)
        page_from = col1.number_input("Page from", min_value=1, value=1, step=1)
        page_to = col2.number_input("Page to", min_value=1, value=100, step=1)

    if st.button("Search"):
        if mode == "Brute-force":
            results = search_bruteforce(query, top_k=3)
        else:
            if not st.session_state["milvus_ready"]:
                st.error(f"Milvus chưa sẵn sàng: {st.session_state.get('milvus_error', '')}")
                st.stop()
            results = search_milvus(query, top_k=3, page_from=page_from, page_to=page_to)

        for i, item in enumerate(results, start=1):
            st.markdown(f"### Top {i}")
            st.write(f"**Page:** {item['page']}")
            st.write(item["text"])
            st.caption(f"Score: {item['score']:.4f}")

with tab2:
    st.subheader("Milvus System Information")

    if not st.session_state["milvus_ready"]:
        st.error(f"Milvus chưa sẵn sàng: {st.session_state.get('milvus_error', '')}")
    else:
        info = get_collection_info()

        st.markdown("### Collection Overview")
        st.write(f"**Collection Name:** {info['collection_name']}")
        st.write(f"**Number of Records:** {info['num_records']}")
        st.write(f"**Vector Dimension:** {info['vector_dim']}")

        st.markdown("### Schema / Fields")
        df_fields = pd.DataFrame(info["fields"])
        st.dataframe(df_fields, use_container_width=True)

        st.markdown("### Index Configuration")
        df_index = pd.DataFrame([info["index"]])
        st.dataframe(df_index, use_container_width=True)

        st.markdown("### Ý nghĩa")
        st.markdown(
            """
- **Brute-force**: exact linear scan, không có schema/index/database workflow.
- **Milvus**: dữ liệu được tổ chức thành **collection**, có **vector field**, **metadata field**, và **HNSW index**.
- Có thể mở rộng thành hệ thống retrieval / RAG vì kết quả search trả về top-k chunks kèm metadata.
            """
        )