import json
import numpy as np
from pymilvus import MilvusClient, DataType
from sentence_transformers import SentenceTransformer
from config import (
    CHUNK_JSONL_PATH,
    EMBEDDING_NPY_PATH,
    MODEL_NAME,
    MILVUS_URI,
    COLLECTION_NAME,
    TOP_K
)


def load_chunks(jsonl_path: str = CHUNK_JSONL_PATH):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


chunks = load_chunks()
embeddings = np.load(EMBEDDING_NPY_PATH)
model = SentenceTransformer(MODEL_NAME)

client = MilvusClient(uri=MILVUS_URI)


def recreate_collection():
    if client.has_collection(collection_name=COLLECTION_NAME):
        client.drop_collection(collection_name=COLLECTION_NAME)

    dim = int(embeddings.shape[1])

    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_fields=False,
    )

    schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name="page", datatype=DataType.INT64)
    schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema
    )


def insert_data():
    data = []
    for i, item in enumerate(chunks):
        data.append({
            "id": int(item["id"]),
            "page": int(item["page"]),
            "text": item["text"],
            "vector": embeddings[i].tolist()
        })

    client.insert(
        collection_name=COLLECTION_NAME,
        data=data
    )


def create_hnsw_index():
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        index_name="vector_index",
        metric_type="COSINE",
        params={
            "M": 32,
            "efConstruction": 200
        }
    )

    client.create_index(
        collection_name=COLLECTION_NAME,
        index_params=index_params
    )


def load_collection():
    client.load_collection(collection_name=COLLECTION_NAME)


def setup_collection():
    recreate_collection()
    insert_data()
    create_hnsw_index()
    load_collection()
    print("Da setup xong collection voi HNSW.")
    print("Tong so records:", len(chunks))


def search_milvus(query: str, top_k: int = TOP_K, page_from=None, page_to=None):
    query_vec = model.encode([query], normalize_embeddings=True)[0]

    filter_expr = None
    if page_from is not None and page_to is not None:
        filter_expr = f"page >= {int(page_from)} and page <= {int(page_to)}"

    results = client.search(
        collection_name=COLLECTION_NAME,
        data=[query_vec.tolist()],
        anns_field="vector",
        limit=top_k,
        output_fields=["page", "text"],
        filter=filter_expr,
        search_params={
            "params": {
                "ef": 64
            }
        }
    )

    hits = []
    for hit in results[0]:
        entity = hit["entity"]
        hits.append({
            "score": float(hit["distance"]),
            "page": int(entity["page"]),
            "text": entity["text"]
        })

    return hits


def get_collection_info():
    return {
        "collection_name": COLLECTION_NAME,
        "num_records": len(chunks),
        "vector_dim": int(embeddings.shape[1]),
        "fields": [
            {"name": "id", "type": "INT64", "role": "Primary Key"},
            {"name": "page", "type": "INT64", "role": "Metadata"},
            {"name": "text", "type": "VARCHAR", "role": "Payload"},
            {"name": "vector", "type": f"FLOAT_VECTOR(dim={embeddings.shape[1]})", "role": "Embedding"}
        ],
        "index": {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "M": 32,
            "efConstruction": 200,
            "ef_search": 64
        }
    }


if __name__ == "__main__":
    setup_collection()

    q = "Why do we need database?"
    results = search_milvus(q, page_from=1, page_to=100)

    print(f"Query: {q}\n")
    for i, item in enumerate(results, start=1):
        print(f"Top {i} | score={item['score']:.4f} | page={item['page']}")
        print(item["text"])
        print("-" * 80)