import json
import pickle
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import (
    DATA_DIR,
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    EMBEDDING_MODEL_NAME
)
from app.models.vendor_document import build_vendor_documents, VendorDocument


def load_vendors() -> List[dict]:
    """
    Load vendors from vendors.json
    """
    vendors_file = f"{DATA_DIR}/vendors.json"

    with open(vendors_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("vendors", [])


def create_embeddings(documents: List[VendorDocument]):
    """
    Generate embeddings for vendor documents
    """
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [doc.content for doc in documents]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings


def store_in_faiss(embeddings: np.ndarray, documents: List[VendorDocument]):
    """
    Store embeddings and metadata in FAISS
    """
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, FAISS_INDEX_PATH)

    # Save metadata separately
    metadata = [doc.metadata for doc in documents]
    with open(FAISS_METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("FAISS index and metadata saved successfully")


def ingest_vendors():
    """
    Full ingestion pipeline
    """
    print("Starting vendor ingestion...")

    vendors = load_vendors()
    print(f"Loaded {len(vendors)} vendors")

    documents = build_vendor_documents(vendors)
    print("Converted vendors to RAG documents")

    embeddings = create_embeddings(documents)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    store_in_faiss(embeddings, documents)

    print("Vendor ingestion completed successfully")


# -------------------------------------------------
# CLI Entry Point
# -------------------------------------------------
if __name__ == "__main__":
    ingest_vendors()
