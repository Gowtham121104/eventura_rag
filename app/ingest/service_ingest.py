import json
import pickle
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import (
    DATA_DIR,
    VECTORSTORE_DIR,
    EMBEDDING_MODEL_NAME
)
from app.models.service_document import (
    build_service_documents,
    ServiceDocument
)

# -------------------------------------------------
# FAISS paths for services
# -------------------------------------------------
SERVICE_FAISS_INDEX_PATH = f"{VECTORSTORE_DIR}/services.index"
SERVICE_METADATA_PATH = f"{VECTORSTORE_DIR}/services_metadata.pkl"


# -------------------------------------------------
# Load services from JSON
# -------------------------------------------------
def load_services() -> List[dict]:
    """
    Load services from services.json
    """
    services_file = f"{DATA_DIR}/services.json"

    with open(services_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("services", [])


# -------------------------------------------------
# Create embeddings
# -------------------------------------------------
def create_embeddings(
    documents: List[ServiceDocument]
) -> np.ndarray:
    """
    Generate embeddings for service documents
    """
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [doc.content for doc in documents]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings


# -------------------------------------------------
# Store embeddings + metadata in FAISS
# -------------------------------------------------
def store_in_faiss(
    embeddings: np.ndarray,
    documents: List[ServiceDocument]
):
    """
    Store service embeddings and metadata in FAISS
    """
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, SERVICE_FAISS_INDEX_PATH)

    # Save metadata
    metadata = [doc.metadata for doc in documents]
    with open(SERVICE_METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("Service FAISS index and metadata saved successfully")


# -------------------------------------------------
# Full ingestion pipeline
# -------------------------------------------------
def ingest_services():
    """
    Full ingestion pipeline for services
    """
    print("Starting service ingestion...")

    services = load_services()
    print(f"Loaded {len(services)} services")

    documents = build_service_documents(services)
    print("Converted services to RAG documents")

    embeddings = create_embeddings(documents)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    store_in_faiss(embeddings, documents)

    print("Service ingestion completed successfully")


# -------------------------------------------------
# CLI ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    ingest_services()
