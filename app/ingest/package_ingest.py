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
from app.models.package_document import (
    build_package_documents,
    PackageDocument
)

# -------------------------------------------------
# FAISS paths for packages
# -------------------------------------------------
PACKAGE_FAISS_INDEX_PATH = f"{VECTORSTORE_DIR}/packages.index"
PACKAGE_METADATA_PATH = f"{VECTORSTORE_DIR}/packages_metadata.pkl"


# -------------------------------------------------
# Load packages from JSON
# -------------------------------------------------
def load_packages() -> List[dict]:
    """
    Load packages from packages.json
    """
    packages_file = f"{DATA_DIR}/packages.json"

    with open(packages_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("packages", [])


# -------------------------------------------------
# Create embeddings
# -------------------------------------------------
def create_embeddings(
    documents: List[PackageDocument]
) -> np.ndarray:
    """
    Generate embeddings for package documents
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
    documents: List[PackageDocument]
):
    """
    Store package embeddings and metadata in FAISS
    """
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, PACKAGE_FAISS_INDEX_PATH)

    # Save metadata
    metadata = [doc.metadata for doc in documents]
    with open(PACKAGE_METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("Package FAISS index and metadata saved successfully")


# -------------------------------------------------
# Full ingestion pipeline
# -------------------------------------------------
def ingest_packages():
    """
    Full ingestion pipeline for event packages
    """
    print("Starting package ingestion...")

    packages = load_packages()
    print(f"Loaded {len(packages)} packages")

    documents = build_package_documents(packages)
    print("Converted packages to RAG documents")

    embeddings = create_embeddings(documents)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    store_in_faiss(embeddings, documents)

    print("Package ingestion completed successfully")


# -------------------------------------------------
# CLI ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    ingest_packages()
