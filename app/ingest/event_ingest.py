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
from app.models.event_document import build_event_documents, EventDocument


# Separate FAISS files for event categories
EVENT_FAISS_INDEX_PATH = f"{VECTORSTORE_DIR}/event_categories.index"
EVENT_METADATA_PATH = f"{VECTORSTORE_DIR}/event_categories_metadata.pkl"


def load_event_categories() -> List[dict]:
    """
    Load event categories from events.json
    """
    events_file = f"{DATA_DIR}/events.json"

    with open(events_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("events", [])


def create_embeddings(documents: List[EventDocument]) -> np.ndarray:
    """
    Generate embeddings for event category documents
    """
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    texts = [doc.content for doc in documents]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    return embeddings


def store_in_faiss(
    embeddings: np.ndarray,
    documents: List[EventDocument]
):
    """
    Store event category embeddings and metadata in FAISS
    """
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, EVENT_FAISS_INDEX_PATH)

    # Save metadata
    metadata = [doc.metadata for doc in documents]
    with open(EVENT_METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    print("Event category FAISS index and metadata saved successfully")


def ingest_event_categories():
    """
    Full ingestion pipeline for event categories
    """
    print("Starting event category ingestion...")

    events = load_event_categories()
    print(f"Loaded {len(events)} event categories")

    documents = build_event_documents(events)
    print("Converted event categories to RAG documents")

    embeddings = create_embeddings(documents)
    print(f"Generated embeddings with shape: {embeddings.shape}")

    store_in_faiss(embeddings, documents)

    print("Event category ingestion completed successfully")


# -------------------------------------------------
# CLI ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    ingest_event_categories()
