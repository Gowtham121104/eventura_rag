import pickle
from typing import List, Dict, Any, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import (
    VECTORSTORE_DIR,
    EMBEDDING_MODEL_NAME,
    TOP_K_RESULTS
)

# -------------------------------------------------
# FAISS paths for services
# -------------------------------------------------
SERVICE_FAISS_INDEX_PATH = f"{VECTORSTORE_DIR}/services.index"
SERVICE_METADATA_PATH = f"{VECTORSTORE_DIR}/services_metadata.pkl"


class ServiceRetriever:
    """
    Handles semantic retrieval of services using FAISS.
    """

    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = self._load_faiss_index()
        self.metadata = self._load_metadata()

    # -------------------------------------------------
    # Load FAISS index
    # -------------------------------------------------
    def _load_faiss_index(self):
        try:
            return faiss.read_index(SERVICE_FAISS_INDEX_PATH)
        except Exception as e:
            raise RuntimeError(
                "Service FAISS index not found. "
                "Please run service_ingest.py first."
            ) from e

    # -------------------------------------------------
    # Load metadata
    # -------------------------------------------------
    def _load_metadata(self) -> List[Dict[str, Any]]:
        try:
            with open(SERVICE_METADATA_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            raise RuntimeError(
                "Service metadata not found. "
                "Please run service_ingest.py first."
            ) from e

    # -------------------------------------------------
    # Public retrieval API
    # -------------------------------------------------
    def retrieve(
        self,
        query: str,
        event_id: Optional[str] = None,
        budget: Optional[float] = None,
        category: Optional[str] = None,
        top_k: int = TOP_K_RESULTS
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant services using semantic similarity
        and rule-based filtering.
        """

        # Step 1: Encode query
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        # Step 2: Semantic search
        distances, indices = self.index.search(query_embedding, top_k)

        results: List[Dict[str, Any]] = []

        for idx in indices[0]:
            if idx >= len(self.metadata):
                continue

            service = self.metadata[idx]

            # -------------------------------
            # Rule-based filters
            # -------------------------------

            # Event compatibility filter
            if event_id is not None:
                supported_events = service.get("supported_event_ids", [])
                if event_id not in supported_events:
                    continue

            # Budget filter
            if budget is not None:
                price = service.get("base_price")
                if price is not None and price > budget:
                    continue

            # Category filter
            if category is not None:
                if service.get("category") != category:
                    continue

            results.append(service)

        return results


# -------------------------------------------------
# Manual Test
# -------------------------------------------------
if __name__ == "__main__":
    retriever = ServiceRetriever()

    matches = retriever.retrieve(
        query="DJ service for birthday party",
        event_id="event_birthday",
        budget=20000,
        category="DJ"
    )

    for match in matches:
        print(match)
