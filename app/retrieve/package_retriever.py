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
# FAISS paths for packages
# -------------------------------------------------
PACKAGE_FAISS_INDEX_PATH = f"{VECTORSTORE_DIR}/packages.index"
PACKAGE_METADATA_PATH = f"{VECTORSTORE_DIR}/packages_metadata.pkl"


class PackageRetriever:
    """
    Handles semantic retrieval of event packages using FAISS.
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
            return faiss.read_index(PACKAGE_FAISS_INDEX_PATH)
        except Exception as e:
            raise RuntimeError(
                "Package FAISS index not found. "
                "Please run package_ingest.py first."
            ) from e

    # -------------------------------------------------
    # Load metadata
    # -------------------------------------------------
    def _load_metadata(self) -> List[Dict[str, Any]]:
        try:
            with open(PACKAGE_METADATA_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            raise RuntimeError(
                "Package metadata not found. "
                "Please run package_ingest.py first."
            ) from e

    # -------------------------------------------------
    # Public retrieval API
    # -------------------------------------------------
    def retrieve(
        self,
        query: str,
        event_id: Optional[str] = None,
        budget: Optional[float] = None,
        recommended_only: bool = False,
        top_k: int = TOP_K_RESULTS
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant packages based on semantic similarity
        and rule-based filtering.
        """

        # Step 1: Convert query to embedding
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

            package = self.metadata[idx]

            # Step 3: Rule-based filtering

            # Event category filter
            if event_id is not None:
                if package.get("event_id") != event_id:
                    continue

            # Budget filter
            if budget is not None:
                price = package.get("price")
                if price is not None and price > budget:
                    continue

            # Recommended filter
            if recommended_only:
                if not package.get("recommended", False):
                    continue

            results.append(package)

        return results


# -------------------------------------------------
# Manual Test
# -------------------------------------------------
if __name__ == "__main__":
    retriever = PackageRetriever()

    matches = retriever.retrieve(
        query="recommended wedding package under 2 lakhs",
        event_id="event_wedding",
        budget=200000,
        recommended_only=True
    )

    for match in matches:
        print(match)
