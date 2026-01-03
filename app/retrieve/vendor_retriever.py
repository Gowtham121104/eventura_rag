import pickle
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import (
    FAISS_INDEX_PATH,
    FAISS_METADATA_PATH,
    EMBEDDING_MODEL_NAME,
    TOP_K_RESULTS
)


class VendorRetriever:
    """
    Handles semantic retrieval of vendors using FAISS
    """

    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.index = self._load_faiss_index()
        self.metadata = self._load_metadata()

    def _load_faiss_index(self):
        """
        Load FAISS index from disk
        """
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            return index
        except Exception as e:
            raise RuntimeError(
                "FAISS index not found. Please run vendor ingestion first."
            ) from e

    def _load_metadata(self) -> List[Dict[str, Any]]:
        """
        Load vendor metadata from disk
        """
        try:
            with open(FAISS_METADATA_PATH, "rb") as f:
                metadata = pickle.load(f)
            return metadata
        except Exception as e:
            raise RuntimeError(
                "Metadata file not found. Please run vendor ingestion first."
            ) from e

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_RESULTS
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-K relevant vendors for a query
        """

        # Convert query to embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        # Perform similarity search
        distances, indices = self.index.search(query_embedding, top_k)

        results: List[Dict[str, Any]] = []

        for idx in indices[0]:
            if idx < len(self.metadata):
                results.append(self.metadata[idx])

        return results


# -------------------------------------------------
# Simple Manual Test (Optional)
# -------------------------------------------------
if __name__ == "__main__":
    retriever = VendorRetriever()
    matches = retriever.retrieve(
        "wedding photography with drone shots"
    )

    for match in matches:
        print(match)
