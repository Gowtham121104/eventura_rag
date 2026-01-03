from typing import Dict, Any, List, Optional

from app.retrieve.package_retriever import PackageRetriever
from app.retrieve.service_retriever import ServiceRetriever


class EventuraRAGService:
    """
    Central orchestration layer for Eventura RAG.

    Responsibilities:
    - Understand user intent + event category
    - Retrieve relevant packages
    - Retrieve relevant services
    - Apply rule-based filtering
    - Return UI-ready structured output
    """

    def __init__(self):
        self.package_retriever = PackageRetriever()
        self.service_retriever = ServiceRetriever()

    # -------------------------------------------------
    # PUBLIC API
    # -------------------------------------------------
    def recommend(
        self,
        query: str,
        event_id: str,
        budget: Optional[float] = None,
        recommended_packages_only: bool = False,
        service_category: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Unified recommendation API.

        Returns:
        - Recommended packages
        - Relevant services
        """

        packages = self._recommend_packages(
            query=query,
            event_id=event_id,
            budget=budget,
            recommended_only=recommended_packages_only
        )

        services = self._recommend_services(
            query=query,
            event_id=event_id,
            budget=budget,
            category=service_category
        )

        return {
            "eventId": event_id,
            "query": query,
            "packages": packages,
            "services": services
        }

    # -------------------------------------------------
    # PACKAGE RECOMMENDATION
    # -------------------------------------------------
    def _recommend_packages(
        self,
        query: str,
        event_id: str,
        budget: Optional[float],
        recommended_only: bool
    ) -> List[Dict[str, Any]]:
        """
        Retrieve and rank packages for an event.
        """

        raw_packages = self.package_retriever.retrieve(
            query=query,
            event_id=event_id,
            budget=budget,
            recommended_only=recommended_only
        )

        return [
            {
                "packageId": pkg.get("package_id"),
                "name": pkg.get("package_name"),
                "price": pkg.get("price"),
                "rating": pkg.get("rating"),
                "reviewCount": pkg.get("review_count"),
                "recommended": pkg.get("recommended")
            }
            for pkg in raw_packages
        ]

    # -------------------------------------------------
    # SERVICE RECOMMENDATION
    # -------------------------------------------------
    def _recommend_services(
        self,
        query: str,
        event_id: str,
        budget: Optional[float],
        category: Optional[str]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant atomic services with deduplication.
        """

        raw_services = self.service_retriever.retrieve(
            query=query,
            event_id=event_id,
            budget=budget,
            category=category
        )

        unique_services: Dict[str, Dict[str, Any]] = {}

        for svc in raw_services:
            service_id = svc.get("service_id")
            if service_id not in unique_services:
                unique_services[service_id] = svc

        return [
            {
                "serviceId": svc.get("service_id"),
                "name": svc.get("service_name"),
                "category": svc.get("category"),
                "basePrice": svc.get("base_price"),
                "rating": svc.get("rating"),
                "reviewCount": svc.get("review_count"),
                "vendorIds": svc.get("vendor_ids")
            }
            for svc in unique_services.values()
        ]


# -------------------------------------------------
# MANUAL TEST
# -------------------------------------------------
if __name__ == "__main__":
    rag = EventuraRAGService()

    result = rag.recommend(
        query="recommended wedding package with decoration and DJ",
        event_id="event_wedding",
        budget=200000,
        recommended_packages_only=True,
        service_category=None
    )

    from pprint import pprint
    pprint(result)
