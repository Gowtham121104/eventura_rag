from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class ServiceDocument:
    """
    Represents an atomic service (e.g., Decoration, DJ) as a RAG-readable document.
    These documents ARE embedded and retrieved.
    """
    content: str
    metadata: Dict[str, Any]


def _format_features(features: List[str]) -> str:
    """
    Convert service features into readable bullet text.
    """
    return "\n".join([f"- {feature}" for feature in features])


def build_service_document(service: Dict[str, Any]) -> ServiceDocument:
    """
    Convert a single service JSON object into a RAG document.
    """

    features_text = _format_features(service.get("features", []))

    supported_events = ", ".join(service.get("supportedEventIds", []))

    content = f"""
Service Name: {service.get("name")}
Category: {service.get("category")}

Description:
{service.get("description")}

Pricing & Popularity:
- Base Price: ₹{service.get("basePrice")}
- Rating: {service.get("rating")} stars
- Total Reviews: {service.get("reviewCount")}
- Typical Duration: {service.get("duration")}

Key Features:
{features_text}

Supported Event Categories:
{supported_events}

This service can be booked individually or as part of an event package
and should be recommended based on event type, budget, and service needs.
""".strip()

    metadata = {
        "service_id": service.get("id"),
        "service_name": service.get("name"),
        "category": service.get("category"),
        "base_price": service.get("basePrice"),
        "rating": service.get("rating"),
        "review_count": service.get("reviewCount"),
        "supported_event_ids": service.get("supportedEventIds", []),
        "vendor_ids": service.get("vendorIds", []),
        "document_type": "SERVICE"
    }

    return ServiceDocument(
        content=content,
        metadata=metadata
    )


def build_service_documents(services: List[Dict[str, Any]]) -> List[ServiceDocument]:
    """
    Convert a list of services into RAG-ready documents.
    """

    documents: List[ServiceDocument] = []

    for service in services:
        documents.append(build_service_document(service))

    return documents
