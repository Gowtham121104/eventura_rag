from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class VendorDocument:
    """
    Represents a single vendor as a RAG-ready document
    """
    content: str
    metadata: Dict[str, Any]


def build_vendor_document(vendor: Dict[str, Any]) -> VendorDocument:
    """
    Converts a vendor JSON object into a RAG-readable document
    """

    # Build a rich natural language description
    content = f"""
Vendor Name: {vendor.get("name")}
Category: {vendor.get("category")}
Description: {vendor.get("description")}

Location: {vendor.get("location")}
Experience: {vendor.get("experience")}

Pricing:
- Starting Price: ₹{vendor.get("price")}

Reputation:
- Rating: {vendor.get("rating")} stars
- Total Reviews: {vendor.get("reviewCount")}

Key Features:
{", ".join(vendor.get("features", []))}

This vendor is suitable for events such as weddings, corporate events,
birthday parties, and private celebrations depending on requirements.
""".strip()

    # Metadata is NOT embedded but used for filtering & tracing
    metadata = {
        "vendor_id": vendor.get("id"),
        "vendor_name": vendor.get("name"),
        "category": vendor.get("category"),
        "location": vendor.get("location"),
        "price": vendor.get("price"),
        "rating": vendor.get("rating"),
        "review_count": vendor.get("reviewCount"),
        "experience": vendor.get("experience")
    }

    return VendorDocument(
        content=content,
        metadata=metadata
    )


def build_vendor_documents(vendors: List[Dict[str, Any]]) -> List[VendorDocument]:
    """
    Converts a list of vendors into RAG-ready documents
    """
    documents: List[VendorDocument] = []

    for vendor in vendors:
        documents.append(build_vendor_document(vendor))

    return documents
