from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class PackageDocument:
    """
    Represents an event package as a RAG-readable document.
    These documents ARE embedded and retrieved.
    """
    content: str
    metadata: Dict[str, Any]


def _format_inclusions(inclusions: List[Dict[str, Any]]) -> str:
    """
    Convert package inclusions into readable bullet text.
    """
    lines = []

    for item in inclusions:
        mandatory_text = "Mandatory" if item.get("mandatory") else "Optional"
        lines.append(
            f"- {item.get('title')}: {item.get('description')} ({mandatory_text})"
        )

    return "\n".join(lines)


def build_package_document(package: Dict[str, Any]) -> PackageDocument:
    """
    Convert a single package JSON object into a RAG document.
    """

    inclusions_text = _format_inclusions(package.get("inclusions", []))

    content = f"""
Package Name: {package.get("name")}
Event Category ID: {package.get("eventId")}

Description:
{package.get("description")}

Pricing & Popularity:
- Price: ₹{package.get("price")}
- Rating: {package.get("rating")} stars
- Total Reviews: {package.get("reviewCount")}

Included Services:
{inclusions_text}

This package is designed for the specified event category and
offers a structured combination of services suitable for the
scale, style, and budget expectations of the event.
""".strip()

    metadata = {
        "package_id": package.get("id"),
        "package_name": package.get("name"),
        "event_id": package.get("eventId"),
        "price": package.get("price"),
        "rating": package.get("rating"),
        "review_count": package.get("reviewCount"),
        "recommended": package.get("recommended", False),
        "document_type": "PACKAGE"
    }

    return PackageDocument(
        content=content,
        metadata=metadata
    )


def build_package_documents(packages: List[Dict[str, Any]]) -> List[PackageDocument]:
    """
    Convert a list of packages into RAG-ready documents.
    """

    documents: List[PackageDocument] = []

    for package in packages:
        documents.append(build_package_document(package))

    return documents
