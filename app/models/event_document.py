from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class EventDocument:
    """
    Represents an event as a RAG-readable document
    """
    content: str
    metadata: Dict[str, Any]


def build_event_document(event: Dict[str, Any]) -> EventDocument:
    """
    Convert a single event JSON object into a RAG document
    """

    content = f"""
Event Name: {event.get("name")}
Event Type: {event.get("type")}
Event Description: {event.get("description")}

Event Details:
- Location: {event.get("location")}
- Date: {event.get("date")}
- Guest Count: {event.get("guestCount")}
- Status: {event.get("status")}

Budget Information:
- Total Budget: ₹{event.get("budget")}

This event requires suitable vendors, services, and packages
that align with the event type, budget, and location.
""".strip()

    metadata = {
        "event_id": event.get("id"),
        "event_name": event.get("name"),
        "event_type": event.get("type"),
        "location": event.get("location"),
        "budget": event.get("budget"),
        "guest_count": event.get("guestCount"),
        "status": event.get("status"),
        "date": event.get("date")
    }

    return EventDocument(
        content=content,
        metadata=metadata
    )


def build_event_documents(events: List[Dict[str, Any]]) -> List[EventDocument]:
    """
    Convert a list of events into RAG-ready documents
    """
    documents: List[EventDocument] = []

    for event in events:
        documents.append(build_event_document(event))

    return documents
from dataclasses import dataclass
from typing import Dict, Any, List


@dataclass
class EventDocument:
    """
    Represents an event CATEGORY (e.g., Wedding, Birthday).
    These documents ARE embedded and used for semantic grounding.
    """
    content: str
    metadata: Dict[str, Any]


def build_event_document(event: Dict[str, Any]) -> EventDocument:
    """
    Convert a single event category into a RAG-readable document.
    """

    content = f"""
Event Category: {event.get("name")}

Description:
{event.get("description")}

This event category typically involves planning activities such as
venue selection, decoration, catering, photography, entertainment,
and overall event coordination. Packages and services recommended
for this category should align with its purpose and scale.
""".strip()

    metadata = {
        "event_id": event.get("id"),
        "event_name": event.get("name"),
        "document_type": "EVENT_CATEGORY"
    }

    return EventDocument(
        content=content,
        metadata=metadata
    )


def build_event_documents(events: List[Dict[str, Any]]) -> List[EventDocument]:
    """
    Convert all event categories into RAG-ready documents.
    """

    documents: List[EventDocument] = []

    for event in events:
        documents.append(build_event_document(event))

    return documents
