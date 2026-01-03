from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from app.rag_service import EventuraRAGService

# -------------------------------------------------
# App Initialization
# -------------------------------------------------
app = FastAPI(
    title="Eventura RAG API",
    description="Eventura AI-powered recommendation engine (Events, Packages, Services)",
    version="2.0.0"
)

rag_service = EventuraRAGService()

# -------------------------------------------------
# Health Check
# -------------------------------------------------
@app.get("/health")
def health_check():
    return {
        "status": "OK",
        "service": "eventura-rag",
        "message": "RAG service is running successfully"
    }

# -------------------------------------------------
# Request Models
# -------------------------------------------------
class RagRequest(BaseModel):
    query: str
    eventId: str
    budget: Optional[float] = None
    recommendedPackagesOnly: Optional[bool] = False
    serviceCategory: Optional[str] = None


# -------------------------------------------------
# Response Models
# -------------------------------------------------
class PackageResponse(BaseModel):
    packageId: str
    name: str
    price: float
    rating: float
    reviewCount: int
    recommended: bool


class ServiceResponse(BaseModel):
    serviceId: str
    name: str
    category: str
    basePrice: float
    rating: float
    reviewCount: int
    vendorIds: List[str]


class RagResponse(BaseModel):
    eventId: str
    query: str
    packages: List[PackageResponse]
    services: List[ServiceResponse]


# -------------------------------------------------
# RAG Recommendation Endpoint
# -------------------------------------------------
@app.post("/rag/recommend", response_model=RagResponse)
def recommend(request: RagRequest):
    """
    Unified RAG endpoint:
    - Uses event category
    - Recommends packages
    - Recommends services
    """

    try:
        result: Dict[str, Any] = rag_service.recommend(
            query=request.query,
            event_id=request.eventId,
            budget=request.budget,
            recommended_packages_only=request.recommendedPackagesOnly,
            service_category=request.serviceCategory
        )

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"RAG recommendation failed: {str(e)}"
        )
