import httpx
from fastapi import APIRouter

from app.config import settings
from app.schemas.dataset import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check backend and local Ollama service availability."""
    ollama_available = False
    ollama_model_ready = False

    if settings.ollama_enabled:
        try:
            async with httpx.AsyncClient(base_url=settings.ollama_base_url, timeout=3.0) as client:
                resp = await client.get("/api/tags")
                if resp.status_code == 200:
                    ollama_available = True
                    models = [m.get("name", "") for m in resp.json().get("models", [])]
                    ollama_model_ready = any(
                        m == settings.ollama_model or m.startswith(f"{settings.ollama_model}:")
                        for m in models
                    )
        except httpx.HTTPError:
            ollama_available = False
            ollama_model_ready = False

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        ollama_enabled=settings.ollama_enabled,
        ollama_available=ollama_available,
        ollama_model=settings.ollama_model,
        ollama_model_ready=ollama_model_ready,
        ollama_base_url=settings.ollama_base_url,
    )
