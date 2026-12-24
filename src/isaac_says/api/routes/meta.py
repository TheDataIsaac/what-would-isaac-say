"""Read-only endpoints about the service and the newsletter it knows."""

import asyncio

from fastapi import APIRouter, Depends, Query, Response, status

import isaac_says
from isaac_says.api.deps import Resources, get_resources
from isaac_says.api.schemas import HealthResponse, PostSummary

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse, summary="Is the service up and loaded?")
async def health(
    response: Response, resources: Resources = Depends(get_resources)
) -> HealthResponse:
    """503 until an ingest has finished, so a container with an empty or half-built index is not
    reported healthy (every question would get "not covered")."""
    # Counting reads from disk, so it runs in a thread and does not block other requests.
    chunks = await asyncio.to_thread(resources.index.count)
    ready = chunks > 0 and resources.settings.index_ready_path.exists()
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        status="ok" if ready else "index_not_ready",
        indexed_chunks=chunks,
        model=resources.settings.llm_model,
        version=isaac_says.__version__,
    )


@router.get(
    "/posts", response_model=list[PostSummary], summary="The newsletter posts the assistant knows"
)
async def posts(
    tag: str | None = Query(default=None, description="Only posts with this tag"),
    resources: Resources = Depends(get_resources),
) -> list[PostSummary]:
    found = resources.posts
    if tag:
        found = [p for p in found if tag.lower() in (t.lower() for t in p.tags)]
    return sorted(found, key=lambda p: p.published, reverse=True)
