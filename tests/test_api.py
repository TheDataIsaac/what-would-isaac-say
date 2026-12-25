"""Tests for the streamed chat endpoint and the browser (CORS) rules. A fake agent replies, so no
API key or network is needed."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from isaac_says.agent.service import TurnResult, Usage
from isaac_says.api.limiter import SlidingWindowLimiter
from isaac_says.api.main import create_app
from isaac_says.api.routes import chat
from isaac_says.api.schemas import ChatRequest
from isaac_says.config import Settings, get_settings
from isaac_says.db.repository import Repository
from isaac_says.db.session import init_db, make_engine, make_session_factory
from isaac_says.domain.replies import ChitchatReply
from isaac_says.ui.client import parse_sse


class FakeChat:
    async def stream_turn(self, thread_id, message):
        yield {"type": "step", "node": "route"}
        result = TurnResult(
            thread_id="thread-1",
            reply=ChitchatReply(text="Hello"),
            latency_ms=12,
            usage=Usage(input_tokens=100, output_tokens=20, cost_usd=0.001),
            intent="chitchat",
        )
        yield {"type": "reply", "result": result}


@pytest.fixture
def resources(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    engine = make_engine(settings.app_db_url)
    asyncio.run(init_db(engine))
    yield SimpleNamespace(
        settings=settings,
        chat=FakeChat(),
        repo=Repository(make_session_factory(engine)),
        limiter=SlidingWindowLimiter(100),
    )
    asyncio.run(engine.dispose())


@pytest.fixture
def client(resources):
    app = create_app()
    app.state.resources = resources  # the real startup is skipped, because it needs an OpenAI key
    return TestClient(app)


def test_a_streamed_reply_can_be_rated_the_moment_it_arrives(resources):
    """The turn is saved before the reply is sent, so feedback on it is never "unknown"."""

    async def rate_on_arrival() -> bool:
        request = SimpleNamespace(state=SimpleNamespace(request_id="request-1"))
        response = await chat.chat_stream(ChatRequest(message="hello"), request, resources)
        async for event in response.body_iterator:
            if event.startswith("event: reply"):
                # Returning here stops reading the stream, like a visitor who closes the page.
                return await resources.repo.add_feedback("request-1", 1, None)
        return False

    assert asyncio.run(rate_on_arrival()) is True
    stats = asyncio.run(resources.repo.stats())
    assert (stats.total_queries, stats.total_cost_usd) == (1, 0.001)


def test_stream_sends_the_steps_then_one_reply(client):
    response = client.post("/chat/stream", json={"message": "hello"})
    (step_name, step), (reply_name, reply) = parse_sse(response.text.splitlines())

    assert (step_name, step) == ("step", {"node": "route"})
    assert reply_name == "reply"
    assert reply == {
        "type": "reply",
        "thread_id": "thread-1",
        "reply": {"kind": "chitchat", "text": "Hello"},
        "latency_ms": 12,
        "request_id": response.headers["X-Request-ID"],
    }
    rating = {"request_id": reply["request_id"], "rating": 1}
    assert client.post("/feedback", json=rating).status_code == 201


def test_a_browser_may_delete_a_conversation(client):
    """Browsers ask with an OPTIONS request first, and only send the DELETE if it is allowed."""
    response = client.options(
        "/chat/thread-1",
        headers={
            "Origin": get_settings().cors_origins[0],
            "Access-Control-Request-Method": "DELETE",
        },
    )
    assert response.status_code == 200
    assert "DELETE" in response.headers["Access-Control-Allow-Methods"]


def test_non_ascii_admin_api_key_returns_401_not_500(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, admin_api_key="super-secret-key")
    engine = make_engine(settings.app_db_url)
    asyncio.run(init_db(engine))
    app = create_app()
    app.state.resources = SimpleNamespace(
        settings=settings,
        chat=FakeChat(),
        repo=Repository(make_session_factory(engine)),
        limiter=SlidingWindowLimiter(100),
    )
    client = TestClient(app, raise_server_exceptions=False)

    bad = client.get("/admin/stats", headers={"X-API-Key": b"caf\xe9"})
    good = client.get("/admin/stats", headers={"X-API-Key": "super-secret-key"})
    asyncio.run(engine.dispose())

    assert bad.status_code == 401
    assert good.status_code == 200


def test_toggling_feedback_updates_single_row_and_does_not_inflate_stats(client, resources):
    response = client.post("/chat/stream", json={"message": "hello"})
    _, (_, reply) = parse_sse(response.text.splitlines())
    req_id = reply["request_id"]

    assert client.post("/feedback", json={"request_id": req_id, "rating": 1}).status_code == 201
    first = asyncio.run(resources.repo.stats())
    assert (first.thumbs_up, first.thumbs_down) == (1, 0)

    # Toggling to thumbs-down updates the same row instead of inserting a second row.
    assert (
        client.post(
            "/feedback", json={"request_id": req_id, "rating": -1, "comment": "missed point"}
        ).status_code
        == 201
    )
    second = asyncio.run(resources.repo.stats())
    assert (second.thumbs_up, second.thumbs_down) == (0, 1)

    # Retrying thumbs-up again still keeps exactly one rating counted.
    assert client.post("/feedback", json={"request_id": req_id, "rating": 1}).status_code == 201
    third = asyncio.run(resources.repo.stats())
    assert (third.thumbs_up, third.thumbs_down) == (1, 0)
