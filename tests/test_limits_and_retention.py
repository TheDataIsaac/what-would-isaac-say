"""Offline tests for the daily cap, the rate limiter, the question queue, the health check and
conversation cleanup. No model is called."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy import text

from isaac_says.agent.service import TurnResult
from isaac_says.api import limiter as limiter_module
from isaac_says.api.limiter import SlidingWindowLimiter
from isaac_says.api.routes import chat, meta
from isaac_says.config import Settings
from isaac_says.db.repository import Repository, question_key
from isaac_says.db.retention import delete_stale_threads, purge_stale_threads, stale_thread_ids
from isaac_says.db.session import init_db, make_engine, make_session_factory
from isaac_says.domain.models import RawPost
from isaac_says.domain.replies import NeedsInputReply
from isaac_says.ingestion.pipeline import run_ingest
from isaac_says.ingestion.snapshot import save_snapshot


def one_post() -> RawPost:
    text = " ".join(["alpha"] * 80)
    return RawPost(
        id=1,
        slug="sample-post",
        title="Sample Post",
        post_date=datetime(2025, 1, 1),
        canonical_url="https://example.com/p/sample-post",
        audience="everyone",
        type="newsletter",
        body_html=f"<h2>First</h2><p>{text}.</p>",
    )


def settings_for(tmp_path) -> Settings:
    # _env_file=None keeps the developer's .env out of the tests.
    return Settings(_env_file=None, data_dir=tmp_path)


# The daily cap


async def reserve_many(tmp_path, attempts: int, limit: int) -> list[bool]:
    engine = make_engine(f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
    await init_db(engine)
    repo = Repository(make_session_factory(engine))
    try:
        return await asyncio.gather(
            *(repo.reserve_turn("2026-12-23", limit) for _ in range(attempts))
        )
    finally:
        await engine.dispose()


def test_requests_arriving_together_cannot_pass_the_daily_cap(tmp_path):
    results = asyncio.run(reserve_many(tmp_path, attempts=12, limit=3))
    assert results.count(True) == 3


def test_a_new_day_starts_a_new_count(tmp_path):
    async def run() -> tuple[bool, bool]:
        engine = make_engine(f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
        await init_db(engine)
        repo = Repository(make_session_factory(engine))
        await repo.reserve_turn("2026-12-22", 1)
        result = await repo.reserve_turn("2026-12-22", 1), await repo.reserve_turn("2026-12-23", 1)
        await engine.dispose()
        return result

    assert asyncio.run(run()) == (False, True)


class FakeChat:
    async def run_turn(self, thread_id, message):
        return TurnResult(
            thread_id="t1", reply=NeedsInputReply(question="Which tool?"), latency_ms=1
        )


def test_an_invalid_request_does_not_use_up_the_daily_cap(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, daily_question_limit=1)
    engine = make_engine(settings.app_db_url)
    asyncio.run(init_db(engine))
    app = FastAPI()

    @app.middleware("http")
    async def add_request_id(request, call_next):
        request.state.request_id = "r1"
        return await call_next(request)

    app.include_router(chat.router)
    app.state.resources = SimpleNamespace(
        settings=settings,
        chat=FakeChat(),
        repo=Repository(make_session_factory(engine)),
        limiter=SlidingWindowLimiter(100),
    )
    client = TestClient(app)

    assert client.post("/chat", json={"message": ""}).status_code == 422  # not counted
    assert client.post("/chat", json={"message": "hello"}).status_code == 200  # uses the one place
    assert client.post("/chat", json={"message": "hello"}).status_code == 429
    asyncio.run(engine.dispose())


# The rate limiter


def test_rate_limiter_forgets_visitors_who_left(monkeypatch):
    """Otherwise every address that ever called the API would stay in memory."""
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(limiter_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    limiter = SlidingWindowLimiter(limit=1, window=60)

    for n in range(100):
        limiter.check(f"10.0.0.{n}")
    clock.now += 30
    limiter.check("recent")
    clock.now += 31  # the first 100 are now older than the window, "recent" is not
    limiter.check("new")

    assert set(limiter._hits) == {"recent", "new"}
    assert limiter.check("recent") == 29  # the cleanup did not reset its limit


# The question queue


def test_a_message_with_no_words_is_not_saved_as_a_question(tmp_path):
    async def run():
        engine = make_engine(f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}")
        await init_db(engine)
        repo = Repository(make_session_factory(engine))
        ids = [await repo.record_open_question(q) for q in ("???", "...", "Why?")]
        saved = [row.question for row in await repo.list_questions()]
        await engine.dispose()
        return ids, saved

    assert question_key("???") == ""
    ids, saved = asyncio.run(run())
    assert ids[:2] == [None, None]
    assert ids[2] is not None
    assert saved == ["Why?"]


# The health check


def health(tmp_path, chunks: int, ready_marker: bool):
    settings = settings_for(tmp_path)
    if ready_marker:
        settings.index_ready_path.write_text("337 chunks\n")
    app = FastAPI()
    app.include_router(meta.router)
    app.state.resources = SimpleNamespace(
        settings=settings, index=SimpleNamespace(count=lambda: chunks), posts=[]
    )
    return TestClient(app).get("/health")


@pytest.mark.parametrize(
    ("chunks", "ready_marker"),
    [(0, False), (0, True), (100, False)],  # empty, empty, half-built
)
def test_health_is_503_until_an_ingest_has_finished(tmp_path, chunks, ready_marker):
    response = health(tmp_path, chunks, ready_marker)
    assert response.status_code == 503
    assert response.json()["status"] == "index_not_ready"


def test_health_is_ok_with_a_finished_index(tmp_path):
    response = health(tmp_path, 337, ready_marker=True)
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


class BrokenEmbeddings(Embeddings):
    """Stands in for OpenAI failing partway through an ingest."""

    def embed_documents(self, texts):
        raise RuntimeError("OpenAI is down")

    def embed_query(self, text):
        raise RuntimeError("OpenAI is down")


def test_ready_marker_is_written_only_when_an_ingest_finishes(tmp_path, monkeypatch):
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")  # keep Chroma offline in tests
    settings = settings_for(tmp_path)
    save_snapshot([one_post()], settings.snapshot_path)
    settings.index_ready_path.write_text("from an earlier build\n")

    with pytest.raises(RuntimeError):
        run_ingest(settings, BrokenEmbeddings(), refresh=False)
    assert not settings.index_ready_path.exists()

    run_ingest(settings, DeterministicFakeEmbedding(size=8), refresh=False)
    assert settings.index_ready_path.exists()


def test_a_failed_load_before_the_index_changes_keeps_the_ready_marker(tmp_path):
    settings = settings_for(tmp_path)  # no snapshot saved, so loading the posts fails
    settings.index_ready_path.write_text("from an earlier build\n")
    with pytest.raises(FileNotFoundError):
        run_ingest(settings, DeterministicFakeEmbedding(size=8), refresh=False)
    assert settings.index_ready_path.exists()


# Conversation cleanup


async def save_step(saver: AsyncSqliteSaver, thread_id: str, saved_at: datetime) -> None:
    checkpoint = empty_checkpoint()
    checkpoint["ts"] = saved_at.isoformat()
    checkpoint["channel_values"] = {"messages": ["secret confidential text"]}
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    await saver.aput(config, checkpoint, {}, {})


def test_purge_command_with_no_saved_conversations_does_nothing(tmp_path):
    assert asyncio.run(purge_stale_threads(settings_for(tmp_path / "new"))) == 0


def test_cleanup_finds_conversations_that_were_never_logged(tmp_path):
    """A turn that errors is saved in the conversation store but never reaches the query log."""

    async def run() -> tuple[list[str], int, list[str]]:
        now = datetime.now(UTC)
        async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
            await save_step(saver, "errored-long-ago", now - timedelta(days=40))
            await save_step(saver, "active", now - timedelta(days=40))
            await save_step(saver, "active", now - timedelta(days=1))  # its newest step is recent
            found = await stale_thread_ids(saver, now - timedelta(days=30))
            deleted = await delete_stale_threads(saver, days=30)
            left = sorted({s.config["configurable"]["thread_id"] async for s in saver.alist(None)})
        return found, deleted, left

    found, deleted, left = asyncio.run(run())
    assert found == ["errored-long-ago"]
    assert deleted == 1
    assert left == ["active"]


def test_init_db_migrates_legacy_duplicate_feedback_rows_to_unique_index(tmp_path):
    """Existing SQLite DBs without a unique feedback index deduplicate cleanly on startup."""

    async def run():
        url = f"sqlite+aiosqlite:///{(tmp_path / 'legacy.db').as_posix()}"
        engine = make_engine(url)
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "CREATE TABLE query_logs ("
                    "id INTEGER PRIMARY KEY, request_id VARCHAR(32) NOT NULL UNIQUE, "
                    "thread_id VARCHAR(64) NOT NULL, intent VARCHAR(16) NOT NULL, "
                    "outcome VARCHAR(16) NOT NULL, latency_ms INTEGER NOT NULL, "
                    "input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, "
                    "cost_usd FLOAT NOT NULL, created_at DATETIME NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE feedback ("
                    "id INTEGER PRIMARY KEY, request_id VARCHAR(32) NOT NULL "
                    "REFERENCES query_logs (request_id), rating INTEGER NOT NULL, "
                    "comment TEXT, created_at DATETIME NOT NULL)"
                )
            )
            await conn.execute(text("CREATE INDEX ix_feedback_request_id ON feedback (request_id)"))
            await conn.execute(
                text(
                    "INSERT INTO query_logs (request_id, thread_id, intent, outcome, latency_ms, "
                    "input_tokens, output_tokens, cost_usd, created_at) "
                    "VALUES ('req-1', 't-1', 'answer', 'answer', 10, 1, 1, 0.0, '2026-12-01 00:00:00')"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO feedback (request_id, rating, comment, created_at) VALUES "
                    "('req-1', 1, 'first', '2026-12-01 00:00:01'), "
                    "('req-1', -1, 'second', '2026-12-01 00:00:02'), "
                    "('req-1', 1, 'final', '2026-12-01 00:00:03')"
                )
            )

        # Calling init_db twice confirms the migration is idempotent.
        await init_db(engine)
        await init_db(engine)

        repo = Repository(make_session_factory(engine))
        before_toggle = await repo.stats()
        async with engine.connect() as conn:
            rows = (
                await conn.execute(text("SELECT request_id, rating, comment FROM feedback"))
            ).all()
            indexes = (await conn.execute(text("PRAGMA index_list('feedback')"))).all()

        await repo.add_feedback("req-1", -1, "changed mind")
        after_toggle = await repo.stats()
        await engine.dispose()
        return rows, indexes, before_toggle, after_toggle

    rows, indexes, before_toggle, after_toggle = asyncio.run(run())
    assert rows == [("req-1", 1, "final")]
    assert any(idx[1] == "ix_feedback_request_id" and bool(idx[2]) for idx in indexes)
    assert (before_toggle.thumbs_up, before_toggle.thumbs_down) == (1, 0)
    assert (after_toggle.thumbs_up, after_toggle.thumbs_down) == (0, 1)
