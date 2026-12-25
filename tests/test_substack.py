"""Offline tests for Substack archive pagination and post filtering."""

import json

import httpx

from isaac_says.ingestion.substack import SubstackClient


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(
        base_url="https://explainthedata.substack.com",
        transport=httpx.MockTransport(handler),
    )


def test_list_slugs_follows_cursor_pagination_without_sending_offset():
    """Substack's /api/v1/archive rejects offset=0 and returns {posts, nextCursor}."""
    seen_queries: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen_queries.append(params)
        assert "offset" not in params
        if "cursor" not in params:
            payload = {
                "posts": [{"id": 10, "slug": "newest"}, {"id": 9, "slug": "second"}],
                "nextCursor": "cursor-page-2",
            }
        elif params["cursor"] == "cursor-page-2":
            payload = {
                # Repeat id 9 across page boundary to verify deduplication.
                "posts": [{"id": 9, "slug": "second"}, {"id": 8, "slug": "oldest"}],
                "nextCursor": None,
            }
        else:
            raise AssertionError(f"Unexpected cursor: {params['cursor']}")
        return httpx.Response(200, text=json.dumps(payload))

    client = SubstackClient("explainthedata", client=_mock_client(handler), delay_seconds=0)
    assert client.list_slugs() == ["newest", "second", "oldest"]
    assert seen_queries == [
        {"sort": "new", "limit": "12"},
        {"sort": "new", "limit": "12", "cursor": "cursor-page-2"},
    ]


def test_list_slugs_stops_if_cursor_repeats():
    """A repeated nextCursor cannot cause an infinite pagination loop."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            text=json.dumps({"posts": [{"id": 1, "slug": "only-post"}], "nextCursor": "same"}),
        )

    client = SubstackClient("explainthedata", client=_mock_client(handler), delay_seconds=0)
    assert client.list_slugs() == ["only-post"]
    assert calls == 2


def test_fetch_all_keeps_public_newsletters_sorted_oldest_first():
    """Paid posts and non-newsletter types are skipped; remaining posts sort by post_date."""
    posts_by_slug = {
        "new-free": {
            "id": 2,
            "slug": "new-free",
            "title": "New Free",
            "post_date": "2026-12-15T12:00:00Z",
            "canonical_url": "https://explainthedata.substack.com/p/new-free",
            "audience": "everyone",
            "type": "newsletter",
            "body_html": "<p>Hello</p>",
        },
        "paid-only": {
            "id": 3,
            "slug": "paid-only",
            "title": "Paid Only",
            "post_date": "2026-12-10T12:00:00Z",
            "canonical_url": "https://explainthedata.substack.com/p/paid-only",
            "audience": "only_paid",
            "type": "newsletter",
            "body_html": "<p>Secret</p>",
        },
        "old-free": {
            "id": 1,
            "slug": "old-free",
            "title": "Old Free",
            "post_date": "2026-10-02T12:00:00Z",
            "canonical_url": "https://explainthedata.substack.com/p/old-free",
            "audience": "everyone",
            "type": "newsletter",
            "body_html": "<p>First</p>",
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/archive":
            return httpx.Response(
                200,
                text=json.dumps(
                    {
                        "posts": [
                            {"id": 2, "slug": "new-free"},
                            {"id": 3, "slug": "paid-only"},
                            {"id": 1, "slug": "old-free"},
                        ],
                        "nextCursor": None,
                    }
                ),
            )
        slug = request.url.path.removeprefix("/api/v1/posts/")
        return httpx.Response(200, text=json.dumps(posts_by_slug[slug]))

    client = SubstackClient("explainthedata", client=_mock_client(handler), delay_seconds=0)
    fetched = client.fetch_all()
    assert [p.slug for p in fetched] == ["old-free", "new-free"]
