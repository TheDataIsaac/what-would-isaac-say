"""Test for the MCP search tool, with a fake search index."""

from isaac_says import mcp_server


def test_searches_share_one_index(monkeypatch):
    opened = []

    class FakeIndex:
        def __init__(self, folder, embeddings):
            opened.append(folder)

        def search(self, query, k):
            return []

    monkeypatch.setattr("isaac_says.retrieval.index.VectorIndex", FakeIndex)
    monkeypatch.setattr("isaac_says.retrieval.embeddings.make_embeddings", lambda settings: None)
    mcp_server._index.cache_clear()

    try:
        mcp_server.search_posts("dual axis charts")
        mcp_server.search_posts("treemaps")
    finally:
        mcp_server._index.cache_clear()  # so no other test gets the fake index

    assert len(opened) == 1
