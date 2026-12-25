"""Offline tests for batched multi-query retrieval in VectorIndex and AgentNodes."""

import asyncio
from types import SimpleNamespace

from langchain_core.embeddings import Embeddings

from isaac_says.agent.nodes import AgentNodes
from isaac_says.domain.models import Chunk, RetrievedChunk
from isaac_says.retrieval.index import VectorIndex


class CountingEmbeddings(Embeddings):
    """Deterministic unit-norm embeddings that count how many API calls happen."""

    def __init__(self) -> None:
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @staticmethod
    def _vec(text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "chart" in lowered or "pie" in lowered else 0.0,
            1.0 if "title" in lowered or "heading" in lowered else 0.0,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return self._vec(text)


def test_search_many_uses_one_embedding_call_and_matches_single_search(tmp_path):
    embedder = CountingEmbeddings()
    index = VectorIndex(tmp_path / "chroma", embedder)
    index.upsert(
        [
            Chunk(
                chunk_id="p1#0",
                title="Charts",
                heading="Pie",
                text="Avoid pie charts with many slices.",
            ),
            Chunk(
                chunk_id="p2#0",
                title="Titles",
                heading="Clarity",
                text="Write a clear chart title.",
            ),
        ]
    )
    embedder.doc_calls.clear()
    embedder.query_calls.clear()

    queries = ["pie chart slices", "chart title clarity"]
    batched = index.search_many(queries, k=5)

    assert len(embedder.doc_calls) == 1
    assert embedder.doc_calls[0] == queries
    assert embedder.query_calls == []
    assert len(batched) == 2

    singles = [index.search(q, k=5) for q in queries]
    for batch_res, single_res in zip(batched, singles, strict=True):
        assert [(r.chunk.chunk_id, r.score) for r in batch_res] == [
            (r.chunk.chunk_id, r.score) for r in single_res
        ]


def test_retrieve_uses_asearch_many_for_multi_query_reviews():
    chunk = Chunk(chunk_id="a#0", title="Post", heading="H1", text="Keep charts simple.")
    hit = RetrievedChunk(chunk=chunk, score=0.8)

    class BatchRetriever:
        def __init__(self) -> None:
            self.many_calls = []
            self.single_calls = []

        async def asearch(self, query: str, k: int) -> list[RetrievedChunk]:
            self.single_calls.append((query, k))
            return [hit]

        async def asearch_many(self, queries: list[str], k: int) -> list[list[RetrievedChunk]]:
            self.many_calls.append((list(queries), k))
            return [[hit] for _ in queries]

    retriever = BatchRetriever()
    settings = SimpleNamespace(review_top_k=5, retrieval_top_k=6, min_relevance_score=0.35)
    nodes = AgentNodes(llm=None, retriever=retriever, settings=settings)

    result = asyncio.run(nodes.retrieve({"intent": "review", "queries": ["q1", "q2", "q3"]}))
    assert retriever.many_calls == [(["q1", "q2", "q3"], 5)]
    assert retriever.single_calls == []
    assert len(result["candidates"]) == 1
