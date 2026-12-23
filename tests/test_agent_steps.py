"""Tests for the evidence check and for refusing a review. A fake model stands in for the real
one, so no API key or network is needed."""

import asyncio

from langchain_core.messages import HumanMessage

from isaac_says.agent.nodes import AgentNodes
from isaac_says.agent.schemas import EvidenceGrade, InfoCheck, ReviewDraft, SearchQueries
from isaac_says.api.schemas import MAX_MESSAGE_CHARS
from isaac_says.domain.models import Chunk, RetrievedChunk

SOURCE = "A dual axis chart lets the reader compare two scales, but it often misleads them."


class FakeModel:
    """Returns a fixed answer instead of calling the model."""

    def __init__(self, answer):
        self.answer = answer

    async def structured(self, schema, system, user, *, long_output=False):
        return self.answer


def retrieved(chunk_id: str) -> dict:
    chunk = Chunk(chunk_id=chunk_id, title="Dual axis", heading="Intro", text=SOURCE)
    return RetrievedChunk(chunk=chunk, score=0.8).model_dump()


def run_grade(grade: EvidenceGrade) -> list[str]:
    """Run the grade step on two candidate chunks and return the ids it kept."""
    nodes = AgentNodes(llm=FakeModel(grade), retriever=None, settings=None)
    state = {
        "intent": "question",
        "messages": [],
        "queries": ["When should I use a dual axis chart?"],
        "candidates": [retrieved("a#0"), retrieved("b#0")],
    }
    kept = asyncio.run(nodes.grade(state))["relevant"]
    return [c["chunk"]["chunk_id"] for c in kept]


def test_grader_saying_not_enough_keeps_no_excerpts():
    """Even if the grader lists relevant excerpts, "not sufficient" means nothing is kept."""
    assert run_grade(EvidenceGrade(relevant_chunk_ids=["a#0"], sufficient=False)) == []


def test_grader_keeps_only_real_candidates_it_named():
    """An id the grader made up is ignored, and an unnamed candidate is not kept."""
    grade = EvidenceGrade(relevant_chunk_ids=["b#0", "invented#9"], sufficient=True)
    assert run_grade(grade) == ["b#0"]


def test_review_with_only_invented_quotes_is_refused_and_not_saved():
    """A review whose quotes are all invented becomes a refusal, and the user's work is never
    saved to the question queue."""
    saved = []

    async def record_gap(question: str) -> int:
        saved.append(question)
        return 1

    nodes = AgentNodes(llm=None, retriever=None, settings=None, gap_recorder=record_gap)
    state = {
        "intent": "review",
        "relevant": [retrieved("a#0")],
        "draft": {
            "summary": "A sales dashboard.",
            "strengths": [],
            "issues": [
                {
                    "title": "Two scales",
                    "problem": "Two axes.",
                    "advice": "Split the chart.",
                    "chunk_id": "a#0",
                    "quote": "dual axis charts are always fine",
                }
            ],
            "next_step": "Split the chart.",
        },
    }
    reply = asyncio.run(nodes.verify(state))["reply"]
    assert reply["kind"] == "not_covered"
    assert reply["question_id"] is None
    assert saved == []


def test_unanswered_question_is_saved_for_isaac():
    """A refused question is saved to the queue, as its standalone version."""
    saved = []

    async def record_gap(question: str) -> int:
        saved.append(question)
        return 7

    nodes = AgentNodes(llm=None, retriever=None, settings=None, gap_recorder=record_gap)
    state = {
        "intent": "question",
        "messages": [],
        "queries": ["What does Isaac say about dual axis charts?"],
    }
    reply = asyncio.run(nodes.not_covered(state))["reply"]
    assert reply["question_id"] == 7
    assert saved == ["What does Isaac say about dual axis charts?"]


def test_every_review_step_reads_a_long_message_to_the_end():
    """A fact near the end of the longest message the API accepts reaches all four review prompts."""
    fact = "The revenue axis starts at 40."
    message = ("My dashboard has many charts. " * 200)[:3900] + fact
    assert len(message) <= MAX_MESSAGE_CHARS

    answers = {
        InfoCheck: InfoCheck(enough_information=True, clarifying_question=""),
        SearchQueries: SearchQueries(queries=["axis starting point"]),
        EvidenceGrade: EvidenceGrade(relevant_chunk_ids=["a#0"], sufficient=True),
        ReviewDraft: ReviewDraft(summary="", strengths=[], issues=[], next_step=""),
    }
    prompts_seen = {}

    class RecordingModel:
        async def structured(self, schema, system, user, *, long_output=False):
            prompts_seen[schema] = user
            return answers[schema]

    nodes = AgentNodes(llm=RecordingModel(), retriever=None, settings=None)
    state = {
        "intent": "review",
        "messages": [HumanMessage(content=message)],
        "clarifications": 0,
        "candidates": [retrieved("a#0")],
        "relevant": [retrieved("a#0")],
    }
    for step in (nodes.info_check, nodes.rewrite_query, nodes.grade, nodes.write_review):
        asyncio.run(step(state))

    assert set(prompts_seen) == set(answers)
    for schema, prompt in prompts_seen.items():
        assert fact in prompt, f"{schema.__name__} did not get the end of the message"
