"""Tests for what the agent remembers between turns. They run the real graph with a fake model, so
no API key or network is needed."""

import asyncio

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from isaac_says.agent.graph import build_graph
from isaac_says.agent.nodes import AgentNodes
from isaac_says.agent.schemas import (
    AnswerDraft,
    EvidenceGrade,
    InfoCheck,
    ReviewDraft,
    Route,
    SearchQueries,
)
from isaac_says.agent.service import ChatService
from isaac_says.agent.state import AgentState
from isaac_says.agent.tracing import Tracer
from isaac_says.config import Settings
from isaac_says.domain.models import Chunk, RetrievedChunk

ANSWERS = {
    InfoCheck: InfoCheck(enough_information=True, clarifying_question=""),
    SearchQueries: SearchQueries(queries=["dual axis chart"]),
    EvidenceGrade: EvidenceGrade(relevant_chunk_ids=["a#0"], sufficient=True),
    AnswerDraft: AnswerDraft(answer="", citations=[]),
    ReviewDraft: ReviewDraft(summary="", strengths=[], issues=[], next_step=""),
}
REVIEW_STEPS = [InfoCheck, SearchQueries, EvidenceGrade, ReviewDraft]


class FakeModel:
    """Gives each step a fixed answer, and keeps the last prompt each step sent."""

    def __init__(self, intents: list[str]):
        self.intents = iter(intents)
        self.prompts = {}

    async def structured(self, schema, system, user, *, long_output=False):
        self.prompts[schema] = user
        return Route(intent=next(self.intents)) if schema is Route else ANSWERS[schema]


class FakeIndex:
    async def asearch(self, query, k):
        chunk = Chunk(chunk_id="a#0", title="Dual axis", heading="Intro", text="Avoid them.")
        return [RetrievedChunk(chunk=chunk, score=0.8)]


def test_a_review_reads_earlier_reviews_but_not_earlier_questions():
    model = FakeModel(["question", "review", "review"])
    settings = Settings(_env_file=None)
    nodes = AgentNodes(llm=model, retriever=FakeIndex(), settings=settings)
    chat = ChatService(build_graph(nodes, InMemorySaver()), settings, Tracer(settings))

    async def send(message: str) -> list[str]:
        """Send one message, and return the prompts the four review steps wrote for it."""
        await chat.run_turn("thread-1", message)
        return [model.prompts.get(step, "") for step in REVIEW_STEPS]

    async def conversation():
        await send("Which colours suit a treemap?")
        first = await send("Please review my sales dashboard.")
        second = await send("I split the chart in two. Is it better now?")
        return first, second

    first, second = asyncio.run(conversation())
    for prompt in first + second:
        assert "sales dashboard" in prompt
        assert "treemap" not in prompt
    for prompt in second:
        assert "I split the chart in two" in prompt


def test_route_sets_every_field_that_belongs_to_one_turn():
    """A field left out would carry its value over from the last turn. Only messages are kept."""
    nodes = AgentNodes(llm=FakeModel(["question"]), retriever=None, settings=None)
    update = asyncio.run(nodes.route({"messages": [HumanMessage(content="hello")]}))
    assert set(update) == set(AgentState.__annotations__) - {"messages"}
    assert update["pending_question"] == ""
