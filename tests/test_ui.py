"""Tests for how the web page talks to the API, and what it does when the API lets it down."""

import httpx
import pytest

from isaac_says.ui.client import ApiClient, ApiError, parse_sse


def client_for(handler) -> ApiClient:
    """An ApiClient whose requests go to handler instead of the network."""
    transport = httpx.MockTransport(handler)
    return ApiClient("", client=httpx.Client(base_url="http://api", transport=transport))


CALLS = {
    "stream_chat": lambda api: list(api.stream_chat("hello", None)),
    "delete_thread": lambda api: api.delete_thread("thread-1"),
    "send_feedback": lambda api: api.send_feedback("request-1", 1),
    "admin_questions": lambda api: api.admin_questions("key"),
    "admin_answer": lambda api: api.admin_answer("key", 1, "An answer."),
    "admin_stats": lambda api: api.admin_stats("key"),
}


def test_an_event_with_broken_json_is_an_api_error():
    with pytest.raises(ApiError):
        list(parse_sse(["event: reply", "data: {not json", ""]))


def test_an_event_cut_off_halfway_is_dropped():
    lines = ["event: step", 'data: {"node": "route"}', "", "event: reply", 'data: {"thread_']
    assert list(parse_sse(lines)) == [("step", {"node": "route"})]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_every_call_reports_a_dropped_connection_as_an_api_error(call):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ApiError, match="Could not reach the assistant"):
        call(client_for(refuse))


@pytest.mark.parametrize("body", ["<html>Bad gateway</html>", ""], ids=["html", "empty"])
def test_a_reply_that_is_not_json_is_an_api_error(body):
    api = client_for(lambda request: httpx.Response(200, text=body))
    with pytest.raises(ApiError, match="could not read"):
        api.admin_stats("key")


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS.keys())
def test_every_call_reports_a_reply_that_does_not_unzip_as_an_api_error(call):
    headers = {"content-encoding": "gzip"}
    body = httpx.ByteStream(b"not a gzip file")
    with pytest.raises(ApiError):
        call(client_for(lambda request: httpx.Response(200, headers=headers, stream=body)))


def test_feedback_and_delete_pass_on_the_visitors_address():
    """Without it the API would count every visitor's clicks against one shared rate limit."""
    seen = []

    def answer(request):
        seen.append((request.method, request.headers.get("X-Real-IP")))
        return httpx.Response(204)

    api = client_for(answer)
    api.delete_thread("thread-1", "203.0.113.7")
    api.send_feedback("request-1", 1, "203.0.113.7")
    assert seen == [("DELETE", "203.0.113.7"), ("POST", "203.0.113.7")]


def test_the_page_shows_an_error_when_the_stream_ends_without_a_reply(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")  # Streamlit is an optional extra
    no_reply = [("step", {"node": "route"}), ("ping", {})]
    monkeypatch.setattr(ApiClient, "stream_chat", lambda *args: iter(no_reply))

    page = testing.AppTest.from_file("../src/isaac_says/ui/streamlit_app.py", default_timeout=30)
    page.run().chat_input[0].set_value("hello").run()

    assert not page.exception
    assert [error.value for error in page.error] == ["The reply was cut off. Please try again."]
