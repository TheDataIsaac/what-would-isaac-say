"""Talks to the API for the Streamlit page. The page only uses the API, never the agent directly."""

import json
from collections.abc import Iterable, Iterator

import httpx

# What to show on screen while each step runs.
STEP_LABELS = {
    "route": "Understanding your message",
    "chitchat": "Replying",
    "info_check": "Checking I have enough detail",
    "ask_user": "Asking you a question",
    "rewrite_query": "Preparing the search",
    "retrieve": "Searching the newsletter",
    "grade": "Checking the evidence",
    "write_answer": "Writing the answer",
    "write_review": "Reviewing your work",
    "verify": "Verifying every quote",
    "not_covered": "Checking what I can say",
}

UNREACHABLE = "Could not reach the assistant. Is the API running?"
UNREADABLE = "The assistant sent a reply this page could not read. Please try again."


class ApiError(Exception):
    """The API returned an error. The message is fine to show to a visitor."""


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Parse a Server-Sent Events stream into ``(event, data)`` pairs.

    An event cut off before its closing blank line is dropped, because its data may be incomplete.
    """
    event, data = "message", ""
    for line in lines:
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data = line.split(":", 1)[1].strip()
        elif not line.strip() and data:  # a blank line ends one event
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError as error:
                raise ApiError(UNREADABLE) from error
            yield event, parsed
            event, data = "message", ""


def _raise_for_error(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if response.status_code == 401:
        raise ApiError("That admin key was not accepted.")
    if isinstance(detail, str):
        raise ApiError(detail)  # the API's own message, such as the daily limit being reached
    if response.status_code == 429:
        raise ApiError("You are sending messages too quickly. Please wait a moment.")
    raise ApiError(f"The server returned {response.status_code}.")


def _visitor(client_ip: str | None) -> dict[str, str]:
    """The header that passes on the visitor's address, as seen by the web server.

    With it the API can rate limit each visitor separately instead of limiting the UI as a whole.
    """
    return {"X-Real-IP": client_ip} if client_ip else {}


class ApiClient:
    def __init__(self, base_url: str, *, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(base_url=base_url, timeout=120.0)

    def _request(self, method: str, path: str, **kwargs):
        """Send one request and return its JSON. Every failure is an ApiError."""
        try:
            response = self._http.request(method, path, **kwargs)
            _raise_for_error(response)
            return None if response.status_code == 204 else response.json()  # 204 has no body
        except httpx.HTTPError as error:
            raise ApiError(UNREACHABLE) from error
        except ValueError as error:  # the body is not JSON
            raise ApiError(UNREADABLE) from error

    def stream_chat(
        self, message: str, thread_id: str | None, client_ip: str | None = None
    ) -> Iterator[tuple[str, dict]]:
        """Yield ("step", {...}) events, then one ("reply", {...}) event."""
        payload = {"message": message, **({"thread_id": thread_id} if thread_id else {})}
        try:
            with self._http.stream(
                "POST", "/chat/stream", json=payload, headers=_visitor(client_ip)
            ) as response:
                if not response.is_success:
                    response.read()
                    _raise_for_error(response)
                for event, data in parse_sse(response.iter_lines()):
                    if event == "error":
                        raise ApiError(data.get("detail", "Something went wrong."))
                    yield event, data
        except httpx.HTTPError as error:
            raise ApiError(UNREACHABLE) from error

    def delete_thread(self, thread_id: str, client_ip: str | None = None) -> None:
        """Delete a conversation from the server."""
        self._request("DELETE", f"/chat/{thread_id}", headers=_visitor(client_ip))

    def send_feedback(self, request_id: str, rating: int, client_ip: str | None = None) -> None:
        self._request(
            "POST",
            "/feedback",
            headers=_visitor(client_ip),
            json={"request_id": request_id, "rating": rating},
        )

    # ---- admin ------------------------------------------------------------------------------
    def admin_questions(self, api_key: str) -> list[dict]:
        return self._request("GET", "/admin/questions", headers={"X-API-Key": api_key})

    def admin_answer(self, api_key: str, question_id: int, answer: str) -> dict:
        return self._request(
            "POST",
            f"/admin/questions/{question_id}/answer",
            headers={"X-API-Key": api_key},
            json={"answer": answer},
        )

    def admin_stats(self, api_key: str) -> dict:
        return self._request("GET", "/admin/stats", headers={"X-API-Key": api_key})
