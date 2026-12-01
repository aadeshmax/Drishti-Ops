"""Shared hermetic offline fixtures and fast ASGI test client for backend tests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
for path_str in (str(REPO_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from backend.main import app  # noqa: E402
from modules.agent_warroom import run_agent_dispatch  # noqa: E402
from modules.spatial_router import run_spatial_analysis  # noqa: E402
from modules.vision_georef import run_vision_georef  # noqa: E402
from schemas import DispatchResponse, SpatialResponse, VisionResponse  # noqa: E402


@dataclass(frozen=True)
class ASGIResponse:
    """Lightweight HTTP response container returned by the native ASGI test client."""

    status_code: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        """Decode response payload as UTF-8 text."""
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> dict[str, object]:
        """Parse JSON response body into a dictionary."""
        parsed = json.loads(self.text)
        return parsed if isinstance(parsed, dict) else {"data": parsed}


class NativeASGIClient:
    """Persistent-loop ASGI 3.0 test client for sub-millisecond in-memory HTTP assertions."""

    def __init__(self, asgi_app: object) -> None:
        """Initialize client around a FastAPI / Starlette ASGI application."""
        self._app = asgi_app
        self._loop: asyncio.AbstractEventLoop | None = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Reuse a single event loop across test calls for maximum speed."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    async def _request(
        self,
        method: str,
        target: str,
        json_body: object | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ASGIResponse:
        """Dispatch a single HTTP request directly through the ASGI application stack."""
        parsed = urllib.parse.urlsplit(target)
        raw_path = parsed.path.encode("latin-1")
        unquoted_path = urllib.parse.unquote(parsed.path)
        query_bytes = parsed.query.encode("latin-1")

        req_body = b""
        req_headers: list[tuple[bytes, bytes]] = [
            (b"host", b"testserver"),
            (b"accept", b"application/json"),
        ]
        if extra_headers:
            for h_key, h_val in extra_headers.items():
                req_headers.append((h_key.lower().encode("latin-1"), h_val.encode("latin-1")))
        if json_body is not None:
            req_body = json.dumps(json_body).encode("utf-8")
            req_headers.append((b"content-type", b"application/json"))
            req_headers.append((b"content-length", str(len(req_body)).encode("latin-1")))

        scope: dict[str, object] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": unquoted_path,
            "raw_path": raw_path,
            "query_string": query_bytes,
            "root_path": "",
            "headers": req_headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }

        body_sent = False
        status_code = 500
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def receive() -> dict[str, object]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": req_body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: dict[str, object]) -> None:
            nonlocal status_code
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status_code = int(message.get("status", 500))  # type: ignore[arg-type]
                raw_hdrs = message.get("headers", [])
                if isinstance(raw_hdrs, list):
                    for k, v in raw_hdrs:
                        resp_headers[bytes(k).decode("latin-1").lower()] = bytes(v).decode(
                            "latin-1"
                        )
            elif msg_type == "http.response.body":
                chunk = message.get("body", b"")
                if isinstance(chunk, (bytes, bytearray)):
                    chunks.append(bytes(chunk))

        await self._app(scope, receive, send)  # type: ignore[operator]
        return ASGIResponse(
            status_code=status_code,
            headers=resp_headers,
            body=b"".join(chunks),
        )

    def get(self, url: str, headers: dict[str, str] | None = None) -> ASGIResponse:
        """Execute synchronous HTTP GET against the ASGI app."""
        return self._get_loop().run_until_complete(
            self._request("GET", url, extra_headers=headers)
        )

    def post(
        self,
        url: str,
        json_body: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> ASGIResponse:
        """Execute synchronous HTTP POST against the ASGI app."""
        return self._get_loop().run_until_complete(
            self._request("POST", url, json_body=json_body, extra_headers=headers)
        )

    def options(self, url: str, headers: dict[str, str] | None = None) -> ASGIResponse:
        """Execute synchronous HTTP OPTIONS preflight request against the ASGI app."""
        return self._get_loop().run_until_complete(
            self._request("OPTIONS", url, extra_headers=headers)
        )


@pytest.fixture(scope="session", autouse=True)
def offline_hermetic_session() -> Iterator[None]:
    """Guarantee zero external LLM or weather network calls across the entire test session."""
    keys = ("GEMINI_API_KEY", "GROQ_API_KEY", "DRISHTI_OFFLINE_MODE")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ["GEMINI_API_KEY"] = ""
    os.environ["GROQ_API_KEY"] = ""
    os.environ["DRISHTI_OFFLINE_MODE"] = "1"
    try:
        yield
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


@pytest.fixture(scope="session")
def api_client() -> NativeASGIClient:
    """Provide a session-scoped ASGI test client."""
    return NativeASGIClient(app)


@pytest.fixture(scope="session")
def pipeline_outputs() -> tuple[VisionResponse, SpatialResponse, DispatchResponse]:
    """Execute Vision, Spatial, and War Room modules once per session."""
    vision = run_vision_georef()
    spatial = run_spatial_analysis(vision.detections)
    dispatch = run_agent_dispatch(vision, spatial)
    return vision, spatial, dispatch
