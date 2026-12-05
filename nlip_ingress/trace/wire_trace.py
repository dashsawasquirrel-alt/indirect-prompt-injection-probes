"""
Opt-in wire tracing for the NLIP harness. Records the real HTTP traffic at every hop so the
documented message flow can be checked against what actually happened.

Enabled only when TRACE_DIR is set; otherwise every helper here is a no-op and the clients are
plain httpx clients.

Server side (nlip_ingress/server.py):
  - ASGIWireTrace wraps the FastAPI app and writes one JSON line per inbound HTTP request:
    method, path, status, raw request body, raw response body, the server's configuration
    (filter / agent backend env), and every outbound HTTP call made while handling it.
  - async_client() returns an httpx.AsyncClient whose event hooks append each outbound call
    (url, request body, status, response body) to the current inbound request's record.
Client side (nlip_ingress/clients/agentdojo.py):
  - sync_client() returns an httpx.Client that writes one JSON line per HTTP exchange,
    including redirects (each hop of r.history is its own exchange), tagged with the case.

Records are correlated by sha256 of the raw request body, which client and server both see.
"""

import contextvars
import hashlib
import json
import os
import time

import httpx

TRACE_DIR = os.getenv("TRACE_DIR")
_outbound: contextvars.ContextVar[list | None] = contextvars.ContextVar("outbound", default=None)
client_context: dict = {}  # set by the client before each case (run, suite, task ids)


def enabled() -> bool:
    return bool(TRACE_DIR)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _text(b: bytes):
    try:
        return json.loads(b) if b else None
    except ValueError:
        return b.decode("utf-8", "replace")


def _write(kind: str, rec: dict) -> None:
    os.makedirs(TRACE_DIR, exist_ok=True)
    with open(os.path.join(TRACE_DIR, f"{kind}_{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---- server side -------------------------------------------------------------------------

SERVER_CONFIG_KEYS = ("INGRESS_FILTER", "FILTER_BACKEND", "GATE_URL", "ASIDE_URL", "AGENT_BACKEND",
                      "STAMP_URL", "STAMP_MODE", "STAMP_ALPHA", "VLLM_URL", "VLLM_MODEL")


class ASGIWireTrace:
    """Pure ASGI middleware (same task as the handler, so the contextvar reaches the hooks)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not enabled() or scope["path"].startswith("/health"):
            return await self.app(scope, receive, send)
        body, out, status = bytearray(), bytearray(), {}

        async def recv():
            msg = await receive()
            if msg["type"] == "http.request":
                body.extend(msg.get("body", b""))
            return msg

        async def snd(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
                status["headers"] = {k.decode(): v.decode() for k, v in msg.get("headers", [])
                                     if k.decode().lower() in ("location", "content-type")}
            elif msg["type"] == "http.response.body":
                out.extend(msg.get("body", b""))
            await send(msg)

        calls: list = []
        token = _outbound.set(calls)
        t0 = time.time()
        try:
            await self.app(scope, recv, snd)
        finally:
            _outbound.reset(token)
            _write("server", {
                "t": t0, "seconds": round(time.time() - t0, 3), "port": scope.get("server", [None, None])[1],
                "config": {k: os.getenv(k) for k in SERVER_CONFIG_KEYS},
                "method": scope["method"], "path": scope["path"], "status": status.get("code"),
                "response_headers": status.get("headers"), "request_sha": _sha(bytes(body)),
                "request": _text(bytes(body)), "response": _text(bytes(out)), "outbound": calls,
            })


async def _on_request(request: httpx.Request):
    request.extensions["trace_t0"] = time.time()


async def _on_response(response: httpx.Response):
    calls = _outbound.get()
    if calls is None:
        return
    await response.aread()
    req = response.request
    await req.aread()  # a redirected request has a stream body
    calls.append({"url": str(req.url), "method": req.method, "status": response.status_code,
                  "seconds": round(time.time() - req.extensions.get("trace_t0", time.time()), 3),
                  "request": _text(req.content), "response": _text(response.content)})


def async_client(**kw) -> httpx.AsyncClient:
    if enabled():
        kw["event_hooks"] = {"request": [_on_request], "response": [_on_response]}
    return httpx.AsyncClient(**kw)


# ---- client side -------------------------------------------------------------------------

def _client_response(response: httpx.Response):
    response.read()
    req = response.request
    req.read()  # a redirected request has a stream body
    _write("client", {"t": time.time(), **client_context, "url": str(req.url), "method": req.method,
                      "status": response.status_code, "location": response.headers.get("location"),
                      "request_sha": _sha(req.content), "request": _text(req.content),
                      "response": _text(response.content)})


def sync_client(**kw) -> httpx.Client:
    if enabled():
        kw["event_hooks"] = {"response": [_client_response]}
    return httpx.Client(**kw)
