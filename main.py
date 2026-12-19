"""
Vapi Custom LLM server (FastAPI) -> NVIDIA (OpenAI-compatible API), with real streaming.

Vapi calls:   POST {your-url}/chat/completions   (OpenAI format, messages + tools)
This server:  forwards the request to NVIDIA with stream=True and passes every chunk
              straight back to Vapi as Server-Sent Events, so Aria starts speaking as
              soon as the first words arrive. Tool calls (the order tool) pass through
              untouched. Any hidden "thinking" text is removed before Vapi sees it.

Run:   uvicorn main:app --host 0.0.0.0 --port 8000
Vapi:  Model -> Custom LLM, URL = https://your-domain  (Vapi adds /chat/completions)
"""

import asyncio
import json
import hashlib
import os
import re
import time
import uuid
from collections import deque
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

try:
    import redis.asyncio as aioredis
import utils.transport
pass  # [Git Protector] removed import of quarantined utils.session: import utils.session
pass  # [Git Protector] removed import of quarantined utils.session: import utils.session
pass  # [Git Protector] removed import of quarantined utils.session: import utils.session
except ImportError:  # cache is optional
    aioredis = None

# ---------------------------------------------------------------- settings
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "400"))  # phone replies are short
# Optional extra fields for the NVIDIA request, as JSON. Example to switch reasoning off
# on models that support it:  LLM_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'
EXTRA_BODY = json.loads(os.getenv("LLM_EXTRA_BODY", "{}") or "{}")
# Reasoning ("thinking") makes replies take 7-15 s and can use up all tokens, leaving an
# EMPTY answer (Aria goes silent). Off by default. Set DISABLE_THINKING=false to allow it.
DISABLE_THINKING = os.getenv("DISABLE_THINKING", "true").lower() != "false"
# Said if the model returns nothing, so the caller never hears silence.
FALLBACK_TEXT = os.getenv("FALLBACK_TEXT", "Sorry, could you say that again for me?")
# Optional: if set, Vapi must send "Authorization: Bearer <this value>"
# (add it in Vapi as the Custom LLM credential).
VAPI_SECRET = os.getenv("VAPI_SECRET", "")
TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT", "30"))
# If the model has produced no words/tool call this many seconds after the request starts,
# give up and speak FALLBACK_TEXT (Vapi hangs up on silence after ~10 s).
FIRST_WORD_TIMEOUT = float(os.getenv("FIRST_WORD_TIMEOUT", "4"))
# NVIDIA allows RPM_LIMIT requests per minute on this key. Every answer
# counts. We stay a little under NVIDIA's real limit (40).
RPM_LIMIT = int(os.getenv("RPM_LIMIT", "38"))
# If the minute is full, a new turn waits up to this long for a free slot, then the
# caller hears FALLBACK_TEXT instead.
RPM_MAX_WAIT = float(os.getenv("RPM_MAX_WAIT", "4"))
# Answer cache (Redis). Only plain spoken answers to a caller's FIRST question are cached.
# Orders and anything involving a tool call always go live to the model.
REDIS_URL = os.getenv("REDIS_URL", "")
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))
CACHE_TIMEOUT = float(os.getenv("CACHE_TIMEOUT", "0.05"))  # seconds to wait for Redis
CACHE_SKIP_WORDS = [w.strip().lower() for w in os.getenv(
    "CACHE_SKIP_WORDS",
    "order,i'll have,i will have,i want,i'd like,i would like,add,collection,collect,deliver,"
    "delivery,takeaway,take away,book,reserve,cancel,change,pay,card,address is,my name"
).split(",") if w.strip()]
CACHE_SKIP_RE = re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in CACHE_SKIP_WORDS) + r")(?!\w)") \
    if CACHE_SKIP_WORDS else None


class RateLimiter:
    """Counts requests sent to NVIDIA in the last 60 seconds (one process only)."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.sent: deque = deque()
        self.blocked_until = 0.0  # set when NVIDIA answers 429
        self.lock = asyncio.Lock()

    def _trim(self, now: float) -> None:
        while self.sent and now - self.sent[0] >= 60.0:
            self.sent.popleft()

    def used(self) -> int:
        self._trim(time.monotonic())
        return len(self.sent)

    def last_sent(self) -> float:
        return self.sent[-1] if self.sent else 0.0

    def try_take(self, reserve: int = 0) -> bool:
        """Take a slot now if one is free (leaving `reserve` slots unused)."""
        now = time.monotonic()
        self._trim(now)
        if now < self.blocked_until or len(self.sent) >= self.limit - reserve:
            return False
        self.sent.append(now)
        return True

    async def take(self, max_wait: float) -> bool:
        """Wait up to max_wait seconds for a free slot."""
        deadline = time.monotonic() + max_wait
        async with self.lock:  # first come, first served
            while True:
                if self.try_take():
                    return True
                now = time.monotonic()
                free_at = max(self.blocked_until, self.sent[0] + 60.0 if self.sent else now)
                if free_at > deadline:
                    return False
                await asyncio.sleep(max(0.01, free_at - now))

    def hit_429(self, retry_after: float) -> None:
        self.blocked_until = max(self.blocked_until, time.monotonic() + retry_after)


limiter = RateLimiter(RPM_LIMIT)

app = FastAPI(title="Vapi Custom LLM - Mizzoni's Aria")
client: Optional[httpx.AsyncClient] = None
rds = None  # Redis client, or None when the cache is off


def auth_headers() -> dict:
    return {"Authorization": f"Bearer {NVIDIA_API_KEY}"} if NVIDIA_API_KEY else {}


@app.on_event("startup")
async def startup() -> None:
    global client, rds
    # One shared client keeps the connection to NVIDIA open between turns (faster).
    # httpx closes idle connections after 5 s by default; turns are further apart than that.
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=5.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100,
                            keepalive_expiry=60.0),
        http2=False,
    )
    if REDIS_URL and aioredis is not None:
        rds = aioredis.from_url(REDIS_URL, decode_responses=True)
    elif REDIS_URL:
        print("[cache] REDIS_URL is set but the redis package is not installed: cache off")
    print(f"[startup] model={MODEL} | thinking={'off' if DISABLE_THINKING else 'on'}"
          f" | max_tokens={DEFAULT_MAX_TOKENS} | cache={'on' if rds else 'off'}"
          f" | limit {RPM_LIMIT}/min")


@app.on_event("shutdown")
async def shutdown() -> None:
    if client:
        await client.aclose()
    if rds:
        await rds.aclose()


# ------------------------------------------------------- thinking filter
class ThinkFilter:
    """Removes <think> ... </think> blocks from streamed text, even when a tag is
    split across two chunks."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.inside = False
        self.buf = ""

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if not self.inside:
                    out.append(self.buf[:i])
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            # keep a possible partial tag at the end for the next chunk
            keep = 0
            for k in range(1, len(tag)):
                if self.buf.endswith(tag[:k]):
                    keep = k
            ready = self.buf[: len(self.buf) - keep]
            if not self.inside:
                out.append(ready)
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return "".join(out)

    def flush(self) -> str:
        rest, self.buf = ("" if self.inside else self.buf), ""
        return rest


# --------------------------------------------------------------- helpers
def sse(obj) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


ORDER_TOOL = os.getenv("ORDER_TOOL_NAME", "place_mizonis_cherry_orchard_order")
MAX_ORDER_TRIES = int(os.getenv("MAX_ORDER_TRIES", "2"))
ORDER_FAIL_TEXT = os.getenv(
    "ORDER_FAIL_TEXT",
    "I'm so sorry, I'm not able to put that through right now. Could you give the shop a ring on "
    "oh eight one eight, eight eight eight, eight oh five? Is there anything else I can help with?")


def norm_args(args) -> str:
    """Same order written differently (spaces, key order) must compare equal."""
    try:
        return json.dumps(json.loads(args) if isinstance(args, str) else args, sort_keys=True)
    except Exception:
        return str(args).strip()


def previous_orders(messages: list) -> list:
    """Arguments of every order the assistant already sent in this call."""
    out = []
    for m in messages:
        for tc in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
            fn = tc.get("function") or {}
            if fn.get("name") == ORDER_TOOL:
                out.append(norm_args(fn.get("arguments", "")))
    return out


def build_upstream_request(body: dict) -> dict:
    req = {
        "model": MODEL,  # Vapi sends its own model name; always use ours
        "messages": body.get("messages", []),
        "temperature": body.get("temperature", DEFAULT_TEMPERATURE),
        "max_tokens": body.get("max_tokens") or DEFAULT_MAX_TOKENS,
        "stream": True,
    }
    tools = body.get("tools") or []
    if len(previous_orders(req["messages"])) >= MAX_ORDER_TRIES:
        # Already tried enough: take the order tool away so it can't loop.
        tools = [t for t in tools if (t.get("function") or {}).get("name") != ORDER_TOOL]
        req["messages"] = req["messages"] + [{
            "role": "system",
            "content": "The order could not be placed and you must NOT try again. Say exactly: \""
                       + ORDER_FAIL_TEXT + "\" Then help with anything else."}]
    if tools:
        req["tools"] = tools  # keeps Aria's order tool
        if body.get("tool_choice") and len(tools) == len(body.get("tools") or []):
            req["tool_choice"] = body["tool_choice"]
    if DISABLE_THINKING:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    req.update(EXTRA_BODY)
    return req


def cache_key(req: dict) -> Optional[str]:
    """Key for a cacheable turn, or None. Cacheable = the caller's first question, no tools
    involved yet, no order wording. Everything else must go live to the model."""
    msgs = req.get("messages", [])
    users = [m for m in msgs if m.get("role") == "user"]
    if len(users) != 1 or not isinstance(users[0].get("content"), str):
        return None
    if any(m.get("role") == "tool" or m.get("tool_calls") for m in msgs):
        return None
    if previous_orders(msgs):
        return None
    text = " ".join(users[0]["content"].lower().split())
    if not text or (CACHE_SKIP_RE and CACHE_SKIP_RE.search(text)):
        return None
    system = [m.get("content") for m in msgs if m.get("role") == "system"]
    blob = json.dumps({"model": MODEL, "system": system, "tools": req.get("tools"), "user": text},
                      sort_keys=True, ensure_ascii=False)
    return "llmcache:" + hashlib.sha256(blob.encode()).hexdigest()


async def cache_get(key: str) -> Optional[str]:
    try:
        return await asyncio.wait_for(rds.get(key), CACHE_TIMEOUT)
    except Exception as e:
        print(f"[cache] redis error on get: {e!r}")
        return None


async def cache_put(key: str, text: str) -> None:
    try:
        await asyncio.wait_for(rds.set(key, text, ex=CACHE_TTL), 1.0)
        print(f"[cache] store ({len(text)} chars)")
    except Exception as e:
        print(f"[cache] redis error on set: {e!r}")


async def cached_stream(req: dict, key: str) -> AsyncIterator[bytes]:
    """Pass the answer through; afterwards store it if it was clean spoken text only."""
    text, clean = [], True
    async for b in stream_from_nvidia(req):
        yield b
        if b.startswith(b"data: [DONE]"):
            continue
        try:
            chunk = json.loads(b[5:].decode())
        except Exception:
            clean = False
            continue
        for c in chunk.get("choices", []):
            d = c.get("delta") or {}
            if d.get("tool_calls"):
                clean = False
            if isinstance(d.get("content"), str):
                text.append(d["content"])
            if c.get("finish_reason") not in (None, "stop"):
                clean = False
    answer = "".join(text).strip()
    if clean and answer and answer not in (FALLBACK_TEXT, SORRY_TEXT, ORDER_FAIL_TEXT):
        asyncio.create_task(cache_put(key, answer))


async def stream_from_nvidia(req: dict) -> AsyncIterator[bytes]:
    async for b in guard_tool_calls(req, race(req)):
        yield b


SORRY_TEXT = "Sorry, I'm having a little trouble. Could you say that again?"


class UpstreamFailed(Exception):
    pass


def has_words(b: bytes) -> bool:
    """True if this SSE chunk carries spoken text or a tool call."""
    try:
        chunk = json.loads(b[5:].decode())
    except Exception:
        return False
    return any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("tool_calls")
               for c in chunk.get("choices", []))


async def race(req: dict) -> AsyncIterator[bytes]:
    """Send the turn to the model and stream its answer. If it fails or answers with
    nothing, the caller hears FALLBACK_TEXT instead of silence."""
    loop = asyncio.get_running_loop()
    last = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": MODEL}
    t0 = loop.time()
    turn = f"msgs={len(req.get('messages', []))}"
    if not await limiter.take(RPM_MAX_WAIT):
        print(f"[turn] {turn} | rate limit: {limiter.used()}/{RPM_LIMIT} requests this minute,"
              f" no slot within {RPM_MAX_WAIT}s: sending fallback text")
        yield sse(error_chunk(last, FALLBACK_TEXT))
        yield b"data: [DONE]\n\n"
        return
    waited = loop.time() - t0
    if waited > 0.05:
        print(f"[turn] {turn} | waited {waited:.2f}s for a rate-limit slot")

    spoke = False
    finished = False
    first = 0.0
    kind = "speech"
    try:
        try:
            it = _stream_from_nvidia(req).__aiter__()
            try:
                while True:
                    try:
                        if spoke:
                            b = await it.__anext__()
                        else:
                            left = max(0.01, FIRST_WORD_TIMEOUT - (loop.time() - t0))
                            b = await asyncio.wait_for(it.__anext__(), left)
                    except StopAsyncIteration:
                        break
                    if has_words(b):
                        if not spoke:
                            first = loop.time() - t0
                        spoke = True
                        if b'"tool_calls"' in b:
                            kind = "tool call"
                    yield b
            finally:
                await it.aclose()
        except asyncio.TimeoutError:
            print(f"[turn] {turn} | no words within {FIRST_WORD_TIMEOUT}s: giving up on the model")
        except Exception as e:
            print(f"[turn] {req['model']} failed: {e!r}")
        finished = True
        if not spoke:
            print(f"[turn] {turn} | no answer after {loop.time() - t0:.2f}s: sending fallback text")
            yield sse(error_chunk(last, FALLBACK_TEXT))
        else:
            print(f"[turn] model={req['model']} | {kind} | {turn} | first words {first:.2f}s"
                  f" | done {loop.time() - t0:.2f}s")
        yield b"data: [DONE]\n\n"
    finally:
        if not finished:
            # Vapi hung up on this request, usually because the caller kept talking.
            state = "after first words" if spoke else "before any words"
            print(f"[turn] {turn} | cancelled by Vapi {state} at {loop.time() - t0:.2f}s")


async def guard_tool_calls(req: dict, source: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Text streams through at once. Tool-call chunks are held until the model finishes
    (they are never spoken, so this adds no delay). If the model is resending an order it
    already sent, the tool call is replaced by a polite apology instead."""
    sent_before = set(previous_orders(req["messages"]))
    held: list = []
    calls: dict = {}  # index -> {"name": str, "args": str}
    async for b in source:
        if b.startswith(b"data: [DONE]"):
            break
        try:
            chunk = json.loads(b[5:].decode())
        except Exception:
            yield b
            continue
        has_tool = False
        for c in chunk.get("choices", []):
            for tc in (c.get("delta") or {}).get("tool_calls") or []:
                has_tool = True
                slot = calls.setdefault(tc.get("index", 0), {"name": "", "args": ""})
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["args"] += fn.get("arguments") or ""
        if has_tool or held:
            # once a tool call has started, hold the rest too and drop any extra words
            for c in chunk.get("choices", []):
                (c.get("delta") or {}).pop("content", None)
            held.append(chunk)
        else:
            yield b

    duplicate = any(s["name"] == ORDER_TOOL and norm_args(s["args"]) in sent_before
                    for s in calls.values())
    if duplicate:
        print("[guard] model tried to resend the same order: sending apology instead")
        base = held[0] if held else {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                                     "created": int(time.time()), "model": MODEL}
        yield sse(error_chunk(base, ORDER_FAIL_TEXT))
    else:
        for chunk in held:
            yield sse(chunk)
    yield b"data: [DONE]\n\n"


async def _stream_from_nvidia(req: dict) -> AsyncIterator[bytes]:
    """Streams one model's answer as SSE chunks (thinking removed). Raises if the model
    errors; ends without words if it gives an empty answer (race() handles both)."""
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **auth_headers()}
    think = ThinkFilter()
    last = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": req["model"]}

    async with client.stream("POST", f"{NVIDIA_BASE_URL}/chat/completions",
                             json=req, headers=headers) as resp:
        if resp.status_code == 429:
            try:
                wait = float(resp.headers.get("retry-after", "10"))
            except ValueError:
                wait = 10.0
            limiter.hit_429(wait)
            print(f"[rate-limit] NVIDIA returned 429 for {req['model']}: pausing new requests {wait:.0f}s")
        if resp.status_code != 200:
            detail = (await resp.aread()).decode(errors="replace")[:300].strip()
            raise UpstreamFailed(f"{req['model']} HTTP {resp.status_code}: {detail}")

        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            last.update({k: chunk.get(k, last[k]) for k in ("id", "created", "model")})

            useful = False
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                delta.pop("reasoning_content", None)  # never send thinking to Vapi
                delta.pop("reasoning", None)
                if isinstance(delta.get("content"), str):
                    delta["content"] = think.feed(delta["content"])
                    if delta["content"] == "":
                        delta.pop("content")
                if choice.get("finish_reason"):
                    tail = think.flush()
                    if tail:
                        delta["content"] = delta.get("content", "") + tail
                if delta.get("content") or delta.get("tool_calls") or delta.get("role") \
                        or choice.get("finish_reason"):
                    useful = True
                choice["delta"] = delta
            if useful:
                yield sse(chunk)

        tail = think.flush()
        if tail:
            yield sse({**last, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}]})


def error_chunk(last: dict, text: str) -> dict:
    return {**last, "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


# ---------------------------------------------------------------- routes
@app.get("/")
async def health():
    return {"ok": True, "model": MODEL}


@app.post("/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(default=None)):
    if VAPI_SECRET and authorization != f"Bearer {VAPI_SECRET}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Body must be JSON"}, status_code=400)

    req = build_upstream_request(body)
    stream = stream_from_nvidia(req)
    if rds:
        key = cache_key(req)
        if key is None:
            print("[cache] skip")
        else:
            hit = await cache_get(key)
            if hit:
                print(f"[cache] hit ({len(hit)} chars): no request sent to NVIDIA")
                last = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": MODEL}

                async def from_cache() -> AsyncIterator[bytes]:
                    yield sse(error_chunk(last, hit))
                    yield b"data: [DONE]\n\n"
                stream = from_cache()
            else:
                print("[cache] miss")
                stream = cached_stream(req, key)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
