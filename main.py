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
import os
import time
import uuid
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import utils.transport
import utils.session
# ---------------------------------------------------------------- settings
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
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
# Backup request: if the model has not started answering after HEDGE_AFTER seconds (or it
# fails), send the same turn again to HEDGE_MODEL and use whichever answers first.
# The backup is a DIFFERENT model on purpose: when NVIDIA's main model is busy, a second
# request to the same model waits in the same queue. step-5-preview scored 21/21 in tests.
# HEDGE_AFTER=0 turns it off.
HEDGE_AFTER = float(os.getenv("HEDGE_AFTER", "1.5"))
HEDGE_MODEL = os.getenv("HEDGE_MODEL", "") or "stepfun-ai/step-5-preview"
# Ping NVIDIA every few seconds so the connection is already open when the caller speaks
# (a fresh TLS connection adds 100-300 ms to the turn). 0 turns it off.
KEEP_WARM_SECONDS = float(os.getenv("KEEP_WARM_SECONDS", "20"))

app = FastAPI(title="Vapi Custom LLM - Mizzoni's Aria")
client: Optional[httpx.AsyncClient] = None
warm_task: Optional[asyncio.Task] = None


def auth_headers() -> dict:
    return {"Authorization": f"Bearer {NVIDIA_API_KEY}"} if NVIDIA_API_KEY else {}


async def keep_warm() -> None:
    while True:
        try:
            await client.get(f"{NVIDIA_BASE_URL}/models", headers=auth_headers())
        except Exception as e:
            print(f"[keep-warm] {e!r}")
        await asyncio.sleep(KEEP_WARM_SECONDS)


@app.on_event("startup")
async def startup() -> None:
    global client, warm_task
    # One shared client keeps the connection to NVIDIA open between turns (faster).
    # httpx closes idle connections after 5 s by default; turns are further apart than that.
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=5.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100,
                            keepalive_expiry=max(60.0, KEEP_WARM_SECONDS * 3)),
        http2=False,
    )
    if KEEP_WARM_SECONDS > 0:
        warm_task = asyncio.create_task(keep_warm())
    print(f"[startup] model={MODEL} | backup={HEDGE_MODEL} after {HEDGE_AFTER}s"
          f"{' (off)' if HEDGE_AFTER <= 0 else ''} | thinking={'off' if DISABLE_THINKING else 'on'}"
          f" | max_tokens={DEFAULT_MAX_TOKENS} | keep-warm every {KEEP_WARM_SECONDS}s")


@app.on_event("shutdown")
async def shutdown() -> None:
    if warm_task:
        warm_task.cancel()
    if client:
        await client.aclose()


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
    """Send the turn to the model. If it hasn't started answering within HEDGE_AFTER
    seconds, or it fails, send a backup request too and stream whichever answers first."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    tasks: list = []
    bufs: list = []
    alive: set = set()
    END = object()

    async def pump(idx: int, r: dict) -> None:
        try:
            async for b in _stream_from_nvidia(r):
                await q.put((idx, b))
            await q.put((idx, END))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await q.put((idx, e))

    models: list = []

    def launch(model: str) -> None:
        idx = len(tasks)
        models.append(model)
        bufs.append([])
        alive.add(idx)
        tasks.append(asyncio.create_task(pump(idx, {**req, "model": model})))

    last = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": MODEL}
    t0 = loop.time()
    launch(MODEL)
    hedged = HEDGE_AFTER <= 0
    winner = None
    finished = False
    turn = f"msgs={len(req.get('messages', []))}"
    try:
        while winner is None and (alive or not hedged):
            if not alive:  # first try failed before the backup was sent: send it now
                launch(HEDGE_MODEL)
                hedged = True
                continue
            timeout = None if hedged else max(0.0, t0 + HEDGE_AFTER - loop.time())
            try:
                idx, item = await asyncio.wait_for(q.get(), timeout)
            except asyncio.TimeoutError:
                print(f"[hedge] no answer after {HEDGE_AFTER}s, sending backup to {HEDGE_MODEL}")
                launch(HEDGE_MODEL)
                hedged = True
                continue
            if item is END or isinstance(item, Exception):
                print(f"[turn] {models[idx]} failed: {item if item is not END else 'empty answer'}")
                alive.discard(idx)
                continue
            bufs[idx].append(item)
            if has_words(item):
                winner = idx

        if winner is None:
            print(f"[turn] {turn} | all models failed after {loop.time() - t0:.2f}s: sending fallback text")
            finished = True
            yield sse(error_chunk(last, FALLBACK_TEXT if tasks else SORRY_TEXT))
            yield b"data: [DONE]\n\n"
            return

        first = loop.time() - t0
        source = "main" if winner == 0 else "backup"
        kind = "tool call" if any(b'"tool_calls"' in b for b in bufs[winner]) else "speech"
        for i, t in enumerate(tasks):
            if i != winner:
                t.cancel()
        for b in bufs[winner]:
            yield b
        while True:
            idx, item = await q.get()
            if idx != winner:
                continue
            if item is END:
                break
            if isinstance(item, Exception):
                print(f"[turn] {models[idx]} broke mid-answer: {item!r}")
                break
            yield item
        finished = True
        print(f"[turn] model={models[winner]} ({source}) | {kind} | {turn} | first words {first:.2f}s"
              f" | done {loop.time() - t0:.2f}s")
        yield b"data: [DONE]\n\n"
    finally:
        if not finished:
            # Vapi hung up on this request, usually because the caller kept talking.
            state = f"after first words from {models[winner]}" if winner is not None else "before any words"
            print(f"[turn] {turn} | cancelled by Vapi {state} at {loop.time() - t0:.2f}s")
        for t in tasks:
            t.cancel()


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
    return StreamingResponse(
        stream_from_nvidia(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
