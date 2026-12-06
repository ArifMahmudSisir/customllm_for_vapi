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

import json
import os
import time
import uuid
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ---------------------------------------------------------------- settings
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1500"))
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
# Print one summary per turn (what Vapi sent, what the model answered). LOG_TURNS=false to silence.
LOG_TURNS = os.getenv("LOG_TURNS", "true").lower() != "false"

app = FastAPI(title="Vapi Custom LLM - Mizzoni's Aria")
client: Optional[httpx.AsyncClient] = None


@app.on_event("startup")
async def startup() -> None:
    global client
    # One shared client keeps the connection to NVIDIA open between turns (faster).
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(TIMEOUT_SECONDS, connect=5.0),
        limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
        http2=False,
    )


@app.on_event("shutdown")
async def shutdown() -> None:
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


def build_upstream_request(body: dict) -> dict:
    req = {
        "model": MODEL,  # Vapi sends its own model name; always use ours
        "messages": body.get("messages", []),
        "temperature": body.get("temperature", DEFAULT_TEMPERATURE),
        "max_tokens": body.get("max_tokens") or DEFAULT_MAX_TOKENS,
        "stream": True,
    }
    if body.get("tools"):
        req["tools"] = body["tools"]  # keeps Aria's order tool
        if body.get("tool_choice"):
            req["tool_choice"] = body["tool_choice"]
    if DISABLE_THINKING:
        req["chat_template_kwargs"] = {"enable_thinking": False}
    req.update(EXTRA_BODY)
    return req


async def stream_from_nvidia(req: dict) -> AsyncIterator[bytes]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if NVIDIA_API_KEY:
        headers["Authorization"] = f"Bearer {NVIDIA_API_KEY}"

    think = ThinkFilter()
    reply_text, reply_tools = [], []
    sent_something = False  # did the caller get any words or a tool call?
    last = {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "created": int(time.time()), "model": MODEL}

    try:
        async with client.stream("POST", f"{NVIDIA_BASE_URL}/chat/completions",
                                 json=req, headers=headers) as resp:
            if resp.status_code != 200:
                detail = (await resp.aread()).decode(errors="replace")[:500]
                print(f"[upstream error] {resp.status_code}: {detail}")
                yield sse(error_chunk(last, "Sorry, I'm having a little trouble. Could you say that again?"))
                yield b"data: [DONE]\n\n"
                return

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
                if any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("tool_calls")
                       for c in chunk.get("choices", [])):
                    sent_something = True
                for c in chunk.get("choices", []):
                    d = c.get("delta") or {}
                    if d.get("content"):
                        reply_text.append(d["content"])
                    for tc in d.get("tool_calls") or []:
                        name = (tc.get("function") or {}).get("name")
                        if name:
                            reply_tools.append(name)
                if useful:
                    if not sent_something and any(c.get("finish_reason") for c in chunk.get("choices", [])):
                        # Model finished without saying anything: say the fallback instead of silence.
                        print("[empty answer from model] sending fallback text")
                        yield sse({**last, "object": "chat.completion.chunk",
                                   "choices": [{"index": 0, "delta": {"content": FALLBACK_TEXT}, "finish_reason": None}]})
                        sent_something = True
                    yield sse(chunk)

            tail = think.flush()
            if tail:
                sent_something = True
                yield sse({**last, "object": "chat.completion.chunk",
                           "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}]})
            if not sent_something:
                print("[empty answer from model] sending fallback text")
                yield sse(error_chunk(last, FALLBACK_TEXT))
    except httpx.HTTPError as e:
        print(f"[upstream exception] {e!r}")
        yield sse(error_chunk(last, "Sorry, I'm having a little trouble. Could you say that again?"))

    if LOG_TURNS:
        print(f"[turn] model replied: {''.join(reply_text)!r} tool_calls={reply_tools}")
    yield b"data: [DONE]\n\n"


def error_chunk(last: dict, text: str) -> dict:
    return {**last, "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def log_request(body: dict) -> None:
    msgs = body.get("messages", [])
    system = [m for m in msgs if m.get("role") == "system"]
    sys_text = " ".join(str(m.get("content") or "") for m in system)
    last_user = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), None)
    print(f"[turn] {len(msgs)} msgs, roles={[m.get('role') for m in msgs]}")
    print(f"[turn] system prompt: {len(system)} msg(s), {len(sys_text)} chars: {sys_text[:150]!r}...")
    print(f"[turn] tools={[t.get('function', {}).get('name') for t in body.get('tools') or []]} "
          f"temperature={body.get('temperature')} max_tokens={body.get('max_tokens')}")
    print(f"[turn] caller said: {last_user!r}")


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

    if LOG_TURNS:
        log_request(body)
    req = build_upstream_request(body)
    return StreamingResponse(
        stream_from_nvidia(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )