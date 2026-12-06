# Vapi Custom LLM server (FastAPI → NVIDIA)

Vapi sends each turn of the call here. The server forwards it to NVIDIA with
streaming on and streams the words straight back, so Aria starts speaking as
soon as the first words arrive. The order tool passes through untouched, and
any hidden "thinking" text is removed before Vapi sees it.

## Run

```bash
pip install -r requirements.txt
export NVIDIA_API_KEY=nvapi-...          # see .env.example for all settings
uvicorn main:app --host 0.0.0.0 --port 8000
```

### With Docker

```bash
cp env.example .env        # then fill in NVIDIA_API_KEY etc.
docker compose up -d --build
```

Or without Compose:

```bash
docker build -t vapi-custom-llm .
docker run -d --env-file .env -p 12456:8000 --restart unless-stopped vapi-custom-llm
```

Check it's up: open `http://your-server:8000/` (or `:12456` with Docker) → `{"ok": true, ...}`

The server must be reachable on public **HTTPS** (e.g. behind Nginx/Caddy,
or on Render / Railway / a VPS). Vapi rejects localhost, private IPs and URLs
with a query string.

## Connect to Vapi

Assistant → Model → **Custom LLM**
- **URL:** `https://your-domain` (no `/chat/completions`; Vapi adds it)
- **Model:** anything (the server always uses `LLM_MODEL`)
- If you set `VAPI_SECRET`, add the same value as the Custom LLM API key in Vapi.

Keep the system prompt, tools (order tool, end call) and first message in Vapi
as they are; this server only replaces the AI model.

## Speed tips
- Run the server close to NVIDIA's API (US/EU region), not on a slow host.
- Reasoning models are slow. For the fastest replies use a non-reasoning model
  with tool-calling support, or set `LLM_EXTRA_BODY` to switch reasoning off if
  the model supports it.
