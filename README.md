# Lab 1 M1 — Resilient LLM Service

A small FastAPI backend that other programs call to ask an AI model a question.
It hides unreliable free models behind a **Gemini → Groq → NVIDIA** fallback
chain, streams answers word by word, extracts clean data from messy text, and
caches repeated questions. It also serves a temporary browser playground at `/`
so the deployed backend can be tested without a separate frontend service.

> The original Node.js benchmark harness is still in the repo and is documented
> separately in [`README.benchmark.md`](README.benchmark.md). It is not part of
> the M1 service.

**Live deployment:** <https://lab1-m1-llm-service.onrender.com/>

## What was built

| Part | Endpoint | What it does |
| --- | --- | --- |
| Streaming chat | `POST /chat` | Sends the answer back as Server-Sent Events, one word at a time, like ChatGPT. |
| Structured extraction | `POST /extract` | Turns messy text such as “Rahul paid 500 rupees on 3 Dec” into `{"name":"Rahul","amount":500,"date":"2026-12-03"}`. |
| Fallback router | internal | Tries Gemini first, then Groq, then NVIDIA. A missing key (provider skipped), timeout, rate limit, HTTP error, empty answer or invalid JSON moves on to the next provider. |
| Cache | internal | The same normalized question returns the saved answer instead of spending quota again. TTL and size are configurable. |
| Browser playground | `GET /` | A temporary chat/extract UI served by the same FastAPI process, with live fallback and cache indicators. No Node build step. |

### Request flow

```text
client
  |
  v
FastAPI  ->  TTL cache (hit: replay saved answer)
  |
  v
fallback router
  |-- Gemini AI Studio (native generateContent / streamGenerateContent)
  |-- Groq Cloud      (OpenAI-compatible /chat/completions)
  `-- NVIDIA NIM      (OpenAI-compatible /chat/completions)
  |
  v
SSE word events  ("event: token" ... "event: done")
```

Only successful, complete answers are cached. If a provider fails **before**
the first word, the router silently tries the next provider and reports the
failed attempts in the `meta` / `done` events. If a provider dies **after**
words have already been sent, the stream ends with an `error` event, because a
half-sent answer cannot be replaced safely.

## Quick start (local)

Requirements: Python 3.11+ (the Docker image uses 3.12).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in the three API keys
uvicorn main:app --reload
```

On macOS/Linux use `source .venv/bin/activate` and `cp .env.example .env`.

Open:

- Browser playground: <http://127.0.0.1:8000/>
- API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

Keys are read from `.env` (already git-ignored) or from real environment
variables. Never commit `.env`.

### One-command local smoke test

Leave the server running and open a second PowerShell window:

```powershell
python scripts/smoke_test.py
```

It checks `/health`, the browser UI, `/extract`, non-streaming `/chat`,
streaming `/chat`, and a cache hit. Expected output ends with
`All smoke checks passed.`

## Browser playground (temporary)

`GET /` serves a self-contained UI from `static/`. It is intentionally part of
the backend deployment: **one Render service serves both the API and the page**,
so there is no CORS setup and no second frontend deployment to manage.

What it shows:

- Word-by-word chat streaming, with **Stop** and copy-answer controls.
- A styled Markdown renderer for headings, lists, code blocks and links.
- Structured extraction with name / amount / date cards and raw JSON.
- Which provider answered, cache hit/miss, latency, and any fallback attempts.
- A live fallback-chain panel driven by `/health`.
- A cold-start notice for the free Render instance.
- Responsive layouts for desktop and phone widths.

The page uses relative URLs, so it works on localhost and Render without
configuration. To point a separately hosted page at this API, set
`window.API_BASE_URL` before `app.js` loads and add that origin to
`ALLOWED_ORIGINS`.

## API

### `POST /chat` — streaming, word by word

PowerShell mangles JSON quotes when JSON is passed directly with `-d`, so pipe
the JSON into `curl.exe` instead:

```powershell
$body = @{ message = "Explain concurrency in one sentence." } | ConvertTo-Json -Compress
$body | curl.exe -N -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  --data-binary "@-"
```

On macOS/Linux the equivalent is:

```bash
curl -N -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain concurrency in one sentence."}'
```

The response is `text/event-stream`:

```text
event: meta
data: {"provider": "gemini", "cached": false, "attempts": []}

event: token
data: {"token": "Concurrency "}

event: token
data: {"token": "means "}

...

event: done
data: {"provider": "gemini", "cached": false, "latency_ms": 1543, "attempts": []}
```

Ask the same question again and the `meta` and `done` events show
`"cached": true`; no provider quota is used.

For a single JSON response instead of SSE, send `"stream": false`:

```json
{
  "answer": "Concurrency means ...",
  "provider": "gemini",
  "cached": false,
  "latency_ms": 1543,
  "attempts": []
}
```

Request body:

```json
{
  "message": "Explain concurrency in one sentence.",
  "stream": true,
  "use_cache": true
}
```

### `POST /extract` — clean structured data

```powershell
$body = @{ text = "Rahul paid 500 rupees on 3 Dec" } | ConvertTo-Json -Compress
$result = Invoke-RestMethod -Uri http://127.0.0.1:8000/extract `
  -Method Post -ContentType "application/json" -Body $body
$result | ConvertTo-Json
```

```json
{
  "name": "Rahul",
  "amount": 500,
  "date": "2026-12-03",
  "payments": [
    {
      "name": "Rahul",
      "amount": 500,
      "date": "2026-12-03"
    }
  ],
  "warnings": []
}
```

`date` is normalized to ISO `YYYY-MM-DD`; when the text has no year, the
current year is used. Relative words (`today`, `yesterday`, `tomorrow`) are
resolved against the server date. An impossible date such as `30 February 2026`
is never echoed back: it becomes `null` and a message is added to `warnings`.
The same applies to vague dates such as `Diwali`, which cannot be resolved to an
exact calendar day.

`payments` contains one object per payer, so a sentence with two people returns
two entries. The top-level `name` / `amount` / `date` fields are kept for
existing clients and always mirror the first payment. Missing facts are
`null`; a valid extraction with no facts returns `200` with nulls instead of a
`502`. The response headers include `X-Provider` (which model answered) and
`X-Cache` (`HIT` or `MISS`).

### `GET /health`

Shows the fallback order, whether each provider is configured (never the key
itself), and cache statistics.

### `DELETE /cache`

Clears the in-memory cache. Useful for demos:

```powershell
curl.exe -X DELETE http://127.0.0.1:8000/cache
```

## Measured latency

Measured on **6 December 2026** from a local Windows machine, three runs per
provider, median values. Prompt: *“In one short sentence, explain what an API
is.”* Max 160 output tokens. These are direct provider timings, not Render
cold-start timings.

| Provider | Model | First token (s) | Total (s) | Successful runs |
| --- | --- | ---: | ---: | ---: |
| Gemini AI Studio (Free) | `gemini-3.5-flash-lite` | 0.68 | 0.75 | 3/3 |
| Groq Cloud (Free) | `openai/gpt-oss-20b` | 0.44 | 0.46 | 3/3 |
| NVIDIA NIM (Free) | `nvidia/nemotron-3.5-lightning-30b-a3b` | 0.37 | 0.56 | 3/3 |

Reproduce the table with:

```powershell
python scripts/measure_latency.py --runs 3
```

Raw measurements are written to `reports/latency.json` (git-ignored). Latency
varies with free-tier load; rerun the script after changing models or keys.

Notes:

- Groq and NVIDIA are reasoning models. The service turns off NVIDIA's hidden
  thinking (`NVIDIA_DISABLE_THINKING=true`) and asks Groq for low reasoning
  effort (`GROQ_REASONING_EFFORT=low`), otherwise the hidden reasoning can
  consume the whole token budget and leave no visible answer.
- The free Render instance sleeps after 15 minutes. The first request after a
  sleep can take about one minute; that cold start is not in the table above.

## Configuration

The service reuses the existing `.env` keys (Gemini, Groq, NVIDIA) and adds:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PROVIDER_ORDER` | `gemini,groq,nvidia` | Fallback order. Remove a name to drop it. |
| `SERVICE_SYSTEM_PROMPT` | concise-assistant prompt | System prompt for `/chat`. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | Per-provider timeout. |
| `CACHE_TTL_SECONDS` | `3600` | Cache lifetime; `0` disables the cache. |
| `CACHE_MAX_ENTRIES` | `512` | Maximum cached questions. |
| `CACHE_REPLAY_DELAY_MS` | `8` | Delay between words when replaying a cached answer. |
| `ALLOWED_ORIGINS` | empty | Comma-separated CORS origins for an optional separately hosted page. The bundled UI needs no CORS. |
| `GROQ_REASONING_EFFORT` | `low` | Keeps Groq reasoning short. |
| `NVIDIA_DISABLE_THINKING` | `true` | Disables Nemotron hidden reasoning. |

Provider model names, keys, base URLs, temperatures and token limits stay in
the existing `GEMINI_*`, `GROQ_*`, `NVIDIA_*` variables.

## Docker

The Dockerfile runs as a non-root user and reads `$PORT` (Render) with an 8000
fallback:

```powershell
docker build -t lab1-llm-service .
docker run --rm -p 8000:8000 --env-file .env lab1-llm-service
```

`.env` is excluded from the image by `.dockerignore`; pass it at runtime with
`--env-file`, or set environment variables in Render.

## Deploy only the backend on Render

The repository already contains [`render.yaml`](render.yaml), a one-service
Blueprint. It deploys the FastAPI backend; the temporary UI is served from the
same service, so no second frontend is required.

### Option A — Blueprint (recommended)

1. Push this folder to a GitHub repository. Do **not** commit `.env`.
2. Render Dashboard → **New** → **Blueprint** → connect the repository.
3. Render reads `render.yaml` and creates `lab1-m1-llm-service`.
   If that name is already taken, change `name` in `render.yaml` first.
4. Enter the three secrets when prompted:
   `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY`.
5. Click **Apply**. Wait for the health check at `/health` to pass.

### Option B — manual Web Service

1. Push the repo to GitHub (do **not** push `.env`).
2. Render → **New** → **Web Service** → pick the repo → **Free** instance.
3. Runtime **Python 3**, then:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Add `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY` under
   **Environment**. Add the `GEMINI_MODEL`, `GROQ_MODEL` and `NVIDIA_MODEL`
   values from `render.yaml` if you want the same models as the latency table.
5. Health check path: `/health`.
6. Deploy.

Live deployment:

- <https://lab1-m1-llm-service.onrender.com/> - playground UI
- <https://lab1-m1-llm-service.onrender.com/docs> - Swagger
- <https://lab1-m1-llm-service.onrender.com/health> - health JSON

The free instance sleeps after 15 minutes. The first request after a sleep can
take about a minute; the UI shows a cold-start notice. Render can also build
the included `Dockerfile` directly if you prefer a container.

An optional separately hosted frontend is still possible later: set
`ALLOWED_ORIGINS=https://your-app.vercel.app` and point it at the Render API.
Never put an API key in a browser page; it belongs only in Render's environment.

## Project structure

```text
main.py                       FastAPI app, routes, SSE formatting, lifespan
llm_service/
  config.py                   .env parsing and provider settings
  providers.py                Gemini / Groq / NVIDIA streaming + non-streaming
  router.py                   fallback chain, cache integration, word events
  extraction.py               extraction prompt, JSON parsing, date/amount cleanup
  cache.py                    bounded TTL cache
static/
  index.html                  temporary browser playground
  styles.css                  responsive dark UI
  app.js                      SSE chat, extraction, health and fallback UI
  favicon.svg
requirements.txt
Dockerfile
render.yaml                   one-service Render Blueprint (backend + UI)
.dockerignore
scripts/measure_latency.py    fills the README latency table
scripts/smoke_test.py         end-to-end check against a running server
tests/test_llm_service.py     12 unit/integration tests (no live API calls)
README.benchmark.md           legacy Node benchmark harness documentation
```

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests use fake providers, so they do not spend API quota. They cover cache
hits/expiry, fallback on provider errors, invalid-JSON fallback, extraction
normalization, SSE formatting, and the FastAPI endpoints.
