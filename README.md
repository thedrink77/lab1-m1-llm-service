# Lab 1 M1 + Lab 2 M2 — Resilient LLM Service and Syllabus RAG

A FastAPI backend built for two labs. **Lab 1** hides unreliable free models
behind a **Gemini → Groq → NVIDIA** fallback chain, streams answers word by
word, extracts clean data from messy text, caches repeated questions, and serves
a browser playground. **Lab 2** adds document question answering over public
syllabus PDFs: hybrid retrieval, reranking, a calibrated “I don't know” gate,
and page-level citations.

> The original Node.js benchmark harness is still in the repo and is documented
> separately in [`README.benchmark.md`](README.benchmark.md). It is not part of
> the M1/M2 service.

**Live deployment:** <https://lab1-m1-llm-service.onrender.com/>

## What was built

| Part | Endpoint | What it does |
| --- | --- | --- |
| Streaming chat | `POST /chat` | Sends the answer back as Server-Sent Events, one word at a time, like ChatGPT. |
| Structured extraction | `POST /extract` | Turns messy text such as “Rahul paid 500 rupees on 3 Dec” into `{"name":"Rahul","amount":500,"date":"2026-12-03"}`. |
| Document Q&A | `POST /answer` | Answers a syllabus question from the indexed PDFs with page citations, or returns the exact “I don't know” response when the gate is not confident. |
| Fallback router | internal | Tries Gemini first, then Groq, then NVIDIA. A missing key (provider skipped), timeout, rate limit, HTTP error, empty answer or invalid JSON moves on to the next provider. |
| Cache | internal | The same normalized question returns the saved answer instead of spending quota again. TTL and size are configurable. |
| Browser playground | `GET /` | A temporary Chat, Syllabus Q&A, and Extract UI served by the same FastAPI process, with live fallback, RAG status, citations and cache indicators. No Node build step. |

## Lab 2 — Chat with your document

`POST /answer` answers questions about the public **Sairam AI & DS Syllabus
(Regulations 2024)**. It returns page citations for every answer and refuses to
guess: when the best reranked passage is below a calibrated threshold it
returns the exact “I don't know” sentence, `found: false`, no citations, and
does not call the answer model.

### API contract

Request body — exactly `question` and `history`:

```json
{
  "question": "How many periods are allotted to it?",
  "history": [
    {
      "role": "user",
      "content": "Which module of Discrete Structures covers graphs?"
    },
    {
      "role": "assistant",
      "content": "Module 4 of Discrete Structures (24BSMA201) covers graphs."
    }
  ]
}
```

Response body — exactly `answer`, `found`, `citations`:

```json
{
  "answer": "Module 4 of Discrete Structures (24BSMA201) is allotted 12 periods.",
  "found": true,
  "citations": [
    {
      "source": "AI-DS Syllabus R2024 (digital PDF)",
      "page": 42,
      "quote": "Periods: 12."
    }
  ]
}
```

`history` accepts only `user` / `assistant` messages, at most 12 messages of
8,000 characters each. Extra request fields are rejected with `422`. A
successful response also carries `X-Provider`, `X-Cache`, `X-Latency-Ms`,
`X-Gate-Score` and `X-Retrieval-Chunks` headers.

Unanswerable example:

```json
{
  "answer": "I don't know. I could not find this in the document.",
  "found": false,
  "citations": []
}
```

PowerShell:

```powershell
$body = @{
  question = "How many credits does Discrete Structures (24BSMA201) carry?"
  history  = @()
} | ConvertTo-Json -Depth 5 -Compress

$body | curl.exe -X POST http://127.0.0.1:8000/answer `
  -H "Content-Type: application/json" `
  --data-binary "@-"
```

### Document set

Only these pages are indexed; the source PDFs are in `data/source/`.

| Source | Pages | Course / content |
| --- | --- | --- |
| Digital PDF | 3 | Semester I and II curriculum tables |
| Digital PDF | 6–8 | Communicative English (24HSEN101) |
| Digital PDF | 42–44 | Discrete Structures (24BSMA201) |
| Digital PDF | 45–47 | Physics for Information Science (24BSPH203) |
| Signed scan | 9–11 | Matrices and Calculus (24BSMA101) |

The digital and scanned page ranges do not overlap, so `[p.N]` is unambiguous.
Source URLs:

- <https://sairam.edu.in/wp-content/uploads/2026/09/Final-R-2024-V-1.1-AIDS-SYLLABUS-BOOK-22.09.2026-3.pdf>
- <https://sairam.edu.in/wp-content/uploads/2026/10/R-2024-V1.1-AI-DS-SYLLABUS-BOOK-SIGNED-COPY.pdf>

### Architecture

```text
POST /answer {question, history}
  |
  v
history? -- yes --> rewrite follow-up into a standalone query (fallback router)
  |
  v
BM25 top-20 --------+
                     +--> RRF (k=60) --> NVIDIA rerank top-5
Gemini vector top-20-+                         |
                                               v
                                   best rerank score < -2.40?
                                       | yes                 | no
                                       v                     v
                          "I don't know" (no answer call)   answer model
                                                             |
                                                             v
                                             citations from sent chunks only
```

### Parsing and chunking

The ingest step is separate from the deployed API. One unified parser
(`scripts/ingest.py`) inspects each page and picks the best tool automatically:
pages with tables go to `pdfplumber` (plus `PyMuPDF` for surrounding non-table
blocks when present), pages with fewer than 20 words route to `RapidOCR`, and
all other pages use `PyMuPDF`. Embeddings use Gemini `gemini-embedding-001`
(768 dimensions).

#### Parser comparison (three page types)

| Page type | Tool | What came out | What was wrong |
| --- | --- | --- | --- |
| Normal text (`pp. 7, 43, 46` & non-table blocks) | `PyMuPDF` *(kept)* | Clean reading order and paragraph blocks (`11,954` chars across digital pages; headers/footers excluded by bbox) | Requires table-bbox masking so embedded tables are not duplicated as flat text |
| Normal text | `pdfplumber` (`extract_text`) | Extracted `15,604` chars across digital pages including table contents | Includes running headers/footers and mixes table text inline with prose |
| Table (`p. 3` curriculum & `pp. 6, 8, 42, 44, 45, 47`) | `pdfplumber` (`find_tables`, *kept*) | Detected all **8 tables / 72 rows** (`1,672` chars on p. 3) with intact row/column mapping; kept each table as one atomic chunk (up to 277 words) | Raw cell grids contain `None`/blank spacers and abbreviated labels (`L/T/P/C P/C`, `-`), requiring row-aware formatting |
| Table | `PyMuPDF` (`get_text`) | Extracted 343 words on p. 3 and raw text on metadata/CO-PO pages | Scrambled column order (interleaved Sem I/II on p. 3; dumped all `3 / -` values before `PO1..PSO2` and `CO1..CO6` labels on p. 44); skipped on p. 3 (`pymupdf_chars: 0` in `parse_comparison.json`) |
| Scanned page (`pp. 9–11` signed copy) | `RapidOCR` *(kept)* | Extracted **157 boxes** at **0.97 mean confidence** in **17.91 s**, giving traceable text for exact citation quotes | Split row columns into separate boxes, merged some uppercase words (`VECTORDIFFERENTIATION`), misread `PERI0DS`/`lrrotational`, and flattened p. 11 CO-PO without grid lines; fixed via coordinate sorting and cleanup rules |
| Scanned page | `Gemini Vision` (`gemini-3.5-flash-lite`, cross-check) | Returned course code, credits and module titles on targeted queries (`STOP`) | Refused verbatim transcription (`finishReason: RECITATION`), so verbatim citation substrings cannot be grounded from it |
| Scanned page | `PyMuPDF` (`get_text`) | `0` words / `0` chars on pp. 9–11 | Pages are raster images with no text layer; the `< 20` words threshold triggers OCR automatically |

- **Tables:** every detected table becomes **one atomic chunk**, even when it is
  larger than the normal target (the largest table chunks are 204 and 277
  words). Tables are never split across chunks.
- **Chunks and quality check:** 120-word target, 30-word overlap, section-aware
  boundaries. Each chunk is prefixed with `[source | p.N | course > section]`.
  A quality check flags any chunk whose title is only a number or has fewer than
  3 letters as `"needs a person to check"` without hiding it (`0` flagged on
  the final **61 chunks**: 53 text, 8 table across 13 pages).
- **No runtime PDF dependencies:** the deployed service loads the committed
  `data/index/{chunks.json,vectors.npy,manifest.json}`. PyMuPDF, pdfplumber and
  RapidOCR live in `requirements-ingest.txt`.

### Retrieval, gate and citations

1. **Rewrite.** With history, the last 8 messages are rewritten into one
   standalone question. A failed rewrite falls back to the original question.
2. **Retrieve.** BM25 top-20 and Gemini cosine top-20 are fused by reciprocal
   rank fusion (`k=60`), keeping 20 candidates.
3. **Rerank.** NVIDIA `nvidia/nemotron-3.5-rerank-8b` scores the candidates on
   the full chunk text (header + body), then keeps the top 5.
4. **Gate.** The best rerank score is compared with
   `RAG_GATE_THRESHOLD=-2.40`. Below it, `/answer` returns the exact IDK string
   and no answer-model call. If reranking itself fails, a vector-similarity
   gate (`0.55`) is used instead.
5. **Cite.** Citations are created only from the five sent chunks. The model's
   excerpt markers are validated against the chunk text; unsupported markers
   fall back to the sent chunk with the strongest answer overlap. Quotes are
   exact substrings, one per page, at most three. Invented page numbers in the
   answer are removed.

### Golden set

`golden.json` has exactly 30 questions: **12 text, 6 table, 6 scan, 6
unanswerable**. Two questions (`T04`, `SC02`) include history and test pronoun
resolution. Checks use `must_contain` groups and valid `expected_pages`; see
[`REPORT.md`](REPORT.md) for the full list and per-question gate scores.

### Evaluation results

Full 30-question local run, one run per question, same answer model for both
pipelines:

| Metric | Baseline (BM25 top-5, no gate) | Improved | 
| --- | ---: | ---: |
| Retrieval hit@5 | 0.917 | **1.000** |
| Citation score | 0.750 | **1.000** |
| Citation precision | 0.600 | **1.000** |
| Answer accuracy | 0.792 | **1.000** |
| IDK accuracy | 0.167 | **1.000** |
| False IDK rate | 0.000 | 0.000 |
| Latency p50 / p95 | 572 / 766 ms | 1,736 / 3,546 ms |
| Prompt / completion tokens | 17,568 / 1,293 | 20,942 / 862 |
| Rerank tokens | 0 | 98,475 |
| Estimated answer cost | $0.002274 | $0.002439 |
| **Overall score** | **0.656** | **1.000** |

The gate range on this index is **−2.063 … −1.260** for answerable questions
and **−3.514 … −2.697** for unanswerable ones. All six unanswerable questions
returned the exact IDK string with zero completion tokens. Full details,
per-type breakdown and error analysis: [`REPORT.md`](REPORT.md).

### CI gate

[`.github/workflows/eval.yml`](.github/workflows/eval.yml) runs on every push
and pull request:

1. `python -m pytest -q`
2. `python eval.py --n 10 --min-score 0.70`
3. Upload `reports/eval_results.json` as an artifact.

The 10-question sample is deterministic and proportional: 4 text, 2 table,
2 scan, 2 unanswerable. A manual `workflow_dispatch` accepts `min_score`; using
`1.01` produces a red gate without changing code (because this index scores
`1.000`, so `0.99` still passes).

Green run (score 1.000 ≥ 0.70):

![Green GitHub Actions run](docs/ci-green.png)

Red run (same code, `min_score=1.01`):

![Red GitHub Actions run](docs/ci-red.png)

### Rebuilding and evaluating

```powershell
# Rebuild the index from the public PDFs (only needed when pages change)
pip install -r requirements-ingest.txt
python scripts/ingest.py

# Runtime and tests
pip install -r requirements-dev.txt
python -m pytest -q

# Full evaluation (needs the three provider keys)
python eval.py --n 30 --min-score 0.70

# CI-sized gate
python eval.py --n 10 --min-score 0.70
```

`reports/` is git-ignored. The index is small and committed so Render does not
need the ingest dependencies.

## Lab 1 — Resilient LLM service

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
variables. Never commit `.env`. The committed `data/index/` makes `/answer`
available immediately; run `scripts/ingest.py` only if the source pages change.

### One-command local smoke test

Leave the server running and open a second PowerShell window:

```powershell
python scripts/smoke_test.py
```

It checks `/health`, the browser UI, `/extract`, non-streaming `/chat`,
streaming `/chat`, a cache hit, and both `/answer` cases (answerable with
citations, and the IDK gate). Expected output ends with
`All smoke checks passed.`

## Browser playground (temporary)

`GET /` serves a self-contained UI from `static/`. It is intentionally part of
the backend deployment: **one Render service serves both the API and the page**,
so there is no CORS setup and no second frontend deployment to manage.

What it shows:

- Word-by-word chat streaming, with **Stop** and copy-answer controls.
- A **Syllabus Q&A** tab wired to `POST /answer` with multi-turn follow-up
  history, gate score badges, verbatim page citation cards, and IDK refusal notes.
- A styled Markdown renderer for headings, lists, code blocks and links.
- Structured extraction with name / amount / date cards and raw JSON.
- Which provider answered, cache hit/miss, latency, and any fallback attempts.
- A live fallback-chain panel and RAG index status driven by `/health`.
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
itself), cache statistics, and the Lab 2 RAG status: whether the index loaded,
chunk count, embedding/rerank models and the gate threshold.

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

Lab 1 reuses the existing `.env` keys (Gemini, Groq, NVIDIA) and these settings:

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

Lab 2 adds:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_ENABLED` | `true` | Set `false` to skip loading the index; `/answer` then returns `503`. |
| `RAG_INDEX_DIR` | `data/index` | Directory with `chunks.json`, `vectors.npy`, `manifest.json`. |
| `RAG_EMBEDDING_MODEL` | `gemini-embedding-001` | Query embedding model. |
| `RAG_EMBEDDING_DIM` | `768` | Must match the committed vectors. |
| `RAG_RERANK_MODEL` | `nvidia/nemotron-3.5-rerank-8b` | NVIDIA reranker. |
| `RAG_GATE_THRESHOLD` | `-2.40` | Best-rerank-score cutoff for the IDK gate. |
| `RAG_VECTOR_GATE_THRESHOLD` | `0.55` | Fallback gate if the reranker is unavailable. |
| `RAG_BM25_TOP_K` / `RAG_VECTOR_TOP_K` | `20` / `20` | Per-retriever candidate count. |
| `RAG_RRF_K` / `RAG_FUSED_TOP_K` | `60` / `20` | RRF constant and fused candidate count. |
| `RAG_FINAL_TOP_K` | `5` | Chunks sent to the answer model. |
| `RAG_ANSWER_MAX_TOKENS` | `700` | Answer-model cap. |
| `RAG_REWRITE_MAX_TOKENS` | `160` | Follow-up rewrite cap. |
| `RAG_MAX_HISTORY_MESSAGES` | `8` | History messages used by the rewriter. |
| `RAG_CACHE_TTL_S` / `RAG_CACHE_MAX_ENTRIES` | `3600` / `512` | Answer cache. |
| `RAG_COST_INPUT_PER_1M` / `RAG_COST_OUTPUT_PER_1M` | `0.10` / `0.40` | Cost estimate used by `eval.py`. |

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
rag/
  config.py                   Lab 2 settings and the calibrated gate threshold
  index.py                    index loader, BM25, vector search and RRF
  embeddings.py               Gemini query embeddings
  rerank.py                   NVIDIA reranker client
  rewrite.py                  follow-up -> standalone question
  pipeline.py                 /answer pipeline, gate, citation validation
  baseline.py                 BM25-only baseline used by eval.py
static/
  index.html                  temporary browser playground
  styles.css                  responsive dark UI
  app.js                      SSE chat, syllabus Q&A (/answer), extraction, health and fallback UI
  favicon.svg
data/
  source/                     public digital + signed syllabus PDFs
  index/chunks.json           61 committed chunks (text + atomic tables)
  index/vectors.npy           61 x 768 Gemini embeddings
  index/manifest.json         model names, dimensions, pages and chunk hash
  ingest/                     page map and parser comparison evidence
scripts/
  ingest.py                   parse PDFs, OCR scans, chunk, embed, write index
  measure_latency.py          fills the README latency table
  smoke_test.py               end-to-end check against a running server
tests/
  test_llm_service.py         19 Lab 1 unit/integration tests
  test_rag.py                 15 Lab 2 tests
eval.py                       baseline vs improved evaluation and CI score gate
golden.json                   30-question golden set with expected pages/checks
REPORT.md                     Lab 2 evaluation report and error analysis
.github/workflows/eval.yml    tests + 10-question RAG eval gate
docs/ci-green.png             green Actions screenshot used by this README
docs/ci-red.png               red Actions screenshot used by this README
requirements.txt              runtime (no PDF/OCR packages)
requirements-dev.txt          runtime + pytest
requirements-ingest.txt       PyMuPDF, pdfplumber, RapidOCR, numpy, httpx
Dockerfile
render.yaml                   one-service Render Blueprint (backend + UI)
README.benchmark.md           legacy Node benchmark harness documentation
```

## Tests

```powershell
python -m pytest -q
```

The tests use fake providers, so they do not spend API quota. They cover cache
hits/expiry, fallback on provider errors, invalid-JSON fallback, extraction
normalization, SSE formatting, the Lab 1 endpoints, and the Lab 2 pipeline:
BM25/RRF, follow-up rewriting, gate short-circuiting, citations from sent
chunks, page sanitization, `/answer` validation, `503` handling and `/health`.
