# Free Cloud API vs Local Ollama LLM Benchmark

> **Legacy / separate project.** The Lab 1 M1 FastAPI service is documented in
> [`README.md`](README.md). This file documents the Node.js benchmark harness
> that already existed in the repo; `npm` commands below do not affect the
> Python service.

A zero-dependency Node.js benchmark harness that compares **free cloud API models** (Google Gemini AI Studio, Groq, NVIDIA NIM) against a **local small Ollama model** across **12 standardized questions**, stores results in JSON + Markdown comparison tables, and exports a styled **PDF report**.

## Project Structure

- `.env` / `.env.example` — All model names, API keys, endpoints, temperature, max tokens, top-p, timeouts, and output paths.
- `questions.json` — 12 standardized evaluation questions (reasoning, math, JSON extraction, JS VM code execution, bug detection, SQL, summarization with word limit, negative constraint, CSV-to-Markdown table, hallucination check, SemVer regex synthesis, concurrency explanation).
- `src/config.js` — Environment loader and per-model configuration builder.
- `src/providers.js` — API adapters for Gemini AI Studio, OpenAI-compatible endpoints (Groq, NVIDIA NIM), and local Ollama.
- `src/evaluator.js` — Automated deterministic & `node:vm` grading engine.
- `src/runner.js` — Benchmark runner, metrics aggregator, and `--dry-run` simulator.
- `src/report-md.js` — Markdown generator with configuration, overall performance, per-question matrix, and diagnostic tables.
- `src/generate-pdf.js` — Markdown-to-HTML-to-PDF renderer using headless Chrome or Edge.
- `src/cli.js` — CLI entrypoint.
- `tests/benchmark.test.js` — Automated unit & integration test suite (`node --test`).

## Setup

1. **Fill in `.env`** with your free API keys:
   - `GEMINI_API_KEY` from Google AI Studio
   - `GROQ_API_KEY` from Groq Console
   - `NVIDIA_API_KEY` from NVIDIA Build
2. **Pull a small local Ollama model** and ensure Ollama is running:
   ```powershell
   ollama serve
   ollama pull qwen3.5:0.8b
   ```
   (Other verified small models: `gemma4:e2b`, `lfm2.5-thinking:1.2b`, `qwen3.5:2b`.)

## Commands

```powershell
# Run automated unit/integration tests
npm test

# Verify configured models against live API catalogs & local Ollama
npm run check:models

# Validate end-to-end pipeline + Markdown + PDF generation without API keys
npm run benchmark:dry-run

# Run live benchmark against all enabled models and generate MD + PDF reports
npm run benchmark

# Run live benchmark for specific providers only
node src/cli.js --models=gemini,ollama

# Regenerate PDF from an existing Markdown report
npm run report:pdf
```

## Generated Outputs

- `reports/benchmark_results.json` — Raw per-question responses, token counts, latencies, and scores.
- `reports/comparison_report.md` — Full Markdown report with comparison tables.
- `reports/comparison_report.html` — Styled intermediate HTML.
- `reports/comparison_report.pdf` — Final landscape A4 PDF report ready to share.
