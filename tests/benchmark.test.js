import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { parseEnvContent, buildConfig } from '../src/config.js';
import { evaluateResponse } from '../src/evaluator.js';
import { runBenchmark } from '../src/runner.js';
import { generateMarkdownReport } from '../src/report-md.js';
import { markdownToHtml } from '../src/generate-pdf.js';

const questions = JSON.parse(
  fs.readFileSync(path.resolve(process.cwd(), 'questions.json'), 'utf8')
);

test('questions.json contains at least 10 distinct questions', () => {
  assert.ok(questions.length >= 10, `Expected >=10 questions, got ${questions.length}`);
  const ids = new Set(questions.map((q) => q.id));
  assert.equal(ids.size, questions.length, 'Question IDs must be unique');
});

test('parseEnvContent and buildConfig handle per-model .env overrides', () => {
  const parsed = parseEnvContent(`
    # comment
    DEFAULT_TEMPERATURE=0.5
    GEMINI_MODEL="gemini-2.5-flash"
    GROQ_TEMPERATURE=0.1
    OLLAMA_MODEL='llama3.2:1b'
  `);
  const cfg = buildConfig(parsed, process.cwd());
  const gemini = cfg.models.find((m) => m.id === 'gemini');
  const groq = cfg.models.find((m) => m.id === 'groq');
  const ollama = cfg.models.find((m) => m.id === 'ollama');

  assert.equal(gemini.model, 'gemini-2.5-flash');
  assert.equal(gemini.temperature, 0.5);
  assert.equal(groq.temperature, 0.1);
  assert.equal(ollama.model, 'llama3.2:1b');
});

test('evaluator accurately grades code execution (Q04), JSON (Q03), negative constraints (Q08), and SemVer regex (Q11)', () => {
  const q03 = questions.find((q) => q.id === 'Q03');
  const r03 = evaluateResponse(
    q03,
    '{"customer":"Priya Nair","date":"2025-03-07","amount":1450.5,"currency":"INR","paid":true}'
  );
  assert.equal(r03.passed, true);
  assert.equal(r03.score, 10);
  assert.equal(r03.formatCompliant, true);

  const q04 = questions.find((q) => q.id === 'Q04');
  const r04Pass = evaluateResponse(
    q04,
    'function chunkArray(arr, size) { if (size <= 0) throw new Error("bad"); const res = []; for (let i = 0; i < arr.length; i += size) res.push(arr.slice(i, i + size)); return res; }'
  );
  assert.equal(r04Pass.passed, true);
  assert.equal(r04Pass.score, 10);

  const r04Fail = evaluateResponse(q04, 'function chunkArray(arr, size) { return []; }');
  assert.equal(r04Fail.passed, false);

  const q08 = questions.find((q) => q.id === 'Q08');
  const r08Fail = evaluateResponse(
    q08,
    '- Connects client to server.\n- Sends request.\n- Gets JSON.'
  );
  assert.equal(r08Fail.passed, false);

  const r08Pass = evaluateResponse(
    q08,
    '- Uses HTTP verbs.\n- Identifies resources via URLs.\n- Exchanges stateless JSON payloads.'
  );
  assert.equal(r08Pass.passed, true);

  const q11 = questions.find((q) => q.id === 'Q11');
  const r11Pass = evaluateResponse(q11, '/^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)$/');
  assert.equal(r11Pass.passed, true);
});

test('dry-run benchmark produces complete summaries and Markdown/HTML tables', async () => {
  const cfg = buildConfig({}, process.cwd());
  const results = await runBenchmark(cfg, { dryRun: true });
  assert.equal(results.summaries.length, 4);
  assert.equal(results.questions.length, 12);

  const md = generateMarkdownReport(results);
  assert.match(md, /Overall Performance Comparison Table/);
  assert.match(md, /Individual Question Comparison Table/);
  assert.match(md, /Gemini AI Studio/);
  assert.match(md, /Groq Cloud/);
  assert.match(md, /NVIDIA NIM/);
  assert.match(md, /Ollama Local/);

  const html = markdownToHtml(md);
  assert.match(html, /<table>/);
  assert.match(html, /<th>Provider<\/th>/);
});
