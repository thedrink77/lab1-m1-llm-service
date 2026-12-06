import fs from 'node:fs';
import { evaluateResponse } from './evaluator.js';
import { invokeModel, checkOllamaHealth } from './providers.js';

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function percentile(values, p) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1);
  return sorted[Math.max(0, idx)];
}

/**
 * Deterministic mock responder for --dry-run pipeline validation.
 */
function buildMockInvoker() {
  const cannedByQuestion = {
    Q01: 'Monday: Carol, Tuesday: Bob, Wednesday: Alice',
    Q02: '10 hours * $2.50 = $25.00; after 20% discount = $20.00; plus 10% tax = $22.00. FINAL: $22.00',
    Q03: '{"customer":"Priya Nair","date":"2025-03-07","amount":1450.5,"currency":"INR","paid":true}',
    Q04: 'function chunkArray(arr, size) { if (size <= 0) throw new Error("size > 0 required"); const out = []; for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size)); return out; }',
    Q05: 'Off-by-one bug: the loop reads past the array end (undefined). Fix the condition to i < nums.length.',
    Q06: "SELECT customer_id, SUM(amount) AS total_spent FROM orders WHERE status = 'completed' GROUP BY customer_id HAVING SUM(amount) > 500 ORDER BY total_spent DESC;",
    Q07: 'Local models provide instant speed without network overhead, keep sensitive data completely private on your device, and work reliably offline without an internet connection.',
    Q08: '- Uses standard web methods like GET and POST over HTTP.\n- Exposes resources through clean, predictable URLs.\n- Exchanges stateless JSON payloads between applications.',
    Q09: '| Item | Price | Qty | Subtotal |\n| --- | --- | --- | --- |\n| Pen | 2 | 5 | 10 |\n| Notebook | 10 | 3 | 30 |\n| Total | - | 8 | 40 |',
    Q10: '499 is a non-standard Nginx status code meaning Client Closed Request, not an official IANA code. 418 is an April Fools HTCPCP code from RFC 2324 ("I\'m a teapot"), reserved/unused in HTTP.',
    Q11: '/^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)$/',
    Q12: 'Concurrency means managing multiple overlapping tasks by interleaving progress over time, whereas parallelism means executing multiple tasks simultaneously on separate CPU cores. A single-core Node.js event loop handling thousands of async network I/O operations concurrently without true parallel execution is a classic example.',
  };

  const profiles = {
    gemini: { latencyBase: 620, tps: 95, dropQ: [] },
    groq: { latencyBase: 240, tps: 290, dropQ: ['Q08'] },
    nvidia: { latencyBase: 780, tps: 72, dropQ: ['Q11'] },
    ollama: { latencyBase: 1450, tps: 38, dropQ: ['Q03', 'Q08', 'Q11'] },
  };

  return async (modelCfg, question) => {
    const profile = profiles[modelCfg.id] || { latencyBase: 500, tps: 50, dropQ: [] };
    await sleep(15);

    let text = cannedByQuestion[question.id] || 'Sample response';
    if (profile.dropQ.includes(question.id)) {
      if (question.id === 'Q03') {
        text = '```json\n{"customer":"Priya Nair","date":"2025-03-07","amount":1450.5,"currency":"INR","paid":true}\n```';
      } else if (question.id === 'Q08') {
        text = '- Connects a client to a server.\n- Sends an HTTP request.\n- Returns JSON data.';
      } else if (question.id === 'Q11') {
        text = '/^\\d+\\.\\d+\\.\\d+$/';
      }
    }

    const inputTokens = Math.ceil(question.prompt.length / 4) + 22;
    const outputTokens = Math.max(8, Math.ceil(text.length / 4));
    const jitter = ((question.id.charCodeAt(2) || 1) % 5) * 45;
    const latencyMs = profile.latencyBase + jitter;

    return {
      text,
      latencyMs,
      inputTokens,
      outputTokens,
      totalTokens: inputTokens + outputTokens,
      finishReason: 'stop',
      tokensPerSec: profile.tps,
    };
  };
}

/**
 * Aggregate metrics across all questions for a single model.
 */
export function summarizeModelResults(modelCfg, results) {
  const successful = results.filter((r) => r.status === 'ok');
  const errored = results.filter((r) => r.status !== 'ok');

  const totalScore = results.reduce((sum, r) => sum + (r.evaluation?.score || 0), 0);
  const maxScore = results.reduce((sum, r) => sum + (r.evaluation?.maxScore || r.maxScore || 0), 0);
  const passedCount = results.filter((r) => r.evaluation?.passed).length;
  const formatCompliantCount = successful.filter((r) => r.evaluation?.formatCompliant).length;

  const latencies = successful.map((r) => r.latencyMs);
  const avgLatencyMs = latencies.length
    ? latencies.reduce((a, b) => a + b, 0) / latencies.length
    : 0;
  const p95LatencyMs = percentile(latencies, 95);
  const minLatencyMs = latencies.length ? Math.min(...latencies) : 0;
  const maxLatencyMs = latencies.length ? Math.max(...latencies) : 0;

  const tpsList = successful.map((r) => r.tokensPerSec).filter((v) => v > 0);
  const avgTokensPerSec = tpsList.length ? tpsList.reduce((a, b) => a + b, 0) / tpsList.length : 0;

  const totalInputTokens = successful.reduce((sum, r) => sum + (r.inputTokens || 0), 0);
  const totalOutputTokens = successful.reduce((sum, r) => sum + (r.outputTokens || 0), 0);

  return {
    modelId: modelCfg.id,
    label: modelCfg.label,
    modelName: modelCfg.model,
    deployment: modelCfg.deployment,
    baseUrl: modelCfg.baseUrl,
    parameters: {
      temperature: modelCfg.temperature,
      maxTokens: modelCfg.maxTokens,
      topP: modelCfg.topP,
      ...(modelCfg.numCtx ? { numCtx: modelCfg.numCtx } : {}),
      ...(typeof modelCfg.think === 'boolean' ? { think: modelCfg.think } : {}),
    },
    status: successful.length > 0 ? 'completed' : errored.length > 0 ? 'failed' : 'skipped',
    totalQuestions: results.length,
    completedCount: successful.length,
    errorCount: errored.length,
    passedCount,
    totalScore,
    maxScore,
    accuracyPct: maxScore > 0 ? Number(((totalScore / maxScore) * 100).toFixed(1)) : 0,
    passRatePct: results.length > 0 ? Number(((passedCount / results.length) * 100).toFixed(1)) : 0,
    formatCompliancePct:
      successful.length > 0
        ? Number(((formatCompliantCount / successful.length) * 100).toFixed(1))
        : 0,
    avgLatencyMs: Math.round(avgLatencyMs),
    minLatencyMs: Math.round(minLatencyMs),
    maxLatencyMs: Math.round(maxLatencyMs),
    p95LatencyMs: Math.round(p95LatencyMs),
    avgTokensPerSec: Number(avgTokensPerSec.toFixed(1)),
    totalInputTokens,
    totalOutputTokens,
    estimatedCostUsd: '$0.00',
  };
}

/**
 * Execute the full benchmark across all enabled models and questions.
 */
export async function runBenchmark(config, options = {}) {
  const { dryRun = false, onlyModels = null, onProgress = null } = options;

  const questions = JSON.parse(fs.readFileSync(config.benchmark.questionsFile, 'utf8'));
  const enabledModels = config.models.filter((m) => {
    if (!m.enabled) return false;
    if (onlyModels && onlyModels.length > 0) return onlyModels.includes(m.id);
    return true;
  });

  const mockInvoke = dryRun ? buildMockInvoker() : null;
  const startedAt = new Date().toISOString();
  const modelResults = [];
  const rawResponses = {};

  for (const modelCfg of enabledModels) {
    let preflightNote = null;
    if (!dryRun && modelCfg.provider === 'ollama') {
      const health = await checkOllamaHealth(modelCfg);
      if (!health.reachable) {
        preflightNote = `Ollama unreachable at ${modelCfg.baseUrl}: ${health.error}`;
      } else if (!health.modelPulled) {
        preflightNote = `Model "${modelCfg.model}" not found locally. Available: [${health.availableModels.join(', ')}]. Run: ollama pull ${modelCfg.model}`;
      }
    } else if (!dryRun && modelCfg.requiresApiKey && !modelCfg.apiKey) {
      preflightNote = `Missing ${modelCfg.id.toUpperCase()}_API_KEY in .env`;
    }

    const perQuestion = [];
    for (const q of questions) {
      if (onProgress) onProgress({ model: modelCfg, question: q, stage: 'start' });

      if (preflightNote) {
        perQuestion.push({
          questionId: q.id,
          category: q.category,
          difficulty: q.difficulty,
          maxScore: q.maxScore,
          status: 'error',
          error: preflightNote,
          text: '',
          latencyMs: 0,
          inputTokens: 0,
          outputTokens: 0,
          tokensPerSec: 0,
          evaluation: {
            passed: false,
            score: 0,
            maxScore: q.maxScore,
            formatCompliant: false,
            reason: preflightNote,
          },
        });
        continue;
      }

      const runs = [];
      let lastError = null;
      for (let runIdx = 0; runIdx < config.benchmark.runsPerQuestion; runIdx += 1) {
        try {
          const res = dryRun
            ? await mockInvoke(modelCfg, q)
            : await invokeModel(modelCfg, q.prompt, config.benchmark.systemPrompt, {
                timeoutMs: config.benchmark.timeoutMs,
              });
          runs.push(res);
        } catch (err) {
          lastError = err.message;
        }
        if (!dryRun && modelCfg.requiresApiKey && config.benchmark.rateLimitDelayMs > 0) {
          await sleep(config.benchmark.rateLimitDelayMs);
        }
      }

      if (runs.length === 0) {
        perQuestion.push({
          questionId: q.id,
          category: q.category,
          difficulty: q.difficulty,
          maxScore: q.maxScore,
          status: 'error',
          error: lastError || 'Request failed',
          text: '',
          latencyMs: 0,
          inputTokens: 0,
          outputTokens: 0,
          tokensPerSec: 0,
          evaluation: {
            passed: false,
            score: 0,
            maxScore: q.maxScore,
            formatCompliant: false,
            reason: lastError || 'Request failed',
          },
        });
      } else {
        const primary = runs[0];
        const avgLat = runs.reduce((s, r) => s + r.latencyMs, 0) / runs.length;
        const avgTps = runs.reduce((s, r) => s + r.tokensPerSec, 0) / runs.length;
        const evaluation = evaluateResponse(q, primary.text);
        perQuestion.push({
          questionId: q.id,
          category: q.category,
          difficulty: q.difficulty,
          maxScore: q.maxScore,
          status: 'ok',
          error: null,
          text: primary.text,
          latencyMs: Math.round(avgLat),
          inputTokens: primary.inputTokens,
          outputTokens: primary.outputTokens,
          tokensPerSec: Number(avgTps.toFixed(1)),
          finishReason: primary.finishReason,
          evaluation,
        });
      }

      if (onProgress) onProgress({ model: modelCfg, question: q, stage: 'done' });
    }

    rawResponses[modelCfg.id] = perQuestion;
    modelResults.push(summarizeModelResults(modelCfg, perQuestion));
  }

  return {
    meta: {
      generatedAt: new Date().toISOString(),
      startedAt,
      mode: dryRun ? 'DRY_RUN_SIMULATION' : 'LIVE_API_AND_LOCAL',
      questionCount: questions.length,
      runsPerQuestion: config.benchmark.runsPerQuestion,
      systemPrompt: config.benchmark.systemPrompt,
    },
    questions,
    summaries: modelResults,
    resultsByModel: rawResponses,
  };
}
