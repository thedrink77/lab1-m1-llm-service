import { performance } from 'node:perf_hooks';

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function estimateTokens(text) {
  if (!text) return 0;
  return Math.max(1, Math.ceil(String(text).length / 4));
}

async function fetchJsonWithTimeout(url, options, timeoutMs) {
  const response = await fetch(url, {
    ...options,
    signal: AbortSignal.timeout(timeoutMs),
  });
  const rawBody = await response.text();
  let json = null;
  try {
    json = rawBody ? JSON.parse(rawBody) : null;
  } catch {
    json = null;
  }
  if (!response.ok) {
    const errMsg =
      json?.error?.message ||
      json?.message ||
      json?.detail ||
      rawBody.slice(0, 300) ||
      `HTTP ${response.status}`;
    const err = new Error(`HTTP ${response.status}: ${errMsg}`);
    err.status = response.status;
    throw err;
  }
  return json;
}

/**
 * Call Google Gemini AI Studio REST API.
 */
async function callGemini(modelCfg, prompt, systemPrompt, timeoutMs) {
  const url = `${modelCfg.baseUrl}/models/${encodeURIComponent(modelCfg.model)}:generateContent?key=${encodeURIComponent(modelCfg.apiKey)}`;
  const body = {
    ...(systemPrompt
      ? { systemInstruction: { parts: [{ text: systemPrompt }] } }
      : {}),
    contents: [{ role: 'user', parts: [{ text: prompt }] }],
    generationConfig: {
      temperature: modelCfg.temperature,
      maxOutputTokens: modelCfg.maxTokens,
      topP: modelCfg.topP,
    },
  };

  const t0 = performance.now();
  const data = await fetchJsonWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    timeoutMs
  );
  const latencyMs = performance.now() - t0;

  const candidate = data?.candidates?.[0];
  const parts = candidate?.content?.parts || [];
  const text = parts.map((p) => p.text || '').join('').trim();

  const usage = data?.usageMetadata || {};
  const inputTokens = usage.promptTokenCount ?? estimateTokens(`${systemPrompt}\n${prompt}`);
  const outputTokens = usage.candidatesTokenCount ?? estimateTokens(text);

  return {
    text,
    latencyMs,
    inputTokens,
    outputTokens,
    totalTokens: usage.totalTokenCount ?? inputTokens + outputTokens,
    finishReason: candidate?.finishReason || 'STOP',
    tokensPerSec: latencyMs > 0 ? (outputTokens / latencyMs) * 1000 : 0,
  };
}

/**
 * Call OpenAI-compatible Chat Completions API (Groq, NVIDIA NIM).
 */
async function callOpenAICompat(modelCfg, prompt, systemPrompt, timeoutMs) {
  const url = `${modelCfg.baseUrl}/chat/completions`;
  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  messages.push({ role: 'user', content: prompt });

  const body = {
    model: modelCfg.model,
    messages,
    temperature: modelCfg.temperature,
    max_tokens: modelCfg.maxTokens,
    top_p: modelCfg.topP,
  };

  const t0 = performance.now();
  const data = await fetchJsonWithTimeout(
    url,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${modelCfg.apiKey}`,
      },
      body: JSON.stringify(body),
    },
    timeoutMs
  );
  const latencyMs = performance.now() - t0;

  const choice = data?.choices?.[0];
  const text = (choice?.message?.content || '').trim();
  const usage = data?.usage || {};
  const inputTokens = usage.prompt_tokens ?? estimateTokens(`${systemPrompt}\n${prompt}`);
  const outputTokens = usage.completion_tokens ?? estimateTokens(text);

  return {
    text,
    latencyMs,
    inputTokens,
    outputTokens,
    totalTokens: usage.total_tokens ?? inputTokens + outputTokens,
    finishReason: choice?.finish_reason || 'stop',
    tokensPerSec: latencyMs > 0 ? (outputTokens / latencyMs) * 1000 : 0,
  };
}

/**
 * Call local Ollama /api/chat endpoint.
 */
async function callOllama(modelCfg, prompt, systemPrompt, timeoutMs) {
  const url = `${modelCfg.baseUrl}/api/chat`;
  const messages = [];
  if (systemPrompt) messages.push({ role: 'system', content: systemPrompt });
  messages.push({ role: 'user', content: prompt });

  const body = {
    model: modelCfg.model,
    messages,
    stream: false,
    ...(typeof modelCfg.think === 'boolean' ? { think: modelCfg.think } : {}),
    options: {
      temperature: modelCfg.temperature,
      num_predict: modelCfg.maxTokens,
      top_p: modelCfg.topP,
      num_ctx: modelCfg.numCtx || 2048,
    },
  };

  const t0 = performance.now();
  const data = await fetchJsonWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    timeoutMs
  );
  const latencyMs = performance.now() - t0;

  const text = (data?.message?.content || '').trim();
  const inputTokens = data?.prompt_eval_count ?? estimateTokens(`${systemPrompt}\n${prompt}`);
  const outputTokens = data?.eval_count ?? estimateTokens(text);
  const evalDurationSec = data?.eval_duration ? data.eval_duration / 1e9 : latencyMs / 1000;

  return {
    text,
    latencyMs,
    inputTokens,
    outputTokens,
    totalTokens: inputTokens + outputTokens,
    finishReason: data?.done_reason || 'stop',
    tokensPerSec: evalDurationSec > 0 ? outputTokens / evalDurationSec : 0,
  };
}

/**
 * Invoke a model with automatic retry on HTTP 429 rate limits.
 */
export async function invokeModel(modelCfg, prompt, systemPrompt, options = {}) {
  const { timeoutMs = 60000, maxRetries = 2 } = options;

  if (modelCfg.requiresApiKey && !modelCfg.apiKey) {
    throw new Error(`Missing API key for ${modelCfg.label} (${modelCfg.id.toUpperCase()}_API_KEY)`);
  }

  let attempt = 0;
  while (true) {
    try {
      switch (modelCfg.provider) {
        case 'gemini':
          return await callGemini(modelCfg, prompt, systemPrompt, timeoutMs);
        case 'openai_compat':
          return await callOpenAICompat(modelCfg, prompt, systemPrompt, timeoutMs);
        case 'ollama':
          return await callOllama(modelCfg, prompt, systemPrompt, timeoutMs);
        default:
          throw new Error(`Unsupported provider: ${modelCfg.provider}`);
      }
    } catch (err) {
      if ((err.status === 429 || err.status === 503) && attempt < maxRetries) {
        attempt += 1;
        await sleep(2000 * attempt);
        continue;
      }
      throw err;
    }
  }
}

/**
 * Check Ollama availability and whether the configured model is pulled locally.
 */
export async function checkOllamaHealth(modelCfg, timeoutMs = 5000) {
  try {
    const data = await fetchJsonWithTimeout(`${modelCfg.baseUrl}/api/tags`, { method: 'GET' }, timeoutMs);
    const models = (data?.models || []).map((m) => m.name);
    const hasExact = models.some(
      (name) => name === modelCfg.model || name === `${modelCfg.model}:latest`
    );
    return { reachable: true, availableModels: models, modelPulled: hasExact };
  } catch (err) {
    return { reachable: false, availableModels: [], modelPulled: false, error: err.message };
  }
}

/**
 * Verify live model availability for a configured provider against its /models or /api/tags endpoint.
 */
export async function verifyModelAvailability(modelCfg, timeoutMs = 8000) {
  if (!modelCfg.enabled) {
    return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'DISABLED', detail: 'Disabled in .env' };
  }

  if (modelCfg.provider === 'ollama') {
    const health = await checkOllamaHealth(modelCfg, timeoutMs);
    if (!health.reachable) {
      return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'UNREACHABLE', detail: health.error };
    }
    return health.modelPulled
      ? { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'AVAILABLE', detail: 'Pulled locally' }
      : {
          id: modelCfg.id,
          label: modelCfg.label,
          model: modelCfg.model,
          status: 'NOT_PULLED',
          detail: `Run: ollama pull ${modelCfg.model}`,
        };
  }

  if (modelCfg.provider === 'gemini') {
    if (!modelCfg.apiKey) {
      return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'NO_API_KEY', detail: 'Set GEMINI_API_KEY in .env' };
    }
    try {
      const data = await fetchJsonWithTimeout(
        `${modelCfg.baseUrl}/models/${encodeURIComponent(modelCfg.model)}?key=${encodeURIComponent(modelCfg.apiKey)}`,
        { method: 'GET' },
        timeoutMs
      );
      return {
        id: modelCfg.id,
        label: modelCfg.label,
        model: modelCfg.model,
        status: data?.name ? 'AVAILABLE' : 'UNKNOWN',
        detail: data?.displayName || data?.name || 'Verified via Gemini API',
      };
    } catch (err) {
      return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'ERROR', detail: err.message };
    }
  }

  if (modelCfg.provider === 'openai_compat') {
    const headers = modelCfg.apiKey ? { Authorization: `Bearer ${modelCfg.apiKey}` } : {};
    try {
      const data = await fetchJsonWithTimeout(`${modelCfg.baseUrl}/models`, { method: 'GET', headers }, timeoutMs);
      const ids = (data?.data || []).map((m) => m.id);
      const found = ids.includes(modelCfg.model);
      if (!modelCfg.apiKey) {
        return {
          id: modelCfg.id,
          label: modelCfg.label,
          model: modelCfg.model,
          status: found ? 'CATALOG_OK_NO_KEY' : 'NOT_IN_CATALOG',
          detail: found ? `In public catalog (${ids.length} models), API key missing` : `Not in public catalog (${ids.length} models)`,
        };
      }
      return {
        id: modelCfg.id,
        label: modelCfg.label,
        model: modelCfg.model,
        status: found ? 'AVAILABLE' : 'NOT_FOUND',
        detail: found ? `Verified in /v1/models (${ids.length} total)` : `Model ID missing from /v1/models (${ids.length} listed)`,
      };
    } catch (err) {
      if (!modelCfg.apiKey) {
        return {
          id: modelCfg.id,
          label: modelCfg.label,
          model: modelCfg.model,
          status: 'NO_API_KEY',
          detail: `Set ${modelCfg.id.toUpperCase()}_API_KEY in .env`,
        };
      }
      return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'ERROR', detail: err.message };
    }
  }

  return { id: modelCfg.id, label: modelCfg.label, model: modelCfg.model, status: 'UNKNOWN', detail: 'Unsupported provider' };
}
