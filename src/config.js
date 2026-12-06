import fs from 'node:fs';
import path from 'node:path';

/**
 * Parse a .env file into a key-value map without external dependencies.
 * Supports comments (#), empty lines, single/double quoted values, and inline values.
 * @param {string} content
 * @returns {Record<string, string>}
 */
export function parseEnvContent(content) {
  const parsed = {};
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;

    const eqIndex = line.indexOf('=');
    if (eqIndex <= 0) continue;

    const key = line.slice(0, eqIndex).trim();
    let value = line.slice(eqIndex + 1).trim();

    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    parsed[key] = value;
  }
  return parsed;
}

/**
 * Load environment variables from a .env file if it exists.
 * Existing process.env values take precedence unless override is true.
 * @param {string} envPath
 * @param {{ override?: boolean }} [options]
 * @returns {Record<string, string>}
 */
export function loadEnvFile(envPath = path.resolve(process.cwd(), '.env'), options = {}) {
  const { override = false } = options;
  if (!fs.existsSync(envPath)) return {};

  const content = fs.readFileSync(envPath, 'utf8');
  const parsed = parseEnvContent(content);
  for (const [key, value] of Object.entries(parsed)) {
    if (override || process.env[key] === undefined) {
      process.env[key] = value;
    }
  }
  return parsed;
}

function readBool(env, key, fallback) {
  const val = env[key];
  if (val === undefined || val === '') return fallback;
  return ['1', 'true', 'yes', 'on'].includes(String(val).trim().toLowerCase());
}

function readNum(env, key, fallback) {
  const val = env[key];
  if (val === undefined || val === '') return fallback;
  const num = Number(val);
  return Number.isFinite(num) ? num : fallback;
}

function readStr(env, key, fallback) {
  const val = env[key];
  return val !== undefined && val !== '' ? val : fallback;
}

/**
 * Build structured benchmark and model configurations from environment variables.
 * @param {Record<string, string | undefined>} [env]
 * @param {string} [baseDir]
 */
export function buildConfig(env = process.env, baseDir = process.cwd()) {
  const defaults = {
    temperature: readNum(env, 'DEFAULT_TEMPERATURE', 0.2),
    maxTokens: readNum(env, 'DEFAULT_MAX_TOKENS', 512),
    topP: readNum(env, 'DEFAULT_TOP_P', 0.9),
  };

  const benchmark = {
    questionsFile: path.resolve(baseDir, readStr(env, 'BENCHMARK_QUESTIONS_FILE', './questions.json')),
    runsPerQuestion: Math.max(1, Math.floor(readNum(env, 'BENCHMARK_RUNS_PER_QUESTION', 1))),
    timeoutMs: Math.max(1000, Math.floor(readNum(env, 'BENCHMARK_TIMEOUT_MS', 120000))),
    rateLimitDelayMs: Math.max(0, Math.floor(readNum(env, 'BENCHMARK_RATE_LIMIT_DELAY_MS', 1500))),
    systemPrompt: readStr(
      env,
      'BENCHMARK_SYSTEM_PROMPT',
      'You are a precise, helpful AI assistant. Follow all formatting and length constraints strictly.'
    ),
  };

  const reports = {
    jsonPath: path.resolve(baseDir, readStr(env, 'REPORT_JSON_PATH', './reports/benchmark_results.json')),
    mdPath: path.resolve(baseDir, readStr(env, 'REPORT_MD_PATH', './reports/comparison_report.md')),
    pdfPath: path.resolve(baseDir, readStr(env, 'REPORT_PDF_PATH', './reports/comparison_report.pdf')),
    pdfEngine: readStr(env, 'PDF_ENGINE', 'auto').toLowerCase(),
  };

  const models = [
    {
      id: 'gemini',
      provider: 'gemini',
      deployment: 'Cloud API (Free Tier)',
      enabled: readBool(env, 'GEMINI_ENABLED', true),
      label: readStr(env, 'GEMINI_LABEL', 'Gemini AI Studio (Free)'),
      apiKey: readStr(env, 'GEMINI_API_KEY', ''),
      model: readStr(env, 'GEMINI_MODEL', 'gemini-3.5-flash-lite'),
      baseUrl: readStr(env, 'GEMINI_BASE_URL', 'https://generativelanguage.googleapis.com/v1beta').replace(/\/+$/, ''),
      temperature: readNum(env, 'GEMINI_TEMPERATURE', defaults.temperature),
      maxTokens: Math.floor(readNum(env, 'GEMINI_MAX_TOKENS', 1024)),
      topP: readNum(env, 'GEMINI_TOP_P', defaults.topP),
      requiresApiKey: true,
    },
    {
      id: 'groq',
      provider: 'openai_compat',
      deployment: 'Cloud API (Free Tier)',
      enabled: readBool(env, 'GROQ_ENABLED', true),
      label: readStr(env, 'GROQ_LABEL', 'Groq Cloud (Free)'),
      apiKey: readStr(env, 'GROQ_API_KEY', ''),
      model: readStr(env, 'GROQ_MODEL', 'openai/gpt-oss-20b'),
      baseUrl: readStr(env, 'GROQ_BASE_URL', 'https://api.groq.com/openai/v1').replace(/\/+$/, ''),
      temperature: readNum(env, 'GROQ_TEMPERATURE', defaults.temperature),
      maxTokens: Math.floor(readNum(env, 'GROQ_MAX_TOKENS', defaults.maxTokens)),
      topP: readNum(env, 'GROQ_TOP_P', defaults.topP),
      requiresApiKey: true,
    },
    {
      id: 'nvidia',
      provider: 'openai_compat',
      deployment: 'Cloud API (Free Credits)',
      enabled: readBool(env, 'NVIDIA_ENABLED', true),
      label: readStr(env, 'NVIDIA_LABEL', 'NVIDIA NIM (Free)'),
      apiKey: readStr(env, 'NVIDIA_API_KEY', ''),
      model: readStr(env, 'NVIDIA_MODEL', 'nvidia/nemotron-3.5-lightning-30b-a3b'),
      baseUrl: readStr(env, 'NVIDIA_BASE_URL', 'https://integrate.api.nvidia.com/v1').replace(/\/+$/, ''),
      temperature: readNum(env, 'NVIDIA_TEMPERATURE', defaults.temperature),
      maxTokens: Math.floor(readNum(env, 'NVIDIA_MAX_TOKENS', defaults.maxTokens)),
      topP: readNum(env, 'NVIDIA_TOP_P', defaults.topP),
      requiresApiKey: true,
    },
    {
      id: 'ollama',
      provider: 'ollama',
      deployment: 'Local (Ollama)',
      enabled: readBool(env, 'OLLAMA_ENABLED', true),
      label: readStr(env, 'OLLAMA_LABEL', 'Ollama Local (Small)'),
      apiKey: '',
      model: readStr(env, 'OLLAMA_MODEL', 'qwen3.5:0.8b'),
      baseUrl: readStr(env, 'OLLAMA_BASE_URL', 'http://127.0.0.1:11434').replace(/\/+$/, ''),
      temperature: readNum(env, 'OLLAMA_TEMPERATURE', defaults.temperature),
      maxTokens: Math.floor(readNum(env, 'OLLAMA_MAX_TOKENS', defaults.maxTokens)),
      topP: readNum(env, 'OLLAMA_TOP_P', defaults.topP),
      numCtx: Math.floor(readNum(env, 'OLLAMA_NUM_CTX', 2048)),
      think: readBool(env, 'OLLAMA_THINK', false),
      requiresApiKey: false,
    },
  ];

  return { defaults, benchmark, reports, models };
}
