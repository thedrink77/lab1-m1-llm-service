function escCell(value) {
  return String(value ?? '')
    .replace(/\|/g, '\\|')
    .replace(/\r?\n+/g, ' ')
    .trim();
}

function truncate(text, maxLen = 220) {
  const clean = String(text ?? '').replace(/\r?\n+/g, ' ').trim();
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 3)}...`;
}

/**
 * Generate a comprehensive Markdown comparison report from benchmark results.
 * @param {object} reportData
 * @returns {string}
 */
export function generateMarkdownReport(reportData) {
  const { meta, questions, summaries, resultsByModel } = reportData;
  const lines = [];

  lines.push('# Free Cloud API vs Local Ollama LLM Comparison Report');
  lines.push('');
  lines.push(
    `> **Execution Mode:** \`${meta.mode}\` | **Generated:** ${meta.generatedAt} | **Questions:** ${meta.questionCount} | **Runs/Question:** ${meta.runsPerQuestion}`
  );
  lines.push('');

  if (meta.mode === 'DRY_RUN_SIMULATION') {
    lines.push(
      '> **Note:** This report was generated in `--dry-run` simulation mode to validate the pipeline. Configure API keys in `.env` and run `npm run benchmark` for live results.'
    );
    lines.push('');
  }

  // Executive highlights
  const active = summaries.filter((s) => s.completedCount > 0);
  if (active.length > 0) {
    const bestAccuracy = [...active].sort((a, b) => b.accuracyPct - a.accuracyPct || a.avgLatencyMs - b.avgLatencyMs)[0];
    const fastestLatency = [...active].sort((a, b) => a.avgLatencyMs - b.avgLatencyMs)[0];
    const highestTps = [...active].sort((a, b) => b.avgTokensPerSec - a.avgTokensPerSec)[0];

    lines.push('## Executive Highlights');
    lines.push('');
    lines.push(`- **Highest Accuracy:** ${bestAccuracy.label} (\`${bestAccuracy.modelName}\`) — **${bestAccuracy.accuracyPct}%** (${bestAccuracy.passedCount}/${bestAccuracy.totalQuestions} passed)`);
    lines.push(`- **Lowest Avg Latency:** ${fastestLatency.label} (\`${fastestLatency.modelName}\`) — **${fastestLatency.avgLatencyMs} ms** (P95: ${fastestLatency.p95LatencyMs} ms)`);
    lines.push(`- **Highest Throughput:** ${highestTps.label} (\`${highestTps.modelName}\`) — **${highestTps.avgTokensPerSec} tok/s**`);
    lines.push('');
  }

  // 1. Model & Parameter Configuration Table
  lines.push('## 1. Model & Parameter Configuration (`.env` Controls)');
  lines.push('');
  lines.push('| Provider | Model Name | Deployment | Temperature | Max Tokens | Top-P | Extra Controls | Status |');
  lines.push('| --- | --- | --- | --- | --- | --- | --- | --- |');
  for (const s of summaries) {
    const extras = [];
    if (s.parameters.numCtx) extras.push(`num_ctx=${s.parameters.numCtx}`);
    if (typeof s.parameters.think === 'boolean') extras.push(`think=${s.parameters.think}`);
    const extra = extras.length ? extras.join(', ') : 'standard';
    lines.push(
      `| ${escCell(s.label)} | \`${escCell(s.modelName)}\` | ${escCell(s.deployment)} | ${s.parameters.temperature} | ${s.parameters.maxTokens} | ${s.parameters.topP} | ${extra} | ${s.status.toUpperCase()} |`
    );
  }
  lines.push('');

  // 2. Overall Performance Comparison Table
  lines.push('## 2. Overall Performance Comparison Table');
  lines.push('');
  lines.push(
    '| Provider | Model | Passed | Score | Accuracy | Format Compliance | Avg Latency | P95 Latency | Min/Max Latency | Throughput | Tokens (In/Out) | Errors | Est. Cost |'
  );
  lines.push(
    '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |'
  );
  for (const s of summaries) {
    const latRange = s.completedCount > 0 ? `${s.minLatencyMs}/${s.maxLatencyMs} ms` : 'N/A';
    const avgLat = s.completedCount > 0 ? `${s.avgLatencyMs} ms` : 'N/A';
    const p95Lat = s.completedCount > 0 ? `${s.p95LatencyMs} ms` : 'N/A';
    const tps = s.completedCount > 0 ? `${s.avgTokensPerSec} tok/s` : 'N/A';
    lines.push(
      `| ${escCell(s.label)} | \`${escCell(s.modelName)}\` | ${s.passedCount}/${s.totalQuestions} | ${s.totalScore}/${s.maxScore} | ${s.accuracyPct}% | ${s.formatCompliancePct}% | ${avgLat} | ${p95Lat} | ${latRange} | ${tps} | ${s.totalInputTokens}/${s.totalOutputTokens} | ${s.errorCount} | ${s.estimatedCostUsd} |`
    );
  }
  lines.push('');

  // 3. Question-by-Question Comparison Matrix
  lines.push('## 3. Individual Question Comparison Table');
  lines.push('');
  const modelHeaders = summaries.map((s) => `${escCell(s.label)} (${escCell(s.modelName)})`);
  lines.push(`| ID | Category | Difficulty | ${modelHeaders.join(' | ')} |`);
  lines.push(`| --- | --- | --- | ${summaries.map(() => '---').join(' | ')} |`);

  for (const q of questions) {
    const cells = summaries.map((s) => {
      const res = (resultsByModel[s.modelId] || []).find((r) => r.questionId === q.id);
      if (!res) return 'SKIPPED';
      if (res.status !== 'ok') return `ERR (0/${q.maxScore})`;
      const badge = res.evaluation.passed ? 'PASS' : 'FAIL';
      return `${badge} ${res.evaluation.score}/${q.maxScore} (${res.latencyMs}ms, ${res.tokensPerSec} t/s)`;
    });
    lines.push(`| ${q.id} | ${escCell(q.category)} | ${q.difficulty} | ${cells.join(' | ')} |`);
  }
  lines.push('');

  // 4. Detailed Per-Question Breakdown
  lines.push('## 4. Detailed Per-Question Test Results & Diagnostics');
  lines.push('');
  for (const q of questions) {
    lines.push(`### ${q.id}: ${q.category} (${q.difficulty})`);
    lines.push('');
    lines.push(`- **Prompt:** ${escCell(q.prompt)}`);
    lines.push(`- **Expected Criteria:** \`${escCell(q.expectedSummary)}\``);
    lines.push('');
    lines.push('| Model | Result | Score | Latency | Output Tokens | Evaluation Notes | Output Excerpt |');
    lines.push('| --- | --- | --- | --- | --- | --- | --- |');
    for (const s of summaries) {
      const res = (resultsByModel[s.modelId] || []).find((r) => r.questionId === q.id);
      if (!res) continue;
      const status = res.status !== 'ok' ? 'ERROR' : res.evaluation.passed ? 'PASS' : 'FAIL';
      const excerpt = res.status !== 'ok' ? res.error : truncate(res.text, 160);
      const safeExcerpt = escCell(excerpt).replace(/`/g, "'");
      lines.push(
        `| ${escCell(s.label)} | ${status} | ${res.evaluation.score}/${q.maxScore} | ${res.latencyMs} ms | ${res.outputTokens} | ${escCell(res.evaluation.reason)} | \`${safeExcerpt}\` |`
      );
    }
    lines.push('');
  }

  return lines.join('\n');
}
