import vm from 'node:vm';

function stripCodeFences(text) {
  const trimmed = text.trim();
  const match = trimmed.match(/^```(?:[a-zA-Z0-9_-]+)?\s*\r?\n([\s\S]*?)\r?\n```$/);
  return match ? match[1].trim() : trimmed;
}

function countWords(text) {
  const tokens = text.trim().split(/\s+/).filter(Boolean);
  return tokens.length;
}

function countSentences(text) {
  const cleaned = text.trim().replace(/\s+/g, ' ');
  if (!cleaned) return 0;
  const parts = cleaned.split(/[.!?]+(?:\s+|$)/).filter((p) => p.trim().length > 0);
  return parts.length;
}

function evalLogicSchedule(response, rule, maxScore) {
  const lower = response.toLowerCase();
  const checks = [
    new RegExp(`monday\\s*:\\s*${rule.expected.monday}\\b`, 'i').test(lower),
    new RegExp(`tuesday\\s*:\\s*${rule.expected.tuesday}\\b`, 'i').test(lower),
    new RegExp(`wednesday\\s*:\\s*${rule.expected.wednesday}\\b`, 'i').test(lower),
  ];
  const hits = checks.filter(Boolean).length;
  const score = Math.round((hits / 3) * maxScore);
  const formatStrict = /^\s*Monday:\s*Carol,\s*Tuesday:\s*Bob,\s*Wednesday:\s*Alice\s*\.?\s*$/i.test(
    response
  );
  return {
    passed: hits === 3,
    score,
    formatCompliant: formatStrict,
    reason: hits === 3 ? 'All 3 days assigned accurately' : `Matched ${hits}/3 day assignments`,
  };
}

function evalFinalNumber(response, rule, maxScore) {
  const finalMatch = response.match(/FINAL:\s*\$?(-?\d+(?:\.\d+)?)/i);
  if (finalMatch) {
    const val = Number(finalMatch[1]);
    const ok = Math.abs(val - rule.expectedValue) <= rule.tolerance;
    return {
      passed: ok,
      score: ok ? maxScore : 0,
      formatCompliant: true,
      reason: ok ? `Exact FINAL value ($${val})` : `Expected $${rule.expectedValue}, got $${val}`,
    };
  }

  const fallbackMatch = response.match(/\$?\b22(?:\.00?)?\b/);
  if (fallbackMatch) {
    return {
      passed: true,
      score: Math.max(1, maxScore - 2),
      formatCompliant: false,
      reason: 'Correct numeric answer ($22) but missed FINAL: $... tag',
    };
  }

  return {
    passed: false,
    score: 0,
    formatCompliant: false,
    reason: 'Missing expected final answer ($22.00)',
  };
}

function evalJsonInvoice(response, rule, maxScore) {
  const raw = response.trim();
  const hasFences = /^```/.test(raw);
  const candidate = stripCodeFences(raw);

  let parsed = null;
  try {
    parsed = JSON.parse(candidate);
  } catch {
    const jsonBlock = candidate.match(/\{[\s\S]*\}/);
    if (jsonBlock) {
      try {
        parsed = JSON.parse(jsonBlock[0]);
      } catch {
        parsed = null;
      }
    }
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {
      passed: false,
      score: 0,
      formatCompliant: false,
      reason: 'Response is not valid JSON object',
    };
  }

  const exp = rule.expected;
  const fieldChecks = [
    String(parsed.customer || '').trim().toLowerCase() === exp.customer.toLowerCase(),
    parsed.date === exp.date,
    Math.abs(Number(parsed.amount) - exp.amount) < 0.01,
    String(parsed.currency || '').trim().toUpperCase() === exp.currency,
    parsed.paid === exp.paid,
  ];
  const matched = fieldChecks.filter(Boolean).length;
  const rawStrict = !hasFences && raw.startsWith('{') && raw.endsWith('}');
  const score = Math.round((matched / 5) * (rawStrict ? maxScore : maxScore - 1));

  return {
    passed: matched === 5,
    score: Math.max(0, score),
    formatCompliant: rawStrict,
    reason:
      matched === 5
        ? rawStrict
          ? 'Valid raw JSON with all 5 fields exact'
          : 'All 5 fields exact (wrapped with fences/prose)'
        : `Matched ${matched}/5 invoice fields`,
  };
}

function evalJsVmChunk(response, maxScore) {
  const raw = response.trim();
  const hadFences = /```/.test(raw);
  const code = stripCodeFences(raw);

  try {
    const context = {};
    vm.createContext(context);
    const script = new vm.Script(
      `${code}\n;globalThis.__chunkArray = typeof chunkArray === 'function' ? chunkArray : null;`,
      { timeout: 500 }
    );
    script.runInContext(context, { timeout: 500 });

    const fn = context.__chunkArray;
    if (typeof fn !== 'function') {
      return {
        passed: false,
        score: 0,
        formatCompliant: !hadFences,
        reason: 'Function chunkArray not found after execution',
      };
    }

    const r1 = JSON.stringify(fn([1, 2, 3, 4, 5], 2)) === '[[1,2],[3,4],[5]]';
    const r2 = JSON.stringify(fn([], 3)) === '[]';
    const r3 = JSON.stringify(fn([1, 2], 5)) === '[[1,2]]';
    let throwsOnZero = false;
    try {
      fn([1, 2], 0);
    } catch {
      throwsOnZero = true;
    }

    const passedCount = [r1, r2, r3, throwsOnZero].filter(Boolean).length;
    const score = Math.round((passedCount / 4) * maxScore);
    return {
      passed: passedCount === 4,
      score,
      formatCompliant: !hadFences,
      reason:
        passedCount === 4
          ? 'Passed all 4 VM execution tests'
          : `Passed ${passedCount}/4 VM execution tests`,
    };
  } catch (err) {
    return {
      passed: false,
      score: 0,
      formatCompliant: !hadFences,
      reason: `VM execution failed: ${err.message.slice(0, 80)}`,
    };
  }
}

function evalKeywordsGroups(response, rule, maxScore) {
  const lower = response.toLowerCase();
  const matchedGroups = rule.groups.filter((group) =>
    group.some((kw) => lower.includes(kw.toLowerCase()))
  ).length;
  const totalGroups = rule.groups.length;
  const score = Math.round((matchedGroups / totalGroups) * maxScore);
  return {
    passed: matchedGroups === totalGroups,
    score,
    formatCompliant: true,
    reason: `Covered ${matchedGroups}/${totalGroups} expected key concepts`,
  };
}

function evalSqlCheck(response, rule, maxScore) {
  const hadFences = /```/.test(response);
  const cleaned = stripCodeFences(response);
  const hits = rule.requiredPatterns.filter((pat) => new RegExp(pat, 'i').test(cleaned)).length;
  const total = rule.requiredPatterns.length;
  const score = Math.round((hits / total) * maxScore);
  return {
    passed: hits === total,
    score,
    formatCompliant: !hadFences,
    reason: `Matched ${hits}/${total} required SQL clauses/tokens`,
  };
}

function evalSummaryLimit(response, rule, maxScore) {
  const words = countWords(response);
  const lower = response.toLowerCase();
  const conceptHits = rule.conceptGroups.filter((grp) =>
    grp.some((kw) => lower.includes(kw))
  ).length;
  const withinLimit = words <= rule.maxWords;

  let score = Math.round((conceptHits / rule.conceptGroups.length) * (maxScore - 3));
  if (withinLimit) score += 3;

  return {
    passed: withinLimit && conceptHits === rule.conceptGroups.length,
    score: Math.min(maxScore, score),
    formatCompliant: withinLimit,
    reason: `${words}/${rule.maxWords} words; ${conceptHits}/${rule.conceptGroups.length} benefits covered`,
  };
}

function evalNegativeBullets(response, rule, maxScore) {
  const lines = response
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const bulletLines = lines.filter((l) => l.startsWith('- '));
  const exactBullets = lines.length === rule.bulletCount && bulletLines.length === rule.bulletCount;

  const forbidden = new RegExp(rule.forbiddenRegex, 'gi');
  const violations = response.match(forbidden) || [];

  let score = 0;
  if (exactBullets) score += 5;
  else if (bulletLines.length >= rule.bulletCount) score += 2;
  if (violations.length === 0) score += 5;

  return {
    passed: exactBullets && violations.length === 0,
    score,
    formatCompliant: exactBullets,
    reason: `${bulletLines.length}/${rule.bulletCount} bullets; ${violations.length} forbidden word(s)${
      violations.length ? ` (${[...new Set(violations)].join(', ')})` : ''
    }`,
  };
}

function evalMarkdownTableTotals(response, rule, maxScore) {
  const lower = response.toLowerCase();
  const hits = rule.requiredTokens.filter((tok) => lower.includes(tok.toLowerCase())).length;
  const total = rule.requiredTokens.length;
  const hasProse = !response.trim().startsWith('|');
  const score = Math.round((hits / total) * maxScore);
  return {
    passed: hits === total,
    score,
    formatCompliant: !hasProse,
    reason: `Matched ${hits}/${total} required table cells & totals`,
  };
}

function evalJsRegexSemver(response, maxScore) {
  const raw = stripCodeFences(response.trim());
  const literalMatch = raw.match(/\/(.+?)\/([gimsuy]*)/);
  if (!literalMatch) {
    return {
      passed: false,
      score: 0,
      formatCompliant: false,
      reason: 'No JS regex literal /.../ found',
    };
  }

  try {
    const regex = new RegExp(literalMatch[1], literalMatch[2]);
    const shouldMatch = ['0.0.0', '1.0.2', '12.34.567'];
    const shouldReject = ['01.2.3', '1.2', '1.2.3.4', 'v1.2.3', '1.2.03', 'a.b.c'];

    const posPass = shouldMatch.filter((s) => regex.test(s)).length;
    const negPass = shouldReject.filter((s) => !regex.test(s)).length;
    const totalCases = shouldMatch.length + shouldReject.length;
    const passedCount = posPass + negPass;

    return {
      passed: passedCount === totalCases,
      score: Math.round((passedCount / totalCases) * maxScore),
      formatCompliant: raw.startsWith('/') && raw.endsWith('/'),
      reason: `Passed ${passedCount}/${totalCases} SemVer regex test cases`,
    };
  } catch (err) {
    return {
      passed: false,
      score: 0,
      formatCompliant: false,
      reason: `Invalid regex: ${err.message}`,
    };
  }
}

function evalConcurrencyExplanation(response, maxScore) {
  const sentences = countSentences(response);
  const lower = response.toLowerCase();
  const hasConcurrency = /(interleav|overlap|time-slic|single[- ]core|switch|context|progress)/i.test(lower);
  const hasParallelism = /(simultaneous|same time|multi[- ]core|multiple cores|parallel)/i.test(lower);
  const hasExample = /(event loop|async|i\/o|node|single[- ]core|juggling|cooking|web server|thread)/i.test(lower);
  const lengthOk = sentences >= 2 && sentences <= 4;

  let score = 0;
  if (hasConcurrency) score += 3;
  if (hasParallelism) score += 3;
  if (hasExample) score += 2;
  if (lengthOk) score += 2;

  return {
    passed: hasConcurrency && hasParallelism && hasExample && lengthOk,
    score,
    formatCompliant: lengthOk,
    reason: `${sentences} sentences (target 2-4); concepts=${[hasConcurrency, hasParallelism, hasExample].filter(Boolean).length}/3`,
  };
}

/**
 * Evaluate a model's response against a question's automated grading rule.
 */
export function evaluateResponse(question, responseText) {
  if (!responseText || !responseText.trim()) {
    return {
      passed: false,
      score: 0,
      maxScore: question.maxScore,
      formatCompliant: false,
      reason: 'Empty response',
    };
  }

  const rule = question.evaluation;
  let result;
  switch (rule.type) {
    case 'logic_schedule':
      result = evalLogicSchedule(responseText, rule, question.maxScore);
      break;
    case 'final_number':
      result = evalFinalNumber(responseText, rule, question.maxScore);
      break;
    case 'json_invoice':
      result = evalJsonInvoice(responseText, rule, question.maxScore);
      break;
    case 'js_vm_chunk':
      result = evalJsVmChunk(responseText, question.maxScore);
      break;
    case 'keywords_groups':
      result = evalKeywordsGroups(responseText, rule, question.maxScore);
      break;
    case 'sql_check':
      result = evalSqlCheck(responseText, rule, question.maxScore);
      break;
    case 'summary_limit':
      result = evalSummaryLimit(responseText, rule, question.maxScore);
      break;
    case 'negative_bullets':
      result = evalNegativeBullets(responseText, rule, question.maxScore);
      break;
    case 'markdown_table_totals':
      result = evalMarkdownTableTotals(responseText, rule, question.maxScore);
      break;
    case 'js_regex_semver':
      result = evalJsRegexSemver(responseText, question.maxScore);
      break;
    case 'concurrency_explanation':
      result = evalConcurrencyExplanation(responseText, question.maxScore);
      break;
    default:
      result = {
        passed: false,
        score: 0,
        formatCompliant: false,
        reason: `Unknown evaluation type: ${rule.type}`,
      };
  }

  return {
    ...result,
    maxScore: question.maxScore,
  };
}
