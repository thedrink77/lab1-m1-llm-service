import fs from 'node:fs';
import path from 'node:path';
import { loadEnvFile, buildConfig } from './config.js';
import { runBenchmark } from './runner.js';
import { verifyModelAvailability } from './providers.js';
import { generateMarkdownReport } from './report-md.js';
import { generatePdfFromMarkdown } from './generate-pdf.js';

function parseArgs(argv) {
  const args = {
    dryRun: false,
    noPdf: false,
    checkOnly: false,
    onlyModels: null,
  };
  for (const arg of argv) {
    if (arg === '--dry-run') args.dryRun = true;
    else if (arg === '--no-pdf') args.noPdf = true;
    else if (arg === '--check') args.checkOnly = true;
    else if (arg.startsWith('--models=')) {
      args.onlyModels = arg
        .slice('--models='.length)
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean);
    }
  }
  return args;
}

async function main() {
  loadEnvFile();
  const config = buildConfig();
  const args = parseArgs(process.argv.slice(2));

  if (args.checkOnly) {
    console.log('=== Model Availability Check ===');
    const checks = await Promise.all(
      config.models
        .filter((m) => !args.onlyModels || args.onlyModels.includes(m.id))
        .map((m) => verifyModelAvailability(m))
    );
    console.table(checks);
    return;
  }

  console.log(`=== LLM Comparison Benchmark (${args.dryRun ? 'DRY RUN' : 'LIVE'}) ===`);
  const results = await runBenchmark(config, {
    dryRun: args.dryRun,
    onlyModels: args.onlyModels,
    onProgress: ({ model, question, stage }) => {
      if (stage === 'start') {
        process.stdout.write(`Running [${model.id}] ${question.id} (${question.category})... `);
      } else {
        process.stdout.write('done\n');
      }
    },
  });

  // Save JSON
  fs.mkdirSync(path.dirname(config.reports.jsonPath), { recursive: true });
  fs.writeFileSync(config.reports.jsonPath, JSON.stringify(results, null, 2), 'utf8');
  console.log(`Saved JSON: ${config.reports.jsonPath}`);

  // Save Markdown
  const markdown = generateMarkdownReport(results);
  fs.mkdirSync(path.dirname(config.reports.mdPath), { recursive: true });
  fs.writeFileSync(config.reports.mdPath, markdown, 'utf8');
  console.log(`Saved Markdown: ${config.reports.mdPath}`);

  // Generate PDF
  if (!args.noPdf) {
    try {
      const pdfInfo = generatePdfFromMarkdown(config.reports.mdPath, config.reports.pdfPath, {
        pdfEngine: config.reports.pdfEngine,
      });
      console.log(`Saved PDF: ${pdfInfo.pdfPath}`);
    } catch (err) {
      console.error(`PDF generation failed: ${err.message}`);
      process.exitCode = 1;
    }
  }

  console.log('\n--- Summary ---');
  console.table(
    results.summaries.map((s) => ({
      Provider: s.label,
      Model: s.modelName,
      Passed: `${s.passedCount}/${s.totalQuestions}`,
      Accuracy: `${s.accuracyPct}%`,
      AvgLatencyMs: s.avgLatencyMs,
      TokensPerSec: s.avgTokensPerSec,
      Errors: s.errorCount,
    }))
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
