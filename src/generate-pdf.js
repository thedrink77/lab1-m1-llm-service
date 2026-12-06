import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { loadEnvFile, buildConfig } from './config.js';

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderInlineMarkdown(text) {
  const codeSpans = [];
  let working = String(text ?? '').replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  working = escapeHtml(working);
  working = working.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  working = working.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:]|$)/g, '$1<em>$2</em>');

  return working.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)]);
}

function splitTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells = [];
  let current = '';
  for (let i = 0; i < trimmed.length; i += 1) {
    if (trimmed[i] === '\\' && trimmed[i + 1] === '|') {
      current += '|';
      i += 1;
    } else if (trimmed[i] === '|') {
      cells.push(current.trim());
      current = '';
    } else {
      current += trimmed[i];
    }
  }
  cells.push(current.trim());
  return cells;
}

/**
 * Convert structured Markdown (headings, blockquotes, lists, code blocks, GFM tables) to HTML.
 * @param {string} markdown
 * @returns {string}
 */
export function markdownToHtml(markdown) {
  const lines = markdown.split(/\r?\n/);
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(escapeHtml(lines[i]));
        i += 1;
      }
      i += 1;
      out.push(`<pre><code>${codeLines.join('\n')}</code></pre>`);
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${renderInlineMarkdown(headingMatch[2])}</h${level}>`);
      i += 1;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('> ')) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith('> ')) {
        quoteLines.push(renderInlineMarkdown(lines[i].trim().slice(2)));
        i += 1;
      }
      out.push(`<blockquote>${quoteLines.join('<br>')}</blockquote>`);
      continue;
    }

    // GFM Table
    if (
      trimmed.startsWith('|') &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const headers = splitTableRow(lines[i]);
      i += 2; // skip header & separator
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      out.push('<div class="table-wrap"><table><thead><tr>');
      for (const h of headers) {
        out.push(`<th>${renderInlineMarkdown(h)}</th>`);
      }
      out.push('</tr></thead><tbody>');
      for (const row of rows) {
        out.push('<tr>');
        for (let c = 0; c < headers.length; c += 1) {
          const cellText = row[c] ?? '';
          const badgeClass = cellText.startsWith('PASS')
            ? ' class="badge-pass"'
            : cellText.startsWith('FAIL')
            ? ' class="badge-fail"'
            : cellText.startsWith('ERR') || cellText === 'ERROR'
            ? ' class="badge-err"'
            : '';
          out.push(`<td${badgeClass}>${renderInlineMarkdown(cellText)}</td>`);
        }
        out.push('</tr>');
      }
      out.push('</tbody></table></div>');
      continue;
    }

    // Unordered list
    if (trimmed.startsWith('- ')) {
      out.push('<ul>');
      while (i < lines.length && lines[i].trim().startsWith('- ')) {
        out.push(`<li>${renderInlineMarkdown(lines[i].trim().slice(2))}</li>`);
        i += 1;
      }
      out.push('</ul>');
      continue;
    }

    // Paragraph
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !lines[i].trim().startsWith('#') &&
      !lines[i].trim().startsWith('>') &&
      !lines[i].trim().startsWith('- ') &&
      !lines[i].trim().startsWith('|') &&
      !lines[i].trim().startsWith('```')
    ) {
      paraLines.push(renderInlineMarkdown(lines[i].trim()));
      i += 1;
    }
    out.push(`<p>${paraLines.join(' ')}</p>`);
  }

  return out.join('\n');
}

export function wrapHtmlDocument(bodyHtml, title = 'LLM Comparison Report') {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>${escapeHtml(title)}</title>
  <style>
    @page {
      size: A4 landscape;
      margin: 12mm 10mm;
    }
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      color: #1e293b;
      font-size: 10.5px;
      line-height: 1.45;
      margin: 0;
      padding: 0;
    }
    h1 {
      font-size: 20px;
      color: #0f172a;
      border-bottom: 2px solid #2563eb;
      padding-bottom: 6px;
      margin: 0 0 10px 0;
    }
    h2 {
      font-size: 14px;
      color: #1e3a8a;
      margin: 18px 0 8px 0;
      page-break-after: avoid;
    }
    h3 {
      font-size: 12px;
      color: #0f172a;
      margin: 14px 0 6px 0;
      page-break-after: avoid;
    }
    blockquote {
      margin: 8px 0 12px 0;
      padding: 8px 12px;
      background: #eff6ff;
      border-left: 4px solid #2563eb;
      border-radius: 3px;
      color: #1e3a8a;
    }
    ul { margin: 4px 0 10px 18px; padding: 0; }
    li { margin-bottom: 3px; }
    code {
      font-family: Consolas, "Courier New", monospace;
      background: #f1f5f9;
      padding: 1px 4px;
      border-radius: 3px;
      font-size: 9.5px;
    }
    pre {
      background: #0f172a;
      color: #f8fafc;
      padding: 8px 10px;
      border-radius: 4px;
      overflow-x: auto;
    }
    pre code { background: transparent; color: inherit; padding: 0; }
    .table-wrap { margin: 6px 0 14px 0; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 9.2px;
      table-layout: auto;
    }
    thead { display: table-header-group; }
    tr { page-break-inside: avoid; }
    th, td {
      border: 1px solid #cbd5e1;
      padding: 4px 6px;
      text-align: left;
      vertical-align: top;
    }
    th {
      background: #1e293b;
      color: #ffffff;
      font-weight: 600;
      white-space: normal;
      word-break: normal;
      overflow-wrap: normal;
    }
    td {
      overflow-wrap: anywhere;
    }
    td:nth-child(2),
    td:nth-child(3),
    td:nth-child(4),
    td:nth-child(5) {
      white-space: nowrap;
    }
    tbody tr:nth-child(even) { background: #f8fafc; }
    .badge-pass { color: #166534; font-weight: 600; background: #f0fdf4; }
    .badge-fail { color: #9a3412; font-weight: 600; background: #fff7ed; }
    .badge-err { color: #991b1b; font-weight: 600; background: #fef2f2; }
  </style>
</head>
<body>
${bodyHtml}
</body>
</html>`;
}

export function findBrowserBinary(preference = 'auto') {
  const candidates = {
    edge: [
      'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    ],
    chrome: [
      'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    ],
  };

  const ordered =
    preference === 'edge'
      ? [...candidates.edge, ...candidates.chrome]
      : preference === 'chrome'
      ? [...candidates.chrome, ...candidates.edge]
      : [...candidates.chrome, ...candidates.edge];

  for (const exe of ordered) {
    if (fs.existsSync(exe)) return exe;
  }
  return null;
}

/**
 * Render a Markdown file to a styled PDF report using headless Chrome/Edge.
 */
export function generatePdfFromMarkdown(mdPath, pdfPath, options = {}) {
  const { pdfEngine = 'auto', keepHtml = true } = options;
  const markdown = fs.readFileSync(mdPath, 'utf8');
  const bodyHtml = markdownToHtml(markdown);
  const fullHtml = wrapHtmlDocument(bodyHtml, 'Free API vs Local LLM Comparison Report');

  fs.mkdirSync(path.dirname(pdfPath), { recursive: true });
  const htmlPath = pdfPath.replace(/\.pdf$/i, '.html');
  fs.writeFileSync(htmlPath, fullHtml, 'utf8');

  const browser = findBrowserBinary(pdfEngine);
  if (!browser) {
    throw new Error(
      `No headless Chrome/Edge binary found for PDF generation. HTML report saved at: ${htmlPath}`
    );
  }

  const fileUrl = pathToFileURL(path.resolve(htmlPath)).href;
  execFileSync(
    browser,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--no-pdf-header-footer',
      `--print-to-pdf=${path.resolve(pdfPath)}`,
      fileUrl,
    ],
    { stdio: 'pipe', timeout: 30000 }
  );

  if (!keepHtml && fs.existsSync(htmlPath)) {
    fs.unlinkSync(htmlPath);
  }

  return { pdfPath: path.resolve(pdfPath), htmlPath: path.resolve(htmlPath), browser };
}

// Allow running directly: node src/generate-pdf.js [mdPath] [pdfPath]
const isMain = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'));
if (isMain) {
  loadEnvFile();
  const cfg = buildConfig();
  const mdPath = process.argv[2] ? path.resolve(process.argv[2]) : cfg.reports.mdPath;
  const pdfPath = process.argv[3] ? path.resolve(process.argv[3]) : cfg.reports.pdfPath;
  const result = generatePdfFromMarkdown(mdPath, pdfPath, { pdfEngine: cfg.reports.pdfEngine });
  console.log(`PDF generated: ${result.pdfPath} (via ${path.basename(result.browser)})`);
}
