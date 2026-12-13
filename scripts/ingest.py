"""Build the Lab 2 hybrid-RAG index from the selected syllabus pages.

The script is intentionally ingest-only: PyMuPDF, pdfplumber, RapidOCR and the
Gemini embedding endpoint are not needed by the deployed API.  The generated
artifacts are small enough to commit:

    data/index/chunks.json
    data/index/vectors.npy
    data/index/manifest.json

Usage:
    pip install -r requirements-ingest.txt
    python scripts/ingest.py
    python scripts/ingest.py --no-embed   # inspect chunks only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
PAGE_MAP_PATH = BASE_DIR / "data" / "ingest" / "page_map.json"
INDEX_DIR = BASE_DIR / "data" / "index"
COMPARISON_PATH = BASE_DIR / "data" / "ingest" / "parse_comparison.json"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
TARGET_WORDS = 120
OVERLAP_WORDS = 30
SCAN_WORD_THRESHOLD = 20
QUALITY_CHECK_MARKER = "needs a person to check"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\xa0": " ",
}

_JOIN_FIXES = {
    "FUNCTIONSOFSEVERALVARIABLES": "FUNCTIONS OF SEVERAL VARIABLES",
    "VECTORDIFFERENTIATION": "VECTOR DIFFERENTIATION",
    "VECTORINTEGRATION": "VECTOR INTEGRATION",
    "MULTIPLE INTEGRALS": "MULTIPLE INTEGRALS",
    "FOURIERSERIES": "FOURIER SERIES",
    "COURSEOUTCOMES": "COURSE OUTCOMES",
    "CO-POMAPPING": "CO-PO MAPPING",
    "ONLINERESOURCES": "ONLINE RESOURCES",
    "WEBREFERENCES": "WEB REFERENCES",
    "TEXTBOOKS": "TEXT BOOKS",
    "SYLLABUSVERSION": "SYLLABUS VERSION",
    "PRE-REQUISITE": "PRE-REQUISITE",
    "ofseveral": "of several",
    "ofa": "of a",
    "tothe": "to the",
    "Parseval'stheorem": "Parseval's theorem",
    "lrrotational": "irrotational",
    "PERI0DS": "PERIODS",
    "PERIODS": "PERIODS",
}


def clean_text(value: str) -> str:
    text = value or ""
    for source, replacement in _LIGATURES.items():
        text = text.replace(source, replacement)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_ocr_line(value: str) -> str:
    text = clean_text(value)
    for source, replacement in _JOIN_FIXES.items():
        if source in text:
            text = text.replace(source, replacement)
    text = re.sub(r"^[®©|]+\s*", "", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"(?<=[A-Za-z])\s*-\s*(?=[A-Za-z])", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def title_case_heading(value: str) -> str:
    minor = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
    pieces = []
    for index, piece in enumerate(value.lower().split()):
        if index and piece in minor:
            pieces.append(piece)
        else:
            pieces.append(piece.capitalize())
    return " ".join(pieces)


def _hash_chunks(chunks: Sequence[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk["id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(chunk["text"].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Section-aware extraction (digital pages)
# ---------------------------------------------------------------------------

_MODULE_RE = re.compile(
    r"^MODUL?E?\s*[-:]?\s*(VI|V|IV|III|II|I|\d+)\s*(.*)$", re.IGNORECASE
)
_HEADING_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^OBJECTIVES?\s*:?", re.I), "Objectives"),
    (re.compile(r"^TOTAL\s*:?", re.I), "Total periods"),
    (re.compile(r"^TEXT\s*BOOKS?\s*:?", re.I), "Text books"),
    (re.compile(r"^REFERENCES?\s*:?", re.I), "References"),
    (re.compile(r"^WEB\s*REFERENCES?\s*:?", re.I), "Web references"),
    (re.compile(r"^ONLINE\s*RES\w*\s*:?", re.I), "Online resources"),
    (re.compile(r"^(COURSE\s*)?OUTCOMES?\s*:?", re.I), "Course outcomes"),
    (re.compile(r"^CO\s*-\s*PO.*MAPPING\s*:?", re.I), "CO-PO mapping"),
)


def _roman_to_int(value: str) -> int | None:
    value = value.upper()
    if value.isdigit():
        return int(value)
    numerals = {"I": 1, "V": 5, "X": 10}
    total = 0
    previous = 0
    for char in reversed(value):
        current = numerals.get(char)
        if current is None:
            return None
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    return total


def _parse_module_block(text: str) -> tuple[str, str] | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    match = _MODULE_RE.match(lines[0])
    if not match:
        return None
    number, rest = match.group(1), match.group(2).strip()
    title_parts = [rest] if rest else []
    periods: str | None = None
    content_start = len(lines)
    for index in range(1, len(lines)):
        line = lines[index]
        if re.fullmatch(r"\d{1,3}", line):
            periods = line
            content_start = index + 1
            break
        if _MODULE_RE.match(line) or any(rule.match(line) for rule, _ in _HEADING_RULES):
            content_start = index
            break
        title_parts.append(line)
    title = " ".join(title_parts)
    title = re.sub(r"\s+", " ", title).strip(" :-")
    title = title_case_heading(title) if title else ""
    number_int = _roman_to_int(number)
    label = f"Module {number_int}" if number_int else f"Module {number}"
    if title:
        label = f"{label}: {title}"
    content = " ".join(lines[content_start:])
    if periods:
        content = f"Periods: {periods}. {content}".strip()
    return label, content


def _split_heading_blocks(blocks: Sequence[str]) -> list[str]:
    """Split a paragraph block when a new heading appears inside it."""

    split: list[str] = []
    for block in blocks:
        current: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            starts_heading = bool(_MODULE_RE.match(stripped)) or any(
                rule.match(stripped) for rule, _ in _HEADING_RULES
            )
            if current and starts_heading:
                split.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            split.append("\n".join(current))
    return split


def parse_digital_sections(blocks: Sequence[str], page_title: str) -> list[dict[str, str]]:
    """Turn PyMuPDF paragraph blocks into labelled sections."""

    sections: list[dict[str, str]] = []
    current_title = page_title
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_parts
        content = " ".join(part.strip() for part in current_parts if part.strip())
        content = re.sub(r"\s+", " ", content).strip()
        if content and len(words(content)) >= 2:
            sections.append({"section": current_title, "content": content})
        current_parts = []

    for raw_block in _split_heading_blocks(blocks):
        block = clean_text(raw_block)
        if not block:
            continue
        module = _parse_module_block(block)
        if module is not None:
            flush()
            current_title, content = module
            current_parts = [content]
            continue

        first_line = block.splitlines()[0].strip()
        heading_match = next(
            (
                (rule.match(first_line), label)
                for rule, label in _HEADING_RULES
                if rule.match(first_line)
            ),
            None,
        )
        if heading_match is not None:
            match, heading = heading_match
            assert match is not None
            flush()
            current_title = heading
            remainder = [first_line[match.end() :].strip(), *block.splitlines()[1:]]
            current_parts = [" ".join(part for part in remainder if part)]
            continue

        # The opening blocks of a course page are its metadata (course code,
        # semester, L/T/P/C/CP).  Keep them together under the course title.
        if not sections and not current_parts:
            current_title = page_title
        current_parts.append(block)

    flush()
    return sections


# ---------------------------------------------------------------------------
# Digital page extraction: PyMuPDF text + pdfplumber tables
# ---------------------------------------------------------------------------


def _bbox_overlap_ratio(
    block: tuple[float, float, float, float],
    table: tuple[float, float, float, float],
) -> float:
    bx0, by0, bx1, by1 = block
    tx0, ty0, tx1, ty1 = table
    x_overlap = max(0.0, min(bx1, tx1) - max(bx0, tx0))
    y_overlap = max(0.0, min(by1, ty1) - max(by0, ty0))
    intersection = x_overlap * y_overlap
    area = max(1.0, (bx1 - bx0) * (by1 - by0))
    return intersection / area


def _cell(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _is_blank_row(row: Sequence[Any]) -> bool:
    return not any(_cell(cell) for cell in row)


def table_to_curriculum_text(rows: Sequence[Sequence[Any]], semester: str) -> str:
    lines = [f"Semester {semester} curriculum table."]
    group = ""
    total_contact = ""
    total_credits = ""
    for row in rows:
        values = [_cell(cell) for cell in row]
        if len(values) < 8 or _is_blank_row(values):
            continue
        title = values[2]
        if title.upper() in {
            "THEORY",
            "PRACTICALS",
            "VALUE ADDITIONS - I",
            "VALUE ADDITIONS - II",
            "ONLINE SUPPLEMENTARY",
            "AS RECOMMENDED BY BOS",
        }:
            group = title
            lines.append(f"{group}:")
            continue
        if not values[1] and not title:
            if values[6].isdigit() and values[7].isdigit():
                total_contact, total_credits = values[6], values[7]
            continue
        if not title or title.upper() in {"COURSE TITLE"}:
            continue
        lines.append(
            f"{values[0] or '-'}. {values[1]} - {title};"
            f" L {values[3]}, T {values[4]}, P {values[5]},"
            f" contact periods {values[6]}, credits {values[7]}."
        )
    if total_contact or total_credits:
        lines.append(
            f"Semester {semester} totals: contact periods {total_contact or '?'}, "
            f"credits {total_credits or '?'}."
        )
    return " ".join(lines)


def table_to_metadata_text(rows: Sequence[Sequence[Any]], page_title: str) -> str:
    if not rows or len(rows) < 2:
        return ""
    first = [_cell(cell) for cell in rows[0]]
    second = [_cell(cell) for cell in rows[1]]
    title = first[1] if len(first) > 1 else page_title
    values = second[2:] if len(second) > 2 else []
    labels = first[2:] if len(first) > 2 else []
    label_names = {
        "L": "lecture hours",
        "T": "tutorial hours",
        "P": "practical hours",
        "C P": "contact periods",
        "CP": "contact periods",
        "C": "credits",
    }
    parts = [
        f"{label_names.get(labels[index].upper(), labels[index] or 'value')} {value}"
        for index, value in enumerate(values)
        if value
    ]
    extra: list[str] = []
    for row in rows[2:]:
        values = [_cell(cell) for cell in row if _cell(cell)]
        if values:
            extra.append(" / ".join(values))
    return (
        f"Course metadata table for {title}. "
        + ", ".join(parts)
        + (". " + "; ".join(extra) if extra else "")
        + "."
    )


def table_to_mapping_text(rows: Sequence[Sequence[Any]], page_title: str) -> str:
    if not rows:
        return ""
    header = [_cell(cell) for cell in rows[0]]
    lines = [
        f"{page_title} CO-PO mapping table. A value of 3 means the course outcome "
        "is strongly mapped; a dash means it is not mapped."
    ]
    for row in rows[1:]:
        values = [_cell(cell) for cell in row]
        if not values or not values[0]:
            continue
        marks = [
            f"{header[index] if index < len(header) else f'C{index}'}={value}"
            for index, value in enumerate(values[1:], start=1)
            if value and value != "-"
        ]
        lines.append(f"{values[0]}: {', '.join(marks) if marks else 'no mappings'}.")
    return " ".join(lines)


def extract_digital_page(
    pdf_path: Path,
    page_no: int,
    page_title: str,
    *,
    skip_text: bool = False,
    scan_word_threshold: int = SCAN_WORD_THRESHOLD,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Return (sections, table_chunks, comparison_metrics)."""

    import fitz
    import pdfplumber

    sections: list[dict[str, str]] = []
    table_chunks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"page": page_no, "tables": 0, "table_rows": 0}

    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_no - 1]
        found_tables = page.find_tables()
        tables = [table.extract() for table in found_tables]
        table_boxes = [tuple(table.bbox) for table in found_tables]
        metrics["tables"] = len(tables)
        metrics["table_rows"] = sum(len(rows) for rows in tables)
        metrics["pdfplumber_chars"] = len(page.extract_text() or "")

        for table_index, rows in enumerate(tables):
            if not rows:
                continue
            flat = " ".join(_cell(cell) for row in rows for cell in row).upper()
            if page_no == 3:
                semester = "I" if table_index == 0 else "II"
                content = table_to_curriculum_text(rows, semester)
                section = f"Semester {semester}"
            elif "NPTEL CODE" in flat or "SDG NO" in flat:
                content = table_to_metadata_text(rows, page_title)
                section = f"{page_title} / Course metadata"
            else:
                content = table_to_mapping_text(rows, page_title)
                section = f"{page_title} / CO-PO mapping"
            if content:
                table_chunks.append(
                    {
                        "section": section,
                        "content": content,
                        "kind": "table",
                        "table_index": table_index,
                    }
                )

    if skip_text:
        metrics["pymupdf_chars"] = 0
        metrics["route"] = "table_only"
        return sections, table_chunks, metrics

    document = fitz.open(pdf_path)
    fitz_page = document[page_no - 1]
    page_height = fitz_page.rect.height
    raw_word_count = len(words(clean_text(fitz_page.get_text("text"))))
    blocks: list[str] = []
    char_count = 0
    for block in fitz_page.get_text("blocks"):
        x0, y0, x1, y1, text, *_ = block
        if y1 < 48 or y0 > page_height - 68:
            continue
        cleaned = clean_text(text)
        if not cleaned:
            continue
        if re.search(r"Recommended in Board of Studies|Syllabus\s*/?\s*AI-DS|Chairman|Board of Studies", cleaned, re.I):
            continue
        if any(_bbox_overlap_ratio((x0, y0, x1, y1), box) > 0.35 for box in table_boxes):
            continue
        blocks.append(cleaned)
        char_count += len(cleaned)
    document.close()

    non_table_words = len(words(" ".join(blocks)))
    route = classify_page_route(
        raw_word_count,
        metrics["tables"],
        non_table_words,
        scan_word_threshold=scan_word_threshold,
    )
    metrics["route"] = route
    if route == "table_only":
        metrics["pymupdf_chars"] = 0
        return [], table_chunks, metrics

    metrics["pymupdf_chars"] = char_count
    sections = parse_digital_sections(blocks, page_title)
    return sections, table_chunks, metrics


def classify_page_route(
    raw_word_count: int,
    table_count: int,
    non_table_word_count: int | None = None,
    *,
    scan_word_threshold: int = SCAN_WORD_THRESHOLD,
) -> str:
    """Pick the extraction route for one page based on tables and word count."""

    if table_count > 0:
        if non_table_word_count is not None and non_table_word_count < scan_word_threshold:
            return "table_only"
        return "table_and_text"
    if raw_word_count < scan_word_threshold:
        return "scan"
    return "text"


def parse_page(
    pdf_path: Path,
    page_no: int,
    page_title: str,
    *,
    scan_word_threshold: int = SCAN_WORD_THRESHOLD,
) -> tuple[str, list[dict[str, str]], list[dict[str, Any]], dict[str, Any]]:
    """Unified page parser: tables -> pdfplumber, <20 words -> OCR, else PyMuPDF."""

    sections, table_chunks, metrics = extract_digital_page(
        pdf_path,
        page_no,
        page_title,
        scan_word_threshold=scan_word_threshold,
    )
    route = str(metrics.get("route", "text"))
    if route == "scan":
        scan_sections, scan_metrics = extract_scan_page(pdf_path, page_no, page_title)
        scan_metrics["route"] = "scan"
        return "scan", scan_sections, [], scan_metrics
    return route, sections, table_chunks, metrics


# ---------------------------------------------------------------------------
# Scanned page extraction: RapidOCR
# ---------------------------------------------------------------------------

_SCAN_DROP_RE = re.compile(
    r"^(Syllabus.*|Recommended in Board of Studies.*|held on\.?|"
    r"Chairman|hairman|Board of Stud.*|Department of Human.*|Suy|16l|"
    r"31[/l]0sh.*|4 1|Sul|6l|\[?\s*\d\s+\d+\s*\]?|"
    r"Board o[ft] Stud.*|Dep.*of H.*)$",
    re.I,
)
_SCAN_HEADING_RE = re.compile(
    r"^(OBJECTIVES?\s*:|MODUL?E?\s*[-:]?\s*[IVX0-9]+.*|TOTAL\s*:.*|TEXT\s*BOOKS?\s*:|"
    r"REFERENCES?\s*:|WEB\s*REFERENCES?\s*:|ONLINE\s*RESOURCES?\s*:|"
    r"COURSE\s*OUTCOMES?\s*:|CO\s*-\s*PO\s*MAPPING\s*:)$",
    re.I,
)


def _group_scan_lines(lines: Sequence[str]) -> list[str]:
    """Group OCR lines into heading-led paragraphs.

    Line breaks are kept inside a block so the module parser can distinguish a
    heading, its title and the period count (RapidOCR often returns those as
    separate boxes on the same visual row).
    """

    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if _SCAN_HEADING_RE.match(line):
            if current:
                blocks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _order_ocr_lines(
    result: Sequence[tuple[Sequence[Sequence[float]], str, float]],
) -> list[tuple[str, float, float, float]]:
    """Sort OCR boxes into visual rows, left-to-right within each row."""

    entries: list[dict[str, float | str]] = []
    for box, text, confidence in result:
        ys = [float(point[1]) for point in box]
        xs = [float(point[0]) for point in box]
        entries.append(
            {
                "top": min(ys),
                "bottom": max(ys),
                "center": (min(ys) + max(ys)) / 2,
                "x": min(xs),
                "text": text,
                "confidence": float(confidence),
            }
        )
    entries.sort(key=lambda item: (float(item["center"]), float(item["x"])))

    rows: list[list[dict[str, float | str]]] = []
    for entry in entries:
        if rows and abs(float(entry["center"]) - float(rows[-1][0]["center"])) <= 18:
            rows[-1].append(entry)
        else:
            rows.append([entry])
    ordered: list[tuple[str, float, float, float]] = []
    for row in rows:
        row.sort(key=lambda item: float(item["x"]))
        for item in row:
            ordered.append(
                (
                    str(item["text"]),
                    float(item["confidence"]),
                    float(item["top"]),
                    float(item["bottom"]),
                )
            )
    return ordered


def extract_scan_page(
    pdf_path: Path,
    page_no: int,
    page_title: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    import fitz
    from rapidocr_onnxruntime import RapidOCR

    document = fitz.open(pdf_path)
    page = document[page_no - 1]
    image_path = BASE_DIR / "data" / "ingest" / f".scan-p{page_no}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(dpi=220).save(image_path)
    page_height = page.rect.height
    document.close()

    started = time.perf_counter()
    ocr = RapidOCR()
    result, _ = ocr(str(image_path))
    elapsed = time.perf_counter() - started
    image_path.unlink(missing_ok=True)

    kept: list[str] = []
    confidences: list[float] = []
    image_height = page_height * 220 / 72
    if result:
        for text, confidence, top, bottom in _order_ocr_lines(result):
            # The scan is 220 DPI, while PDF points are 72 DPI.  Drop the
            # running header and the signature block; the content footer line
            # is also removed by the regex because it overlaps the last module.
            if bottom < 0.06 * image_height or top > 0.97 * image_height:
                continue
            cleaned = clean_ocr_line(text)
            if not cleaned or _SCAN_DROP_RE.match(cleaned):
                continue
            if top > 0.88 * image_height and re.fullmatch(r"\|?\d{1,3}", cleaned):
                continue
            kept.append(cleaned)
            confidences.append(float(confidence))

    blocks = _group_scan_lines(kept)
    sections = parse_digital_sections(blocks, page_title)
    metrics = {
        "page": page_no,
        "ocr_seconds": round(elapsed, 2),
        "ocr_boxes": len(result or []),
        "ocr_kept_lines": len(kept),
        "ocr_mean_confidence": round(sum(confidences) / len(confidences), 3)
        if confidences
        else 0.0,
    }
    return sections, metrics


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_words(text: str, size: int = TARGET_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into roughly ``size``-word chunks with ``overlap`` words."""

    tokens = words(text)
    if len(tokens) <= size:
        return [" ".join(tokens)] if tokens else []
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        if end < len(tokens):
            # Prefer a sentence boundary in the last quarter of the window.
            window_start = max(start + int(size * 0.65), end - 30)
            best = -1
            for index in range(window_start, end):
                if tokens[index].endswith((".", "!", "?", ";")):
                    best = index + 1
            if best > start:
                end = best
        chunks.append(" ".join(tokens[start:end]))
        if end >= len(tokens):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _title_needs_check(title: str) -> bool:
    text = (title or "").strip()
    if not text:
        return True
    if re.fullmatch(r"[\d\s.,:/-]+", text):
        return True
    letters = sum(1 for ch in text if ch.isalpha())
    return letters < 3


def chunk_title_needs_check(section: str) -> bool:
    """Flag titles that are only numbers or have fewer than 3 letters."""

    leaf = (section or "").split(">")[-1].strip()
    if _title_needs_check(leaf):
        return True
    if ":" in leaf:
        prefix, subtitle = leaf.split(":", 1)
        if re.match(r"^\s*module\b", prefix, re.I) and _title_needs_check(subtitle):
            return True
    return False


def check_chunk_quality(chunks: Sequence[dict[str, Any]]) -> list[str]:
    """Mark suspicious chunk titles for human review without hiding them."""

    flagged_ids: list[str] = []
    for chunk in chunks:
        section = str(chunk.get("section", ""))
        if chunk_title_needs_check(section):
            chunk["quality_status"] = QUALITY_CHECK_MARKER
            flagged_ids.append(str(chunk.get("id", "")))
            logger.warning(
                "chunk %s flagged (%r): %s",
                chunk.get("id", ""),
                section,
                QUALITY_CHECK_MARKER,
            )
    return flagged_ids


def build_chunks(page_map: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    comparison: dict[str, Any] = {
        "digital_pages": [],
        "scan_pages": [],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    for document in page_map["documents"]:
        doc_id = document["id"]
        source = document["source"]
        pdf_path = BASE_DIR / document["file"]
        if not pdf_path.exists():
            raise FileNotFoundError(f"missing source PDF: {pdf_path}")

        for page_entry in document["pages"]:
            page_no = int(page_entry["page"])
            page_title = page_entry["section"]
            started = time.perf_counter()
            route, sections, table_chunks, metrics = parse_page(
                pdf_path,
                page_no,
                page_title,
            )
            if route == "scan":
                comparison["scan_pages"].append(metrics)
            else:
                comparison["digital_pages"].append(metrics)

            page_chunks: list[dict[str, Any]] = []
            for section in sections:
                # A bare "SEMESTER - I" header adds noise but no answer.
                if section["section"] == page_title and len(words(section["content"])) < 8:
                    continue
                for part in chunk_words(section["content"]):
                    page_chunks.append(
                        {
                            "section": section["section"],
                            "content": part,
                            "kind": "text",
                        }
                    )
            page_chunks.extend(table_chunks)

            for index, item in enumerate(page_chunks, start=1):
                raw_section = item["section"]
                if raw_section == page_title or raw_section.startswith(page_title):
                    section = raw_section
                else:
                    # Keep the course name on every chunk so a query such as
                    # "Module III of Matrices and Calculus" can match it.
                    section = f"{page_title} > {raw_section}"
                header = f"[{source} | p.{page_no} | {section}]"
                chunk_id = f"{doc_id}-p{page_no:03d}-{index:02d}"
                chunks.append(
                    {
                        "id": chunk_id,
                        "document_id": doc_id,
                        "source": source,
                        "page": page_no,
                        "section": section,
                        "kind": item["kind"],
                        "header": header,
                        "content": item["content"],
                        "text": f"{header}\n{item['content']}",
                        "word_count": len(words(item["content"])),
                    }
                )
            logger.info(
                "page %s p.%s -> %s chunks (%.2fs)",
                doc_id,
                page_no,
                len(page_chunks),
                time.perf_counter() - started,
            )

    flagged_ids = check_chunk_quality(chunks)
    comparison["quality_check"] = {
        "rule": "title is only a number or has fewer than 3 letters",
        "marker": QUALITY_CHECK_MARKER,
        "flagged_count": len(flagged_ids),
        "flagged_ids": flagged_ids,
    }
    comparison["chunks"] = {
        "total": len(chunks),
        "table_chunks": sum(1 for chunk in chunks if chunk["kind"] == "table"),
        "text_chunks": sum(1 for chunk in chunks if chunk["kind"] == "text"),
        "target_words": TARGET_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "max_text_words": max(
            (chunk["word_count"] for chunk in chunks if chunk["kind"] == "text"),
            default=0,
        ),
        "min_text_words": min(
            (chunk["word_count"] for chunk in chunks if chunk["kind"] == "text"),
            default=0,
        ),
    }
    comparison["digital_text"] = {
        "pymupdf_chars": sum(item.get("pymupdf_chars", 0) for item in comparison["digital_pages"]),
        "pdfplumber_chars": sum(item.get("pdfplumber_chars", 0) for item in comparison["digital_pages"]),
    }
    comparison["tables"] = {
        "pages_with_tables": sorted(
            {item["page"] for item in comparison["digital_pages"] if item.get("tables")}
        ),
        "tables_detected": sum(item.get("tables", 0) for item in comparison["digital_pages"]),
        "rows_detected": sum(item.get("table_rows", 0) for item in comparison["digital_pages"]),
    }
    scan_pages = comparison["scan_pages"]
    comparison["scans"] = {
        "pages": [item["page"] for item in scan_pages],
        "ocr_boxes": sum(item.get("ocr_boxes", 0) for item in scan_pages),
        "ocr_mean_confidence": round(
            sum(item.get("ocr_mean_confidence", 0) for item in scan_pages) / len(scan_pages), 3
        )
        if scan_pages
        else 0.0,
        "ocr_seconds": round(sum(item.get("ocr_seconds", 0) for item in scan_pages), 2),
        "vision_probe": {
            "model": "gemini-3.5-flash-lite",
            "verbatim_transcription": "RECITATION (blocked)",
            "targeted_extraction": "STOP (course code, credits and module titles returned)",
            "note": (
                "Gemini vision was useful as a cross-check but refused a verbatim "
                "transcription because the page resembles a copyrighted syllabus. "
                "RapidOCR was chosen for the index so every citation quote comes "
                "from text that can be traced back to the page."
            ),
        },
    }
    return chunks, comparison


# ---------------------------------------------------------------------------
# Embeddings and index writing
# ---------------------------------------------------------------------------


def load_env(path: Path = BASE_DIR / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def embed_texts(texts: Sequence[str], api_key: str) -> list[list[float]]:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{EMBEDDING_MODEL}:embedContent"
    )
    vectors: list[list[float]] = []
    with httpx.Client(timeout=90.0) as client:
        for index, text in enumerate(texts, start=1):
            payload = {
                "model": f"models/{EMBEDDING_MODEL}",
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": EMBEDDING_DIM,
            }
            last_error: Exception | None = None
            for attempt in range(4):
                try:
                    response = client.post(
                        url,
                        headers={
                            "x-goog-api-key": api_key,
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                    if response.status_code in {429, 500, 502, 503, 504}:
                        raise httpx.HTTPStatusError(
                            f"retryable HTTP {response.status_code}",
                            request=response.request,
                            response=response,
                        )
                    response.raise_for_status()
                    values = response.json().get("embedding", {}).get("values", [])
                    if len(values) != EMBEDDING_DIM:
                        raise ValueError(
                            f"expected {EMBEDDING_DIM} dims, got {len(values)}"
                        )
                    vectors.append(values)
                    logger.info("embedded %s/%s", index, len(texts))
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001 - retry boundary
                    last_error = exc
                    if attempt == 3:
                        break
                    time.sleep(2**attempt)
            if last_error is not None:
                raise RuntimeError(f"embedding failed for chunk {index}: {last_error}")
    return vectors


def _normalise(vectors: list[list[float]]) -> Any:
    import numpy as np

    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def write_index(
    chunks: list[dict[str, Any]],
    comparison: dict[str, Any],
    *,
    embed: bool,
) -> None:
    import numpy as np

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = INDEX_DIR / "chunks.json"
    vectors_path = INDEX_DIR / "vectors.npy"
    manifest_path = INDEX_DIR / "manifest.json"
    chunk_hash = _hash_chunks(chunks)

    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    COMPARISON_PATH.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    vectors: Any = None
    if embed:
        load_env()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set; cannot embed the index")
        reuse = False
        if vectors_path.exists() and manifest_path.exists() and not os.getenv("FORCE_EMBED"):
            try:
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                old_vectors = np.load(vectors_path)
                reuse = (
                    old_manifest.get("chunk_hash") == chunk_hash
                    and old_manifest.get("embedding_model") == EMBEDDING_MODEL
                    and old_vectors.shape == (len(chunks), EMBEDDING_DIM)
                )
            except Exception:  # noqa: BLE001 - corrupt index is rebuilt
                reuse = False
        if reuse:
            logger.info("reusing existing vectors (chunk hash unchanged)")
            vectors = np.load(vectors_path)
        else:
            logger.info("embedding %s chunks with %s", len(chunks), EMBEDDING_MODEL)
            raw = embed_texts([chunk["text"] for chunk in chunks], api_key)
            vectors = _normalise(raw)
            np.save(vectors_path, vectors)
    elif vectors_path.exists():
        vectors = np.load(vectors_path)
    else:
        vectors = np.zeros((len(chunks), EMBEDDING_DIM), dtype=np.float32)

    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "normalised": True,
        "chunk_hash": chunk_hash,
        "chunk_count": len(chunks),
        "vector_shape": list(vectors.shape),
        "sources": sorted({chunk["source"] for chunk in chunks}),
        "pages": sorted({(chunk["document_id"], chunk["page"]) for chunk in chunks}),
        "chunking": {
            "target_words": TARGET_WORDS,
            "overlap_words": OVERLAP_WORDS,
            "tables_atomic": True,
        },
        "retrieval": {
            "bm25_top_k": 20,
            "vector_top_k": 20,
            "rrf_k": 60,
            "fused_top_k": 20,
            "rerank_model": "nvidia/nemotron-3.5-rerank-8b",
            "final_top_k": 5,
        },
        "parser_comparison": "data/ingest/parse_comparison.json",
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "wrote %s chunks, vectors %s, manifest -> %s",
        len(chunks),
        list(vectors.shape),
        INDEX_DIR,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-embed", action="store_true", help="only write chunks")
    parser.add_argument("--page-map", type=Path, default=PAGE_MAP_PATH)
    args = parser.parse_args(argv)

    page_map = json.loads(args.page_map.read_text(encoding="utf-8"))
    chunks, comparison = build_chunks(page_map)
    if not chunks:
        logger.error("no chunks were produced")
        return 1
    write_index(chunks, comparison, embed=not args.no_embed)

    print(
        json.dumps(
            {
                "chunks": len(chunks),
                "table_chunks": comparison["chunks"]["table_chunks"],
                "text_chunks": comparison["chunks"]["text_chunks"],
                "pages": len({chunk["page"] for chunk in chunks}),
                "sources": sorted({chunk["source"] for chunk in chunks}),
                "index_dir": str(INDEX_DIR),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
