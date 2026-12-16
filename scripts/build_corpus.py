"""Part A, Step 1: extract text from the domain PDFs and clean it into domain_corpus/*.txt.

Pipeline (statistics are recorded after every stage):
  0. Extract   - page-by-page text from every PDF in raw_pdfs/ (pypdf)
  1. Normalise - remove running headers/page numbers, table-of-contents pages,
                 amendment footnotes, and annex pages that are blank forms
  2. Length    - drop pages with fewer than MIN_PAGE_WORDS words, then drop whole
                 documents with fewer than MIN_DOC_WORDS words left
  3. Dedup     - drop pages that repeat an earlier page (SHA-256 for exact copies,
                 Jaccard similarity of word shingles for near copies)
  4. Language  - keep only English pages (langdetect, seeded for repeatability)
  5. Tidy      - remove stray Devanagari lines left on mostly-English pages

Usage:  python scripts/build_corpus.py            (writes domain_corpus/ and docs/corpus_stats.md)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pypdf
from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0  # langdetect is randomised unless seeded

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_pdfs"
OUT_DIR = ROOT / "domain_corpus"
STATS_MD = ROOT / "docs" / "corpus_stats.md"
STATS_JSON = ROOT / "docs" / "corpus_stats.json"

MIN_PAGE_WORDS = 40      # a page with fewer words is a divider, stamp or blank form page
MIN_DOC_WORDS = 3000     # about 10 pages of regulatory text; below this too few distinct questions
SHINGLE = 8              # words per shingle for near-duplicate detection
NEAR_DUP_JACCARD = 0.80  # pages at least this similar to an earlier page are dropped

# Annex pages in these documents are instruction text and are kept; everywhere else an
# annex section is blank forms, bonds and formats and is cut from its first page onwards.
KEEP_ANNEXES = {"RBICommercialBanks-KYC"}

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
PAGE_NUM_LINE = re.compile(
    r"^(\d{1,3}|Page\s+\d+\s+of\s+\d+|पृष्ठ\s*/\s*Page\s+\d+\s*/\s*\d+)\s*$", re.I
)
FOOTNOTE_LINE = re.compile(
    r"^\d{1,3}\s*(Inserted|Substituted|Deleted|Amended|Omitted|Added|Renumbered|Re-numbered)\b"
    r"|^\d{1,3}\s+w\.e\.f\.|Amendment Directions,?\s*\d{4}.*dated"
    r"|^\s*(Inserted|Substituted|Deleted)\s+(by|vide|with effect)",
    re.I,
)
ANNEX_HEADING = re.compile(r"^Annex(ure)?\s*[-–—]?\s*([IVX]+|\d+)\b", re.I)
DOT_LEADER = re.compile(r"\.{5,}")


# ---------------------------------------------------------------- helpers
def words(text: str) -> int:
    return len(text.split())


def snapshot(docs: dict[str, list[str]]) -> dict:
    return {
        "pdfs": len(docs),
        "txt_files": sum(1 for p in docs.values() if p),
        "pages": sum(len(p) for p in docs.values()),
        "words": sum(words(t) for p in docs.values() for t in p),
    }


def extract_pdf(path: Path) -> list[str]:
    reader = pypdf.PdfReader(str(path))
    return [(p.extract_text() or "") for p in reader.pages]


# ---------------------------------------------------------------- stage 1
def normalise_page(text: str) -> str:
    keep = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if PAGE_NUM_LINE.match(s) or FOOTNOTE_LINE.search(s) or DOT_LEADER.search(s):
            continue
        keep.append(s)
    return "\n".join(keep)


def is_toc_page(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    return bool(lines) and sum(1 for l in lines if DOT_LEADER.search(l)) / len(lines) > 0.3


def find_annex_start(raw_pages: list[str]) -> int | None:
    """Index of the first body page that opens with an Annex heading (TOC pages ignored)."""
    for i, text in enumerate(raw_pages):
        if i < 3 or is_toc_page(text):
            continue
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        lines = [l for l in lines if not PAGE_NUM_LINE.match(l)]
        if lines and ANNEX_HEADING.match(lines[0]):
            return i
    return None


def normalise(raw: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict]:
    out, notes = {}, {}
    for name, pages in raw.items():
        cut = None if name in KEEP_ANNEXES else find_annex_start(pages)
        kept, toc, annex = [], 0, 0
        for i, text in enumerate(pages):
            if cut is not None and i >= cut:
                annex += 1
                continue
            if is_toc_page(text):
                toc += 1
                continue
            kept.append(normalise_page(text))
        out[name] = kept
        notes[name] = {"toc_pages_removed": toc, "annex_pages_removed": annex,
                       "annex_starts_at_page": (cut + 1) if cut is not None else None}
    return out, notes


# ---------------------------------------------------------------- stage 2
def length_filter(docs: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict]:
    out, dropped_docs, dropped_pages = {}, [], 0
    for name, pages in docs.items():
        kept = [t for t in pages if words(t) >= MIN_PAGE_WORDS]
        dropped_pages += len(pages) - len(kept)
        if sum(words(t) for t in kept) < MIN_DOC_WORDS:
            dropped_docs.append(name)
            continue
        out[name] = kept
    return out, {"pages_dropped": dropped_pages, "docs_dropped": dropped_docs}


# ---------------------------------------------------------------- stage 3
def norm_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def shingles(text: str) -> set[int]:
    w = norm_for_hash(text).split()
    return {hash(" ".join(w[i:i + SHINGLE])) for i in range(max(1, len(w) - SHINGLE + 1))}


def dedup(docs: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict]:
    seen_hash: dict[str, tuple[str, int]] = {}
    seen_sh: list[tuple[set[int], str, int]] = []
    exact = near = 0
    examples = []
    out: dict[str, list[str]] = {}
    for name, pages in docs.items():
        kept = []
        for idx, text in enumerate(pages):
            h = hashlib.sha256(norm_for_hash(text).encode()).hexdigest()
            if h in seen_hash:
                exact += 1
                examples.append(f"{name} p{idx + 1} == {seen_hash[h][0]} p{seen_hash[h][1] + 1} (exact)")
                continue
            sh = shingles(text)
            dup_of = None
            for other, oname, oidx in seen_sh:
                union = len(sh | other)
                if union and len(sh & other) / union >= NEAR_DUP_JACCARD:
                    dup_of = (oname, oidx)
                    break
            if dup_of:
                near += 1
                examples.append(f"{name} p{idx + 1} ~ {dup_of[0]} p{dup_of[1] + 1} (near)")
                continue
            seen_hash[h] = (name, idx)
            seen_sh.append((sh, name, idx))
            kept.append(text)
        out[name] = kept
    return out, {"exact_pages_removed": exact, "near_pages_removed": near, "examples": examples[:10]}


# ---------------------------------------------------------------- stage 4
def is_english(text: str) -> bool:
    try:
        top = detect_langs(text)[0]
    except Exception:
        return False
    return top.lang == "en" and top.prob >= 0.9


def language_filter(docs: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict]:
    out, per_doc = {}, {}
    for name, pages in docs.items():
        kept = [t for t in pages if is_english(t)]
        per_doc[name] = len(pages) - len(kept)
        out[name] = kept
    return out, {"pages_dropped_per_doc": per_doc}


# ---------------------------------------------------------------- stage 5
def tidy_page(text: str) -> str:
    lines = []
    for line in text.splitlines():
        dev = len(DEVANAGARI.findall(line))
        if dev and dev / max(1, len(line)) > 0.15:
            continue
        lines.append(DEVANAGARI.sub("", line).strip() if dev else line)
    return "\n".join(l for l in lines if l)


def tidy(docs: dict[str, list[str]]) -> dict[str, list[str]]:
    out = {}
    for name, pages in docs.items():
        out[name] = [t for t in (tidy_page(p) for p in pages) if words(t) >= MIN_PAGE_WORDS]
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    pdfs = sorted(Path(args.raw).glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.raw}")
    raw = {p.stem: extract_pdf(p) for p in pdfs}

    stages = [("0. Extracted (raw)", snapshot(raw), {})]
    docs, n1 = normalise(raw)
    stages.append(("1. After normalise (headers, TOC, footnotes, annex forms)", snapshot(docs), n1))
    docs, n2 = length_filter(docs)
    stages.append(("2. After length filter", snapshot(docs), n2))
    docs, n3 = dedup(docs)
    stages.append(("3. After deduplication", snapshot(docs), n3))
    docs, n4 = language_filter(docs)
    stages.append(("4. After language filter (English only)", snapshot(docs), n4))
    docs = tidy(docs)
    stages.append(("5. After tidy (stray Devanagari lines)", snapshot(docs), {}))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    per_file = {}
    for name, pages in docs.items():
        if not pages:
            continue
        body = "\n\n".join(pages) + "\n"
        (out_dir / f"{name}.txt").write_text(body, encoding="utf-8")
        per_file[name] = {"pages": len(pages), "words": words(body)}

    STATS_MD.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps({"stages": [(s, c, n) for s, c, n in stages],
                                      "files": per_file}, indent=2, ensure_ascii=False))
    lines = ["# Corpus statistics", "",
             f"Thresholds: page >= {MIN_PAGE_WORDS} words, document >= {MIN_DOC_WORDS} words, "
             f"near-duplicate Jaccard >= {NEAR_DUP_JACCARD} on {SHINGLE}-word shingles.", "",
             "| Stage | PDFs | .txt files | Pages | Words |", "|---|---|---|---|---|"]
    for label, c, _ in stages:
        lines.append(f"| {label} | {c['pdfs']} | {c['txt_files']} | {c['pages']} | {c['words']:,} |")
    lines += ["", "## Final files", "", "| File | Pages | Words |", "|---|---|---|"]
    for name, c in per_file.items():
        lines.append(f"| {name}.txt | {c['pages']} | {c['words']:,} |")
    STATS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print("\nDetails per stage:")
    for label, _, notes in stages:
        if notes:
            print(f"\n{label}\n{json.dumps(notes, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
