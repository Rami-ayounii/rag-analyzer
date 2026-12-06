"""Step S0 — Ingestion: turn the PDF folder into a clean Markdown corpus.

This is the first stage of any RAG system. Retrieval can only find text that
survives this step, so a document that fails here is invisible to every later
technique, however clever.

What it does, for every PDF under SOURCE_DIR:
  1. Quick text-density check with PyMuPDF. Scanned or image-only PDFs have
     (almost) no text layer, so we cannot embed them without OCR -> skip.
  2. Explicit exclusions (e.g. one huge report that would dominate retrieval).
  3. Convert the kept PDFs to Markdown with pymupdf4llm. Markdown keeps headings
     (useful for structure-aware chunking later) and tables as pipe tables.
  4. Write one .md file per document, with a page marker before each page:
         <!-- page: 3 -->
     so chunks can later be traced back to a page for citations.
  5. Write data/manifest.json listing every PDF as kept/skipped with a reason.

Run:
    python -m rag_analyzer.ingest
"""

import json
import re
import sys
from pathlib import Path

import pymupdf
import pymupdf4llm

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "Projects 2025-2026"
CORPUS_DIR = ROOT / "data" / "corpus"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

# Below this many extracted characters per page we treat the PDF as image-only.
MIN_CHARS_PER_PAGE = 200

# Excluded on purpose, not because extraction fails. Matched against the relative path.
EXCLUDE = {
    "Water Salinity/deuxieme_communication_nationale_de_la_tunisie_a_la_ccnucc.pdf":
        "outlier: ~370k chars (~15% of corpus) would dominate retrieval",
}

PAGE_MARKER = "<!-- page: {} -->"


def make_doc_id(rel_path: str) -> str:
    """Stable, filesystem-safe ID derived from the relative path."""
    stem = rel_path.rsplit(".", 1)[0].lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:80]


def guess_language(text: str) -> str:
    """Crude fr/en guess from common function words. Good enough for stats."""
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", text[:20000].lower())
    fr = sum(w in {"les", "des", "est", "une", "pour", "dans", "sur"} for w in words)
    en = sum(w in {"the", "and", "is", "for", "with", "this", "that"} for w in words)
    if fr + en == 0:
        return "unknown"
    return "fr" if fr > en else "en"


def text_density(path: Path) -> tuple[int, int]:
    """Return (page_count, extracted_char_count) using plain PyMuPDF text extraction."""
    with pymupdf.open(path) as doc:
        chars = sum(len(page.get_text()) for page in doc)
        return doc.page_count, chars


def to_markdown(path: Path) -> str:
    """Convert a PDF to Markdown, one page marker before each page's content."""
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True, show_progress=False)
    parts = []
    for page in pages:
        page_no = page["metadata"]["page_number"]  # 1-based in pymupdf4llm
        parts.append(PAGE_MARKER.format(page_no))
        parts.append(page["text"].strip())
    return "\n\n".join(parts) + "\n"


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(p for p in SOURCE_DIR.rglob("*") if p.suffix.lower() == ".pdf")
    manifest = []

    for i, path in enumerate(pdfs, 1):
        rel = path.relative_to(SOURCE_DIR).as_posix()
        entry = {"doc_id": make_doc_id(rel), "source": rel, "size_kb": round(path.stat().st_size / 1024)}
        print(f"[{i}/{len(pdfs)}] {rel}", flush=True)

        try:
            pages, raw_chars = text_density(path)
        except Exception as e:  # corrupted / encrypted PDFs
            manifest.append({**entry, "status": "skipped", "reason": f"cannot open: {e}"})
            continue
        entry.update(pages=pages, raw_chars=raw_chars)

        if rel in EXCLUDE:
            manifest.append({**entry, "status": "skipped", "reason": EXCLUDE[rel]})
            continue
        if pages == 0 or raw_chars / pages < MIN_CHARS_PER_PAGE:
            reason = f"image-only: {raw_chars} chars over {pages} pages (needs OCR)"
            manifest.append({**entry, "status": "skipped", "reason": reason})
            continue

        try:
            md = to_markdown(path)
        except Exception as e:
            manifest.append({**entry, "status": "skipped", "reason": f"markdown conversion failed: {e}"})
            continue

        out = CORPUS_DIR / f"{entry['doc_id']}.md"
        out.write_text(md, encoding="utf-8")
        manifest.append({
            **entry,
            "status": "kept",
            "md_chars": len(md),
            "approx_tokens": len(md) // 4,  # rule of thumb: ~4 chars per token
            "language": guess_language(md),
            "corpus_file": out.relative_to(ROOT).as_posix(),
        })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    kept = [m for m in manifest if m["status"] == "kept"]
    print(f"\nKept {len(kept)}/{len(manifest)} PDFs, "
          f"~{sum(m['approx_tokens'] for m in kept):,} tokens total.")
    for m in manifest:
        if m["status"] == "skipped":
            print(f"  skipped  {m['source']}  ->  {m['reason']}")


if __name__ == "__main__":
    sys.exit(main())
