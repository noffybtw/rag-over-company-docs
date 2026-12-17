"""Render corpus/*.md to PDF with PyMuPDF: python scripts/render_pdfs.py [OUT_DIR] (build/pdf).

The PDFs are not committed (docs/DECISIONS.md); every command that needs them renders them too.
"""

from __future__ import annotations

import sys
from pathlib import Path

from rag_docs.render import render_corpus

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "pdf"
    paths = render_corpus(ROOT / "corpus", out)
    print(f"rendered {len(paths)} PDF(s) into {out}")
