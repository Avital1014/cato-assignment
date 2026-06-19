"""
Render a Markdown brief to a PDF byte string for download in the UI.

Pure-Python pipeline (no system libraries — works on Windows):
    markdown text → HTML (with table support) → PDF via xhtml2pdf

xhtml2pdf is reportlab-based and renders the brief's headings, tables,
and lists well enough for an internal document. We wrap the HTML in a
small stylesheet so the PDF looks like a clean report rather than raw HTML.
"""
from __future__ import annotations

import io

import markdown as _markdown
from xhtml2pdf import pisa

# Minimal print stylesheet. xhtml2pdf supports a subset of CSS 2.1.
_CSS = """
@page { size: A4; margin: 1.8cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10pt; color: #1a1a1a; line-height: 1.4; }
h1 { font-size: 18pt; color: #0b3d91; border-bottom: 2px solid #0b3d91; padding-bottom: 4px; }
h2 { font-size: 13pt; color: #0b3d91; margin-top: 16px; border-bottom: 1px solid #cdd8ec; padding-bottom: 2px; }
h3 { font-size: 11pt; color: #333; margin-top: 12px; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; }
th, td { border: 1px solid #b9c4d6; padding: 4px 6px; text-align: left; font-size: 9pt; vertical-align: top; }
th { background-color: #e8eef8; font-weight: bold; }
code { background-color: #f0f0f0; font-family: Courier, monospace; font-size: 8.5pt; padding: 1px 3px; }
ul, ol { margin: 4px 0 8px 0; }
li { margin-bottom: 2px; }
"""


def brief_md_to_pdf(brief_md: str, title: str = "Deal Intelligence Brief") -> bytes:
    """Convert a markdown brief to PDF bytes. Raises on conversion failure."""
    html_body = _markdown.markdown(
        brief_md,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    full_html = (
        f"<html><head><meta charset='utf-8'><title>{title}</title>"
        f"<style>{_CSS}</style></head><body>{html_body}</body></html>"
    )

    buffer = io.BytesIO()
    result = pisa.CreatePDF(src=full_html, dest=buffer, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF generation failed with {result.err} error(s).")
    return buffer.getvalue()
