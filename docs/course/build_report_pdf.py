"""Render docs/course/Final_Report.md to docs/course/Final_Report.html and docs/course/Final_Report.pdf.

Markdown -> HTML with mistune (installed with nbconvert), HTML -> PDF with a headless
Chromium browser (Microsoft Edge or Google Chrome). Figures are referenced from
reports/figures/ by relative paths in the Markdown.

    python docs/course/build_report_pdf.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import mistune

DOCS = Path(__file__).resolve().parent
SRC = DOCS / "Final_Report.md"
HTML = DOCS / "Final_Report.html"
PDF = DOCS / "Final_Report.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.3pt; line-height: 1.42; color: #1b2733; }
h1 { font-size: 20pt; color: #1F5F99; margin: 0 0 6pt 0; line-height: 1.2; }
h2 { font-size: 14pt; color: #1F5F99; border-bottom: 1.5px solid #d0d8e0; padding-bottom: 2pt; margin-top: 18pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt 0; }
p, li { margin: 4pt 0; }
table { border-collapse: collapse; margin: 6pt 0 10pt 0; font-size: 9pt; width: 100%; page-break-inside: avoid; }
th { background: #1F5F99; color: white; text-align: left; padding: 3pt 5pt; }
td { border-bottom: 0.6px solid #d0d8e0; padding: 2.5pt 5pt; vertical-align: top; }
tr:nth-child(even) td { background: #f3f6f9; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f3f6f9; padding: 0 2px; }
pre { background: #f3f6f9; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt auto; page-break-inside: avoid; }
blockquote { border-left: 3px solid #1F5F99; margin: 6pt 0; padding: 2pt 8pt; background: #e6eff8; }
em.caption, p.caption { color: #5b6b7a; font-size: 9pt; }
h2, h3 { page-break-after: avoid; }
"""


def find_browser() -> str:
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              shutil.which("chromium") or "", shutil.which("google-chrome") or "", shutil.which("msedge") or ""]:
        if c and Path(c).exists():
            return c
    raise SystemExit("No Edge/Chrome found: open docs/course/Final_Report.html in a browser and print it to PDF.")


def main() -> int:
    md = mistune.create_markdown(plugins=["table", "strikethrough"], escape=False)
    body = md(SRC.read_text(encoding="utf-8"))
    HTML.write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Final report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    if "--html-only" in sys.argv:
        return 0
    browser = find_browser()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.resolve().as_uri()], check=True, timeout=120,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"wrote {HTML.name} and {PDF.name} ({PDF.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
