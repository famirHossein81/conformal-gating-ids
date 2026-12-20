#!/usr/bin/env python3
"""Build publication-grade standalone PDF and PNG for Figure 1 from Diagram-Design SVG."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
HTML_SRC = ROOT / "paper" / "figures" / "fig1_pipeline_schematic.html"
STANDALONE_HTML = ROOT / "paper" / "figures" / "fig1_standalone.html"
OUT_PDF = ROOT / "paper" / "figures" / "fig1_pipeline_schematic.pdf"
OUT_PNG = ROOT / "paper" / "figures" / "fig1_pipeline_schematic.png"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

with open(HTML_SRC, encoding="utf-8") as f:
    html = f.read()

start_svg = html.find("<svg")
end_svg = html.find("</svg>") + 6
svg_code = html[start_svg:end_svg]

standalone = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
@page {{
  size: 1240px 680px;
  margin: 0;
}}
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  margin: 0;
  padding: 0;
  width: 1240px;
  height: 680px;
  background: #f5f5f5;
  overflow: hidden;
}}
svg {{
  width: 1240px;
  height: 680px;
  display: block;
}}
</style>
</head>
<body>
{svg_code}
</body>
</html>"""

with open(STANDALONE_HTML, "w", encoding="utf-8") as f:
    f.write(standalone)

print(f"Wrote {STANDALONE_HTML}")

# Print to PDF using Chrome with custom page size and zero margins
cmd_pdf = [
    CHROME,
    "--headless",
    "--disable-gpu",
    "--no-sandbox",
    "--no-pdf-header-footer",
    f"--print-to-pdf={OUT_PDF}",
    STANDALONE_HTML.as_uri(),
]
print("Running:", " ".join(cmd_pdf))
subprocess.run(cmd_pdf, check=True)

# Also capture 300 DPI high-res PNG
cmd_png = [
    CHROME,
    "--headless",
    "--disable-gpu",
    "--no-sandbox",
    f"--screenshot={OUT_PNG}",
    "--window-size=1240,680",
    STANDALONE_HTML.as_uri(),
]
print("Running:", " ".join(cmd_png))
subprocess.run(cmd_png, check=True)

print(f"[Done] Generated Figure 1:\n  PDF: {OUT_PDF}\n  PNG: {OUT_PNG}")
