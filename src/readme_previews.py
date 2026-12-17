"""Extract portable, self-contained SVG thumbnails from the synthetic HTML report."""
from pathlib import Path
import argparse
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "advanced"
NAMES = ("forecast-accuracy.svg", "interval-coverage.svg")

def build():
    report = (EXAMPLES / "index.html").read_text(encoding="utf-8")
    charts = re.findall(r"<svg\b.*?</svg>", report, flags=re.S)
    if len(charts) != len(NAMES):
        raise ValueError("Expected exactly two synthetic report charts")
    for name, chart in zip(NAMES, charts):
        # Restore the presentation attributes supplied by the HTML's CSS.
        chart = chart.replace("<svg ", '<svg font-family="Arial, sans-serif" font-size="13" fill="#192d40" ', 1)
        chart = re.sub(r'viewBox="0 0 (\d+) (\d+)"', r'viewBox="0 0 \1 \2" width="\1" height="\2"', chart, count=1)
        chart = chart.replace('font-weight="700">', 'font-weight="700">Synthetic · ', 1)
        root = ET.fromstring(chart)
        for node in root.iter():
            if node.tag.split("}")[-1] not in {"svg", "rect", "text", "path"}:
                raise ValueError("Unexpected SVG element")
            if any(k.lower().startswith("on") or k.endswith("href") for k in node.attrib):
                raise ValueError("Unexpected active SVG attribute")
        yield name, (chart + "\n").encode("utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = EXAMPLES / "previews"
    if not args.check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, content in build():
        path = folder / name
        if args.check:
            if path.read_bytes().replace(b"\r\n", b"\n") != content:
                raise ValueError(f"Preview mismatch: {name}")
        else:
            path.write_bytes(content)
    print("Synthetic README previews verified" if args.check else "Synthetic README previews generated")

if __name__ == "__main__":
    main()
