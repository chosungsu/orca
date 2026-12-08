"""Render figure SVGs to PNG (2x) and PDF with headless Edge/Chrome.

  python figures/render.py                      # framework.svg and method_overview.svg
  python figures/render.py framework.svg
"""
import os, re, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
exe = next(b for b in BROWSERS if os.path.exists(b))


def run(args, out: Path):
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        subprocess.run([exe, "--headless=new", f"--user-data-dir={prof}", "--disable-gpu", *args],
                       check=False, capture_output=True, timeout=120)
        for _ in range(60):
            if out.exists() and out.stat().st_size > 0:
                break
            time.sleep(0.5)
    if not out.exists():
        sys.exit(f"render failed: {out}")
    print(out.name, out.stat().st_size)


def render(svg: Path):
    text = svg.read_text(encoding="utf-8")
    w, h = (int(v) for v in re.search(r'width="(\d+)" height="(\d+)"', text).groups())
    stamp = str(int(time.time()))
    wrap = HERE / f"_wrap_{svg.stem}.html"
    wrap.write_text(
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>@page{{size:{w}px {h}px;margin:0}}'
        f'html,body{{margin:0;padding:0}}</style></head><body>'
        f'<object data="{svg.name}" type="image/svg+xml" width="{w}" height="{h}"></object></body></html>',
        encoding="utf-8")
    run(["--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={w},{h}",
         f"--screenshot={svg.with_suffix('.png')}", svg.as_uri() + "?v=" + stamp], svg.with_suffix(".png"))
    run(["--no-pdf-header-footer", f"--print-to-pdf={svg.with_suffix('.pdf')}",
         wrap.as_uri() + "?v=" + stamp], svg.with_suffix(".pdf"))
    wrap.unlink(missing_ok=True)


names = sys.argv[1:] or ["framework.svg", "method_overview.svg"]
for n in names:
    render(HERE / n)
