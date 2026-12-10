"""`pathomap report`: one self-contained HTML page over every published run dir, and a way to serve it.

Owns registry.REPORT/index.html. The page is report_page/index.html with app.css, the IBM Plex Sans fonts,
app.js and the run data inlined, so the file works opened from disk or served, with no network access.
It reads run dirs through runs.py, which never imports torch, so regenerating it after a sweep costs
the time to read the metrics.json files.

The embedded data is `payload()`: the registry's axes (their order is the run key's), the metric names,
and one record per run (`run_record`). Metrics are rounded to ROUND decimals, three more than the page
shows.
"""
from __future__ import annotations

import base64
import functools
import http.server
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pathomap import files, registry, runs

PAGE = Path(__file__).with_name("report_page")
ROUND = 6
READERS = 16
"""metrics.json reads in flight: on the shared filesystem one read waits ~20 ms, so threads overlap the waits."""
FONT_URL = re.compile(r'url\("\./fonts/([\w-]+\.woff2)"\)')


def run_record(m: dict) -> dict:
    """One run's metrics.json as the page reads it. Class-aligned lists follow `classes`; a done run
    also has metrics [mean, std], its folds, the final model's chosen value, and the pooled confusion
    matrix (rows true, columns predicted, both in `classes` order)."""
    classes = m["classes"]
    record = {
        "key": m["key"],
        "status": m["status"],
        "reason": m["reason"],
        "n_slides": m["n_slides"],
        "n_cases": m["n_cases"],
        "classes": classes,
        "class_cases": [m["class_cases"][c] for c in classes],
        "dropped": m["dropped_classes"],
        "attrition": m["attrition"],
        "elapsed_s": round(m["elapsed_s"], 1),
    }
    if m["status"] == "done":
        best = next(k for k in m["folds"][0] if k.startswith("best_"))
        record.update({
            "class_slides": [m["class_counts"][c] for c in classes],
            "metrics": {metric: [_number(m[f"{metric}_mean"]), _number(m[f"{metric}_std"])] for metric in runs.METRICS},
            "param": best.removeprefix("best_"),
            "folds": [
                {"n_test": f["n_test"], "best": f[best], **{metric: _number(f[metric]) for metric in runs.METRICS}}
                for f in m["folds"]
            ],
            "final_best": m["final_model"][best],
            "cm": m["confusion_matrix"]["counts"],
        })
    return record


def payload(run_dirs: list[Path]) -> dict:
    with ThreadPoolExecutor(READERS) as pool:
        records = list(pool.map(lambda d: run_record(runs.read_metrics(d)), run_dirs))
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
        "root": str(registry.PROBES),
        "axes": {axis: list(values) for axis, values in registry.AXES.items()},
        "metrics": list(runs.METRICS),
        "runs": records,
    }


def render(data: dict) -> str:
    """The page with everything inlined. Data goes into a JSON script element with every `<` escaped,
    so no value can close the element."""
    def inline(match: re.Match) -> str:
        font = base64.b64encode((PAGE / "fonts" / match.group(1)).read_bytes()).decode()
        return f'url("data:font/woff2;base64,{font}")'

    style, n_fonts = FONT_URL.subn(inline, (PAGE / "app.css").read_text())
    assert n_fonts
    script = (PAGE / "app.js").read_text()
    assert "</script" not in script.lower() and "</style" not in style.lower()
    parts = {
        "style": style,
        "script": script,
        "data": json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    }
    return re.sub(r"<!--(style|script|data)-->", lambda match: parts[match.group(1)], (PAGE / "index.html").read_text())


def write() -> Path:
    """Read every run dir, write registry.REPORT/index.html, print its size and how to view it."""
    t0 = time.time()
    data = payload(runs.run_dirs())
    html = render(data)
    out = registry.REPORT / "index.html"
    files.replace_file(out, lambda tmp: tmp.write_text(html))
    done = sum(r["status"] == "done" for r in data["runs"])
    print(f"wrote {out}: {len(data['runs']):,} runs ({done:,} done, {len(data['runs']) - done:,} skipped), "
          f"{out.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s")
    return out


def serve(port: int) -> None:
    """Serve registry.REPORT on 127.0.0.1:port until Ctrl-C, as `python -m http.server` would."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(registry.REPORT))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"serving {registry.REPORT} at http://127.0.0.1:{server.server_address[1]}/  (Ctrl-C to stop)", flush=True)
        print("over VS Code Remote: the port is forwarded to your machine (Ports panel); open the URL there", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


def _number(x: float | None) -> float | None:
    return round(x, ROUND) if x is not None and math.isfinite(x) else None
