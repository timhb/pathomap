"""`pathomap report` over runs made on the tiny store: the page embeds every run dir's values, and its
script, run in node against the embedded data, computes what Python computes from the run dirs."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pathomap import cli, registry, runs

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
vm.runInThisContext(fs.readFileSync(process.argv[2], "utf8"));
const C = globalThis.PathomapCore;
const model = C.buildModel(JSON.parse(fs.readFileSync(process.argv[3], "utf8")));
const state = C.defaultState(model);
const done = C.filterRuns(model, state).filter((r) => r.status === "done");
const pv = C.pivot(model, done, "method", "task", "auroc", false, "best");
const custom = Object.assign(C.defaultState(model), {
  filters: { scope: ["KE"], status: [] }, metric: "balanced_accuracy", lift: true, minCases: 30,
  pivots: [{ rows: "pooling", cols: "stain", agg: "mean" }, { rows: "scope", cols: "task", agg: "best" }],
  sort: { col: "n_cases", dir: "asc" }, q: "sex", run: model.runs[0].key,
});
const hash = C.formatHash(custom, model);
const sorted = C.sortRuns(model, model.runs, { col: "n_cases", dir: "asc" }, "auroc");
console.log(JSON.stringify({
  top: C.topRuns(done, "auroc", false, 3).map((r) => r.key),
  bacc_lift: Object.fromEntries(done.map((r) => [r.key, C.score(r, "balanced_accuracy", true)])),
  best_auroc: Object.fromEntries(pv.rows.flatMap((m) => pv.cols.map((t) => [`${m}/${t}`, pv.cell(m, t) && pv.cell(m, t).value]))),
  pairs: C.pairs(model, C.filterRuns(model, state, "method"), "method", "ridge", "knn", "auroc", false).map((p) => [p.a.key, p.b.key]),
  ke: C.filterRuns(model, { filters: { scope: ["KE"] }, minCases: 0 }).length,
  hash_round_trip: JSON.stringify(C.parseHash("#" + hash, model)) === JSON.stringify(custom),
  n_cases_ascending: sorted.map((r) => r.n_cases),
}));
"""


def test_report_embeds_every_run_and_its_script_computes_on_them(world, capsys, tmp_path):
    cli.main(["sweep", "plan", "--method", "ridge", "knn", "--encoder", "conch_v15", "--organ", "all",
              "--scope", "global", "KE", "--task", "sex", "stain"])
    manifest = next(registry.SWEEPS.glob("*.csv"))
    tasks = sorted({line.split(",")[0] for line in manifest.read_text().splitlines()[1:]}, key=int)
    with pytest.raises(SystemExit) as exit_code:
        cli.main(["sweep", "run", str(manifest), "--index", *tasks, "--device", "cpu"])
    assert exit_code.value.code == 0
    capsys.readouterr()

    cli.main(["report"])
    out = capsys.readouterr().out
    page = registry.REPORT / "index.html"
    assert f"wrote {page}: 24 runs" in out and "--serve" in out
    html = page.read_text()
    assert not re.search(r"""(src|href)=["']?https?:""", html) and "@import" not in html, "nothing is fetched"
    data = json.loads(re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    script = re.search(r'<script id="report-app">(.*?)</script>', html, re.S).group(1)

    metrics = {m["key"]: m for m in map(runs.read_metrics, runs.run_dirs())}
    embedded = {r["key"]: r for r in data["runs"]}
    assert embedded.keys() == metrics.keys() and len(metrics) == 24
    assert {m["status"] for m in metrics.values()} == {"done", "skipped"}
    assert list(data["axes"]) == list(registry.AXES)
    for key, m in metrics.items():
        r = embedded[key]
        assert (r["status"], r["reason"], r["n_slides"], r["n_cases"]) == (m["status"], m["reason"], m["n_slides"], m["n_cases"])
        assert dict(zip(r["classes"], r["class_cases"])) == m["class_cases"] and r["classes"] == m["classes"]
        assert r["attrition"] == m["attrition"] and r["dropped"] == m["dropped_classes"]
        if m["status"] == "skipped":
            assert "metrics" not in r
            continue
        assert dict(zip(r["classes"], r["class_slides"])) == m["class_counts"]
        assert r["cm"] == m["confusion_matrix"]["counts"] and m["confusion_matrix"]["labels"] == r["classes"]
        for metric in runs.METRICS:
            assert r["metrics"][metric] == pytest.approx([m[f"{metric}_mean"], m[f"{metric}_std"]], abs=1e-6)
            assert [f[metric] for f in r["folds"]] == pytest.approx([f[metric] for f in m["folds"]], abs=1e-6)
        assert [f["best"] for f in r["folds"]] == [f[f"best_{r['param']}"] for f in m["folds"]]
        assert r["final_best"] == m["final_model"][f"best_{r['param']}"]

    node = _node()
    (tmp_path / "app.js").write_text(script)
    (tmp_path / "data.json").write_text(json.dumps(data))
    (tmp_path / "driver.js").write_text(DRIVER)
    check = subprocess.run([node, "--check", str(tmp_path / "app.js")], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr
    result = subprocess.run([node, str(tmp_path / "driver.js"), str(tmp_path / "app.js"), str(tmp_path / "data.json")],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    js = json.loads(result.stdout)

    done = {k: m for k, m in metrics.items() if m["status"] == "done"}
    auroc = {k: round(m["auroc_mean"], 6) for k, m in done.items()}
    assert js["top"] == sorted(auroc, key=lambda k: (-auroc[k], k))[:3]
    for k, m in done.items():
        assert js["bacc_lift"][k] == pytest.approx(m["balanced_accuracy_mean"] - 1 / len(m["classes"]), abs=1e-6)
    best = {}
    for k, v in auroc.items():
        cell = f"{done[k]['spec']['method']}/{done[k]['spec']['task']}"
        best[cell] = max(best.get(cell, v), v)
    assert {c: v for c, v in js["best_auroc"].items() if v is not None} == pytest.approx(best, abs=1e-9)
    assert sorted(map(tuple, js["pairs"])) == sorted(
        (k, "knn" + k.removeprefix("ridge")) for k in done if k.startswith("ridge/") and "knn" + k.removeprefix("ridge") in done)
    assert js["pairs"], "ridge and knn share done runs"
    assert js["ke"] == sum(m["spec"]["scope"] == "KE" for m in metrics.values())
    assert js["hash_round_trip"]
    assert js["n_cases_ascending"] == sorted(m["n_cases"] for m in metrics.values())


def _node() -> str:
    found = shutil.which("node") or next(iter(sorted(Path.home().glob(".nvm/versions/node/*/bin/node"))), None)
    if found is None:
        pytest.skip("node is not installed: the page's script is not checked")
    return str(found)
