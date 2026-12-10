"""The installed `pathomap` console script: every command's --help, and argument errors."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from pathomap import registry

PATHOMAP = Path(sys.executable).parent / "pathomap"
HELP = {
    (): ["pool", "slides", "probe", "sweep", "collect", "report"],
    ("pool",): ["plan", "run", "status"],
    ("pool", "plan"): ["--replace"],
    ("pool", "run"): ["--index", "--workers"],
    ("pool", "status"): ["--watch", "--failed"],
    ("slides",): ["--workers"],
    ("probe",): [f"--{axis}" for axis in registry.AXES] + ["--device", "--force"],
    ("sweep",): ["plan", "run"],
    ("sweep", "plan"): [f"--{axis}" for axis in registry.AXES] + ["--concurrency"],
    ("sweep", "run"): ["manifest", "--index", "--device"],
    ("collect",): ["--manifest"],
    ("report",): ["--serve", "--port"],
}


def _pathomap(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(PATHOMAP), *args], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("command", list(HELP), ids=lambda c: " ".join(c) or "pathomap")
def test_help(command):
    result = _pathomap(*command, "--help")
    assert result.returncode == 0, result.stderr
    for word in HELP[command]:
        assert word in result.stdout, (command, word)


def test_probe_rejects_an_invalid_combination_before_loading_anything():
    result = _pathomap("probe", "--encoder", "conch_v15", "--pooling", "mean", "--organ", "lung", "--task", "organ")
    assert result.returncode == 2
    assert "task organ does not run with organ=lung, scope=global" in result.stderr


def test_probe_requires_the_axes_without_defaults():
    result = _pathomap("probe", "--encoder", "conch_v15", "--task", "sex")
    assert result.returncode == 2 and "--pooling" in result.stderr and "--organ" in result.stderr
    result = _pathomap("sweep", "plan", "--scope", "NG")
    assert result.returncode == 2 and "invalid choice: 'NG'" in result.stderr
