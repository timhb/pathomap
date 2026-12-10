"""Show that test_fit_optimality.py catches real breaks in `fit`.

Each mutant is one plausible bug, applied as a text edit to a temporary copy of
src/pathomap/logreg.py. The property test must FAIL on every mutant. Exit code 0 means
every mutant was caught; 1 means a mutant survived or no longer applies (edit the mutant to
match the current code).

    uv run python verification/fit_mutants.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "src/pathomap/logreg.py"
TEST = ROOT / "verification/test_fit_optimality.py"

MUTANTS = {
    "loss mean divides by padded length, not the set's own n": [(
        "weight = (mask / mask.sum(1, keepdim=True))",
        "weight = (mask / mask.shape[1])",
    )],
    "penalty uses padded length, not the set's own n": [(
        "* mask.sum(1)[:, None, None, None])",
        "* mask.shape[1])",
    )],
    "padding rows count as training rows": [(
        "weight = (mask / mask.sum(1, keepdim=True))",
        "weight = (torch.ones_like(mask) / mask.sum(1, keepdim=True))",
    )],
    "intercept is penalized (consistently in loss, gradient and Hessian)": [
        ("+ 0.5 * lam[..., 0, 0] * W.square().sum((2, 3))",
         "+ 0.5 * lam[..., 0, 0] * (W.square().sum((2, 3)) + b.square().sum(2))"),
        ('return p, torch.einsum("fnd,fgnk->fgdk", X64, e) + lam * W, e.sum(2)',
         'return p, torch.einsum("fnd,fgnk->fgdk", X64, e) + lam * W, e.sum(2) + lam[..., 0] * b'),
        ("+ lam * VW, r.sum(2).double()", "+ lam * VW, r.sum(2).double() + lam[..., 0] * Vb"),
    ],
    "stops when the first model converges and reports only that model": [
        ("if not active.any():\n            break", "if not active[0, 0]:\n            break"),
        ("max_grad = max(gW.abs().max().item(), gb.abs().max().item())",
         "max_grad = max(gW[0, 0].abs().max().item(), gb[0, 0].abs().max().item())"),
    ],
}


def main():
    source = SCRIPT.read_text()
    survived = []
    for name, edits in MUTANTS.items():
        mutant = source
        for old, new in edits:
            if mutant.count(old) != 1:
                print(f"STALE   {name}: expected exactly one match of {old!r}")
                survived.append(name)
                break
            mutant = mutant.replace(old, new)
        else:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(mutant)
            env = {**os.environ, "PATHOMAP_FIT_SOURCE": f.name, "HYPOTHESIS_PROFILE": "mutants"}
            run = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", str(TEST)], env=env, capture_output=True, text=True)
            os.unlink(f.name)
            caught = run.returncode == 1
            print(f"{'caught ' if caught else 'SURVIVED'} {name}")
            if caught:
                reason = next((l for l in run.stdout.splitlines() if l.startswith("E ")), "")
                print(f"          {reason[:160]}")
            if not caught:
                survived.append(name)
                print(run.stdout[-2000:], run.stderr[-2000:])
    sys.exit(1 if survived else 0)


if __name__ == "__main__":
    main()
