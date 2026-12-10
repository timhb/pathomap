"""Print a fingerprint of the code that test_fit_optimality.py verifies.

The repo has no git history, so the verify-logreg-fit skill records this fingerprint instead of
a commit. If it differs from the one in the skill, the covered code changed since the
verification was last confirmed to describe it.

    uv run python verification/coverage_hash.py
"""
import ast
import hashlib
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "src/pathomap/logreg.py"
COVERED = {"fit", "predict_proba", "standardize", "C_GRID", "TOL", "MAX_NEWTON", "MAX_CG", "MAX_LINE_SEARCH"}


def covered_nodes(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in COVERED:
            yield node.name, node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in COVERED:
            yield node.targets[0].id, node


nodes = dict(covered_nodes(ast.parse(SCRIPT.read_text())))
missing = COVERED - nodes.keys()
if missing:
    raise SystemExit(f"covered names missing from {SCRIPT}: {sorted(missing)}")
digest = hashlib.sha256("\n".join(ast.dump(nodes[name]) for name in sorted(nodes)).encode()).hexdigest()[:16]
print(digest)
