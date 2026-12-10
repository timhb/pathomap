"""How every output reaches its final path. Readers never see a half-written file or run.

Two rules, one per kind of state:

- Results that several attempts could produce (a shard, a run dir, a manifest): the attempt writes
  under a private temporary name, then publishes with a no-replace operation. The first complete
  attempt wins; a later or concurrent one finds the final path taken and discards its copy. So "it
  exists" means "it is complete". A published result that is stale is first moved aside with
  `retire`, never overwritten in place.
- Files with a single owner that are legitimately rewritten (plan.parquet, a progress JSON, the slide
  table, summary.csv): temporary name, then os.replace.

Temporary names start with "." and carry the SLURM job id and pid, so two attempts never share one.
"""
from __future__ import annotations

import errno
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Callable

import numpy as np


def tmp_path(final: Path) -> Path:
    """`<dir>/.<name>.tmp-<SLURM_JOB_ID or 'local'>-<pid>-<random>`, on the same filesystem as `final`."""
    job = os.environ.get("SLURM_JOB_ID", "local")
    return final.parent / f".{final.name}.tmp-{job}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def publish_file(tmp: Path, final: Path) -> bool:
    """Make `tmp` appear at `final` unless `final` exists. Returns False if it did. `tmp` is gone after.

    os.link is atomic and refuses an existing target on NFS too, unlike O_EXCL on old clients.
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(tmp, final)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def publish_dir(tmp: Path, final: Path) -> bool:
    """Rename directory `tmp` to `final` unless `final` exists. Returns False (and deletes tmp) if it did.

    rename(2) replaces an empty target directory, but never a non-empty one, and run dirs are never empty.
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(tmp, final)
        return True
    except OSError as e:
        if e.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        shutil.rmtree(tmp)
        return False


def retire(final: Path, trash: Path) -> None:
    """Move a stale published file or dir out of the way, then delete it.

    The rename is atomic, so readers see either the old result or nothing. When several attempts
    retire the same path, one rename wins and the others find nothing to move.
    """
    trash.mkdir(parents=True, exist_ok=True)
    moved = trash / uuid.uuid4().hex
    try:
        os.rename(final, moved)
    except FileNotFoundError:
        return
    if moved.is_dir():
        shutil.rmtree(moved)
    else:
        moved.unlink()


def replace_file(final: Path, write: Callable[[Path], object]) -> None:
    """Single-owner rewrite: call write(tmp) to fill a temporary file, then os.replace(tmp, final)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(final)
    try:
        write(tmp)
        os.replace(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)


def replace_json(final: Path, obj: dict) -> None:
    replace_file(final, lambda tmp: tmp.write_text(json.dumps(obj, indent=2, default=_jsonable)))


def _jsonable(value: object) -> object:
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")
