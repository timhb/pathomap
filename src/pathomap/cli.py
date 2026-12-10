"""`pathomap <command>`: the only argparse in the package. Each command parses and makes one call.

    pathomap pool plan [--replace]           write the shard plan, print the sbatch line
    pathomap pool run --index I [--workers N]   one pool array task (called by slurm/pool.sbatch)
    pathomap pool status [--watch SECONDS] [--failed]
    pathomap pool export [--encoder E ...]   embeddings/lance/<encoder>.lance for downstream jobs
    pathomap slides [--workers N]            build metadata/slides.parquet (called by slurm/slides.sbatch)
    pathomap probe [--method M] --encoder E --pooling P --organ O --task T [--scope S] [--stain F] [--device D] [--force]
    pathomap sweep plan [--method M ...] [--encoder E ...] [--pooling P ...] [--organ ...] [--scope ...] [--stain ...] [--task ...]
    pathomap sweep run MANIFEST --index I [I ...] [--device D]   probe array task(s) (slurm/probe.sbatch, scripts/interactive_sweep.sh)
    pathomap collect [--manifest MANIFEST]   write results/probes/summary.csv, print status counts
    pathomap report [--serve [--port N]]     write results/report/index.html, a self-contained page to filter,
                                             sort and plot every run; --serve serves it on 127.0.0.1:N

Run-space flags are generated from registry.AXES: single-valued for `probe`, multi-valued for
`sweep plan`, so a new registry entry is a new choice in both commands with no edit here. Modules
that import torch are imported inside their commands, so `pool` and `slides` start fast.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from pathomap import registry

PROBE_DEFAULTS = {"method": "logreg", "scope": registry.GLOBAL, "stain": "he"}
"""Axes `probe` may omit. Every other axis is required, so a run is never chosen by accident."""


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "pool":
        from pathomap import pool

        if args.action == "plan":
            pool.plan(replace=args.replace)
        elif args.action == "run":
            pool.run_shard(args.index, args.workers)
        elif args.action == "export":
            try:
                pool.export(args.encoder)
            except pool.PoolingIncomplete as e:
                parser.error(str(e))
        elif args.failed:
            print(pool.failed().to_string(index=False))
        else:
            while True:
                pool.status()
                if not args.watch:
                    break
                time.sleep(args.watch)
                print()
    elif args.command == "slides":
        from pathomap import slides

        slides.build(args.workers)
    elif args.command == "probe":
        try:
            spec = registry.RunSpec(**{axis: getattr(args, axis) for axis in registry.AXES})
        except registry.InvalidSpec as e:
            parser.error(str(e))
        from pathomap import pool, probe, runs, slides

        if spec.stain != args.stain:
            print(f"note: task {spec.task} ignores the stain filter; running with --stain {spec.stain}")
        outcome = probe.run(spec, slides.load(), pool.load_pooled(spec.encoder, spec.pooling), args.device, args.force)
        result = runs.read_result(probe.run_dir(spec))
        print(f"{outcome}: {probe.run_dir(spec)}")
        print({k: result[k] for k in ("status", "reason", "n_slides", "n_cases", "classes",
                                      *(f"{m}_mean" for m in runs.METRICS))})
    elif args.command == "sweep":
        from pathomap import sweep

        if args.action == "plan":
            sweep.plan({axis: getattr(args, axis) for axis in registry.AXES if getattr(args, axis)},
                       concurrency=args.concurrency)
        else:
            sys.exit(1 if sweep.run_array_tasks(args.manifest, args.index, args.device) else 0)
    elif args.command == "collect":
        from pathomap import sweep

        sweep.collect(args.manifest)
    elif args.command == "report":
        from pathomap import report

        page = report.write()
        if args.serve:
            report.serve(args.port)
        else:
            print(f"view it: uv run pathomap report --serve (VS Code forwards the port), or open {page} in a browser")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pathomap", description="Probes of pooled CHAMPS slide embeddings.")
    commands = parser.add_subparsers(dest="command", required=True)

    pool_parser = commands.add_parser("pool", help="pool patch features into slide embeddings (SLURM array)")
    pool_actions = pool_parser.add_subparsers(dest="action", required=True)
    plan = pool_actions.add_parser("plan", help="write embeddings/plan.parquet if absent and print the sbatch line")
    plan.add_argument("--replace", action="store_true",
                      help="rewrite an existing plan from the current feature index (only while no pool array runs)")
    run = pool_actions.add_parser("run", help="pool one shard (the body of slurm/pool.sbatch)")
    run.add_argument("--index", type=int, required=True, help="array index from the plan (SLURM_ARRAY_TASK_ID)")
    run.add_argument("--workers", type=int, default=8, help="reader processes")
    status = pool_actions.add_parser("status", help="progress across all shards, with ETA and resubmit line")
    status.add_argument("--watch", type=float, metavar="SECONDS", help="repeat every SECONDS until Ctrl-C")
    status.add_argument("--failed", action="store_true", help="list slides that failed to pool, with reasons")
    export = pool_actions.add_parser("export", help="write embeddings/lance/<encoder>.lance (mean and max) from the shards")
    export.add_argument("--encoder", nargs="+", choices=registry.AXES["encoder"], metavar="ENCODER",
                        help=f"{', '.join(registry.AXES['encoder'])} (default: every completely pooled encoder)")

    slides_parser = commands.add_parser("slides", help="build metadata/slides.parquet (the body of slurm/slides.sbatch)")
    slides_parser.add_argument("--workers", type=int, default=8, help="processes reading WSI headers")

    probe_parser = commands.add_parser("probe", help="run one probe and write its run dir")
    _add_axis_flags(probe_parser, many=False)
    probe_parser.add_argument("--device", default="cuda", help="torch device for the method (default cuda)")
    probe_parser.add_argument("--force", action="store_true", help="rerun even if a current run dir exists")

    sweep_parser = commands.add_parser("sweep", help="run many probes as a SLURM array")
    sweep_actions = sweep_parser.add_subparsers(dest="action", required=True)
    sweep_plan = sweep_actions.add_parser("plan", help="write a manifest of pending and stale runs, print the sbatch line")
    _add_axis_flags(sweep_plan, many=True)
    sweep_plan.add_argument("--concurrency", type=int, default=24, help="the %%N in the printed --array line")
    sweep_run = sweep_actions.add_parser("run", help="run array tasks of a manifest (the body of slurm/probe.sbatch)")
    sweep_run.add_argument("manifest", type=Path)
    sweep_run.add_argument("--index", type=int, nargs="+", required=True,
                           help="array task(s): SLURM_ARRAY_TASK_ID, or many for an interactive worker")
    sweep_run.add_argument("--device", default="cuda")

    collect = commands.add_parser("collect", help="write results/probes/summary.csv and print status counts")
    collect.add_argument("--manifest", type=Path, help="also list this manifest's runs that have no run dir")

    report_parser = commands.add_parser("report", help="write results/report/index.html, an interactive page over every run")
    report_parser.add_argument("--serve", action="store_true", help="then serve results/report/ on 127.0.0.1 until Ctrl-C")
    report_parser.add_argument("--port", type=int, default=8765, help="port for --serve (default 8765)")
    return parser


def _add_axis_flags(parser: argparse.ArgumentParser, many: bool) -> None:
    """One --<axis> flag per registry.AXES entry, choices = AXES[axis]. many=False: single value,
    required unless in PROBE_DEFAULTS. many=True: one or more values, default every value."""
    for axis, choices in registry.AXES.items():
        flag = f"--{axis.replace('_', '-')}"
        if many:
            parser.add_argument(flag, dest=axis, nargs="+", choices=choices, metavar=axis.upper(),
                                help=f"{', '.join(choices)} (default: every value)")
        elif axis in PROBE_DEFAULTS:
            parser.add_argument(flag, dest=axis, choices=choices, default=PROBE_DEFAULTS[axis],
                                help=f"default: {PROBE_DEFAULTS[axis]}")
        else:
            parser.add_argument(flag, dest=axis, choices=choices, required=True)
