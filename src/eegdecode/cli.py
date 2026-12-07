"""Command-line entry point.

    eegdecode list
    eegdecode run all --config configs/synthetic.toml [--out results/synthetic]
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
import tomllib
from pathlib import Path

from . import __version__
from .experiments import DATASETS, EXPERIMENTS
from .reporting import get_logger


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    unknown = set(cfg) - {"dataset", "features", "eval", "output"}
    if unknown:
        raise ValueError(f"{path}: unknown config sections {sorted(unknown)}")
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eegdecode", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list registered experiments and dataset sources")
    r = sub.add_parser("run", help="run one or more experiments")
    r.add_argument("experiments", nargs="+", choices=sorted(EXPERIMENTS))
    r.add_argument("--config", required=True)
    r.add_argument("--out", help="output directory (default: [output] dir in the config)")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for name, fn in EXPERIMENTS.items():
            print(f"{name:10s} {(fn.__doc__ or '').strip().splitlines()[0]}")
        print("datasets:", ", ".join(sorted(DATASETS)))
        return 0

    cfg = load_config(args.config)
    out = Path(args.out or cfg.get("output", {}).get("dir", ""))
    if not str(out) or str(out) == ".":
        raise ValueError("no output directory: pass --out or set [output] dir")
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger(log_file=out / "run.log")
    manifest = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "user": getpass.getuser(), "argv": sys.argv[1:] if argv is None else argv,
                "eegdecode_version": __version__, "config_file": str(args.config), "config": cfg, "experiments": args.experiments}
    log.info("run %s -> %s", " ".join(args.experiments), out)
    for name in args.experiments:
        t0 = time.time()
        EXPERIMENTS[name](cfg, out)
        log.info("%s done in %.0f s", name, time.time() - t0)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
