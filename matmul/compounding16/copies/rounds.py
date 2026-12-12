"""Run one experiment at a time against the best externally verified archive parent."""

import argparse
import json
from time import perf_counter
from types import SimpleNamespace

from matmul.compounding16 import archive

from .menus import WORK
from .pack import run
from .project import current


def expand(a):
    d = WORK / a.tag
    d.mkdir(parents=True, exist_ok=True)
    clock = perf_counter()
    parent_key = a.parent
    initial = None
    for i in range(a.count):
        if perf_counter() - clock > a.budget:
            return
        with archive.connect(True) as db:
            if not parent_key:
                sha, score = db.execute(
                    "SELECT sha,score FROM programs ORDER BY score,seq LIMIT 1"
                ).fetchone()
            else:
                sha = archive.identify(db, parent_key)
                score = db.execute(
                    "SELECT score FROM programs WHERE sha=?", (sha,)
                ).fetchone()[0]
            if initial is None:
                initial = sha
        parent = d / f"parent-{sha[:16]}.ir"
        parent.write_bytes(archive.fetch(sha))
        rents = parent.with_suffix(".rents")
        source = current(sha, parent, rents, a.certs)
        if a.duals:
            for log in sorted(WORK.glob("**/*.json")):
                if log.name.endswith(".certificate.json"):
                    continue
                try:
                    record = json.loads(log.read_text())
                    if (
                        record.get("receipt", {}).get("sha") == sha
                        and log.with_suffix(".rents").exists()
                    ):
                        rents = log.with_suffix(".rents")
                        break
                except (ValueError, TypeError, AttributeError):
                    continue
        output = d / f"node-{i:03}"
        if output.with_suffix(".json").exists():
            raise ValueError(f"Run tag already exists at {output}")
        print(i, score, sha[:16], rents, "projected from", source, flush=True)
        mode = a.modes.split(",")[i % len(a.modes.split(","))]
        limit = a.limit
        seed = a.seed + i * 119
        if a.brief:
            archive.brief(
                "copies",
                "active",
                f"Run {i + 1} of {a.count}. Refit {score:,} by varying copy trees and storage for the latest verified schedule.",
                sha,
            )
        report = run(
            SimpleNamespace(
                parent=parent,
                rents=rents,
                output=output,
                modes=mode,
                limit=limit,
                tol=a.tol,
                slack=a.slack,
                width=a.width,
                seed=seed,
                seconds=a.seconds,
                submit=True,
                warm=a.warm,
                penalty=a.penalty,
                steps=a.steps,
                raws=a.raws,
            )
        )
        if a.follow == "leader":
            parent_key = None
        elif a.follow == "parent":
            parent_key = initial
        elif a.follow == "child":
            parent_key = report.get("receipt", {}).get("sha") or sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument(
        "--parent",
        help="First verified parent, identified by SHA prefix or local IR path",
    )
    p.add_argument(
        "--follow",
        choices=["leader", "parent", "child"],
        default="leader",
        help="Start subsequent rounds from the latest leader, first parent, or most recent verified child",
    )
    p.add_argument("--seed", type=int, default=508)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--raws", type=int, default=32)
    p.add_argument("--penalty", type=float, default=0)
    p.add_argument("--warm", choices=["cold", "dual", "primal"], default="cold")
    p.add_argument("--modes", default="m,r")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--tol", type=float, default=0)
    p.add_argument("--slack", type=float, default=1)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--seconds", type=int, default=100)
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--duals", action="store_true")
    p.add_argument("--certs", action="store_true")
    p.add_argument("--brief", action="store_true")
    expand(p.parse_args())
