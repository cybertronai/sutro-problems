"""Branch from a verified winner, change input access order, then repair nearby windows."""

import argparse
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace

from matmul.compounding16 import archive

from . import direct, pairs, repair
from .menus import WORK


def expand(a):
    t0 = perf_counter()
    rng = Random(a.seed)
    root = WORK / a.tag
    root.mkdir(exist_ok=True, parents=True)
    last = None
    for i in range(a.count):
        if perf_counter() - t0 >= a.seconds:
            break
        with archive.connect(True) as db:
            sha, score = db.execute(
                "SELECT sha,score FROM programs ORDER BY score,seq LIMIT 1"
            ).fetchone()
            if i == 0 and a.parent:
                sha = archive.identify(db, a.parent)
                score = db.execute(
                    "SELECT score FROM programs WHERE sha=?", (sha,)
                ).fetchone()[0]
            elif a.diverse and not i % a.restart:
                rows = list(
                    db.execute(
                        "SELECT sha FROM programs WHERE score=? ORDER BY seq DESC LIMIT 20",
                        (score,),
                    )
                )
                sha = rng.choice(rows)[0]
            if last and i % a.restart and last["score"] <= score + a.extra:
                sha, score = last["sha"], last["score"]
        kind = a.kinds.split(",")[i % len(a.kinds.split(","))]
        stem = root / f"branch-{i:03}"
        if stem.exists():
            raise ValueError(f"Tag exists at {stem}")
        if a.brief:
            archive.brief(
                "copies",
                "active",
                f"Exchange products on {score:,}, then repair near changed captures with overlapping windows. Branch {i + 1} of {a.count}.",
                sha,
            )
        opt = SimpleNamespace(
            tag=str(stem.relative_to(WORK)),
            parent=sha,
            kind=kind,
            width=6,
            seed=rng.randrange(10000000),
            tol=0,
            radius=0 if kind in ("dot", "triad", "quad") else 168,
            slack=3,
            samples=a.samples,
            variants=2,
            limit=a.limit,
            bias=rng.choice([0, 0.1]),
            penalty=0.00005,
            bonus=1.08 if a.extra else 0.005,
            extra=a.extra,
            seconds=60,
        )
        if kind.startswith("move-"):
            from .displace import run

            result = run(
                sha,
                opt.tag,
                opt.seed,
                kind.split("-", 1)[1],
                neutral=a.relay_neutral,
                width=a.move_width,
                count=a.relay_count or 1200,
                where=a.where,
                span=a.span,
                spend=a.extra,
                pref=rng.choice((-1, 0, 1)),
                mode=rng.randrange(3),
                limit=a.relay_limit,
                trials=a.relay_trials,
            )
        elif kind.startswith("four-"):
            from .quadroute import run

            result = run(
                sha,
                opt.tag,
                opt.seed,
                kind.split("-", 1)[1],
                neutral=a.relay_neutral,
                width=a.four_width,
                release_all=a.pool,
                count=a.relay_count,
                pref=rng.choice((-1, 0, 1)),
                mode=rng.randrange(3),
                limit=a.relay_limit,
                trials=a.relay_trials,
            )
        elif kind.startswith("relay"):
            from .relay_pairs import run

            side = kind.split("-", 1)[1] if "-" in kind else "both"
            result = run(
                sha,
                opt.tag,
                opt.seed,
                side=side,
                neutral=a.relay_neutral,
                depth=a.relay_depth,
                late=a.relay_late,
                count=a.relay_count,
                pref=rng.choice((-1, 0, 1)),
                mode=rng.randrange(3),
                limit=a.relay_limit,
                trials=a.relay_trials,
            )
        else:
            result = pairs.run(opt)
        last = result.get("receipt")
        child = last["sha"] if last else sha
        if not child or (child == sha and not a.sweeps and not a.dots):
            continue
        if a.dots:
            from ..dotsearch import sweep

            last = sweep(
                child,
                seed=rng.randrange(10**7),
                maximum=5,
                breadth=a.dots,
                choices=4,
                span=2,
                neutral=a.dot_neutral,
            )
            child = last["sha"]
        if a.sweeps:
            ordered = a.ordering.split(",")
            q = SimpleNamespace(
                tag=str((stem / "direct").relative_to(WORK)),
                parent=child,
                seed=rng.randrange(10000000),
                modes=a.modes,
                extra=0,
                preference=a.preference,
                ordering=ordered[i % len(ordered)],
                count=a.sweeps,
                chain=True,
                seconds=a.seconds,
                refit=a.refit,
            )
            runs = direct.run(q)
            if runs:
                last = runs[-1]
                child = last["sha"]
        for j, width in enumerate(a.widths):
            if perf_counter() - t0 >= a.seconds:
                break
            patch = repair.run(
                child,
                stem / f"fix-{j:02}",
                width,
                a.budget,
                rng.randrange(10000000),
                a.windows,
                a.exe,
                a.policy,
                a.neutral if j == 0 else 0,
                sha if a.focus else None,
                a.strict and not (a.neutral and j == 0),
            )
            nxt = patch.get("receipt", {}).get("sha")
            if nxt:
                child = nxt
                last = patch["receipt"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--parent")
    p.add_argument("--diverse", action="store_true")
    p.add_argument("--exe", type=Path, default=WORK.parent / "windows" / "search")
    p.add_argument("--widths", type=int, nargs="*", default=[20, 29, 39])
    p.add_argument("--kinds", default="shared,swap,dot")
    p.add_argument("--seed", type=int, default=1887)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--budget", type=int, default=25000)
    p.add_argument("--samples", type=int, default=14000)
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--windows", type=int, default=210)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--neutral", type=int, default=0)
    p.add_argument("--focus", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument(
        "--dots",
        type=int,
        default=0,
        help="Rebuild sums with a beam of this width after moving products",
    )
    p.add_argument("--dot-neutral", type=float, default=0.4)
    p.add_argument("--sweeps", type=int, default=0)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--restart", type=int, default=1)
    p.add_argument("--modes", default="rtsbg")
    p.add_argument("--ordering", default="shuffle")
    p.add_argument("--preference", type=int, choices=range(-3, 4))
    p.add_argument("--policy", default="0,0,0,0")
    p.add_argument("--where", default="all")
    p.add_argument("--span", type=int, default=80)
    p.add_argument("--move-width", type=int, default=5)
    p.add_argument("--four-width", type=int, default=32)
    p.add_argument("--pool", action="store_true")
    p.add_argument("--relay-depth", type=int, default=0)
    p.add_argument("--relay-count", type=int, default=0)
    p.add_argument("--relay-late", action="store_true")
    p.add_argument("--relay-neutral", type=float, default=0.3)
    p.add_argument("--relay-limit", type=int, default=10)
    p.add_argument("--relay-trials", type=int, default=3)
    p.add_argument("--brief", action="store_true")
    expand(p.parse_args())
