"""Sweep a parent with joint schedule selection and occupancy constraints."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from .choose import SEED, Config, Planner

WORK = Path(__file__).resolve().parents[1] / "work/schedule"


def sweep(a):
    parent = (
        Path(a.parent).read_bytes()
        if Path(a.parent).exists()
        else archive.fetch(a.parent)
    )
    sha = sha256(parent).hexdigest()
    tr = Planner(parent.decode(), a.rents)
    resultdir = WORK / a.tag
    resultdir.mkdir(exist_ok=True, parents=True)
    stats = Counter()
    log = resultdir / "sweep.jsonl"
    rng = Random(a.seed)
    cfg = Config(
        a.radius,
        a.options,
        a.width,
        a.tolerance,
        a.halo,
        a.seconds,
        a.cap,
        tuple(a.codes.split(",")),
        a.jitter,
    )
    windows = list(range(a.offset, tr.tr.n - 1, a.step))
    if a.reverse:
        windows.reverse()
    if a.shuffle:
        rng.shuffle(windows)
    with log.open("x") as stream:
        print(
            json.dumps(
                {
                    "args": vars(a) | {"rents": str(a.rents), "parent": sha},
                    "config": asdict(cfg),
                }
            ),
            file=stream,
            flush=True,
        )
        for i, start in enumerate(windows):
            bound = min(tr.tr.n - 1, start + a.length)
            seed = rng.randrange(1 << 28)
            stamp = perf_counter()
            d, choice = tr.run(
                start, bound, cfg, seed=seed, target=a.target, diverse=a.diverse
            )
            stats[d["status"]] += 1
            if choice:
                body = tr.tr.build(*choice)
                v = core.verify_ir(body)
                if v["score"] != d["score"]:
                    raise ValueError(f"Unexpected score {v['score']} != {d['score']}")
                file = resultdir / f"step_{i:03d}_{v['score']}.ir"
                file.write_text(body)
                d["sha"] = v["sha256"]
                d["parent"] = sha
                d["edits"] = [asdict(x) for x in choice[0]]
                d["tiers"] = {
                    int(v): int(k) for v, k in enumerate(choice[1]) if k != tr.tr.old[v]
                }
                if a.archive:
                    changes = ", ".join(f"{n} {op}" for op, n in d["chosen"].items())
                    receipt = archive.submit(
                        body,
                        sha,
                        "schedule",
                        f"{a.tag} · Joint schedule and address optimization at instructions {start}–{bound}. Changed {changes} and reassigned {d['retier']} values.",
                        seconds=perf_counter() - stamp,
                    )
                    if receipt["score"] != v["score"]:
                        raise ValueError(receipt)
                    d["archive"] = receipt
                print(a.tag, file, v["score"], v["sha256"][:16], flush=True)
                if not a.independent:
                    sha = v["sha256"]
                    tr = Planner(body, a.rents)
            print(json.dumps(d), file=stream, flush=True)
            if (i + 1) % 10 == 0 or i + 1 == len(windows):
                print(a.tag, i + 1, len(windows), tr.tr.score, stats, flush=True)
            if a.limit and i + 1 >= a.limit:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--parent", default=str(SEED))
    p.add_argument("--rents", type=Path, default=SEED.with_suffix(".rents"))
    p.add_argument("--codes", default="add,mul,copy,tree")
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--length", type=int, default=136)
    p.add_argument("--step", type=int, default=115)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--radius", type=int, default=16)
    p.add_argument("--options", type=int, default=3)
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--tolerance", type=int, default=1)
    p.add_argument("--jitter", type=float, default=0.3)
    p.add_argument("--halo", type=int, default=2)
    p.add_argument("--cap", type=int, default=0)
    p.add_argument("--seconds", type=float, default=1.2)
    p.add_argument("--target", type=int, default=-1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--diverse", action="store_true")
    p.add_argument("--independent", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--reverse", action="store_true")
    sweep(p.parse_args())
