"""Generate short schedule proposals at varied capacities for joint reassignment."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from matmul.compounding16 import archive
from matmul.compounding16.windows.search import pack
from matmul.submissions.search_64431 import core

WORK = Path(__file__).resolve().parents[1] / "work/schedule"


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    p = core.parse_ir(body.decode())
    rng = Random(a.seed)
    windows = [
        (j, j + a.width)
        for j in range(512 + a.offset, len(p.assignment) - a.width + 1, a.stride)
    ]
    rng.shuffle(windows)
    config = (a.budget, a.extra, a.scratch, a.jitter, a.seed, len(windows))
    request = (
        pack(p)
        + " ".join(map(str, config))
        + "\n"
        + "".join(f"{l} {r}\n" for l, r in windows)
    )
    out = subprocess.run(
        [a.exe, str(a.bonus)], input=request, check=True, text=True, capture_output=True
    )
    lines = iter(out.stdout.splitlines())
    proposals = []
    expanded = truncated = 0
    for j, (l, r) in enumerate(windows):
        seq, lo, hi, before, n, exp, ok, after, nops = map(int, next(lines).split())
        if (seq, l, r) != (j, lo, hi):
            raise ValueError("bad window index")
        expanded += exp
        truncated += n >= a.budget
        ops = [tuple(map(int, next(lines).split())) for _ in range(nops)]
        if ops:
            proposals.append([lo, hi, before, after, ops])
    assert next(lines, None) is None
    stats = dict(
        seconds=round(perf_counter() - t0, 3),
        tried=len(windows),
        expanded=expanded,
        truncated=truncated,
        returned=len(proposals),
    )
    dump = dict(
        args=vars(a) | {"exe": str(a.exe)},
        parent=sha256(body).hexdigest(),
        stats=stats,
        proposals=proposals,
    )
    with (WORK / (a.tag + ".json")).open("x") as f:
        json.dump(dump, f, separators=(",", ":"))
    print(a.tag, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("--exe", type=Path, default=WORK / "alternatives")
    for k, d in [
        ("width", 15),
        ("stride", 3),
        ("offset", 0),
        ("budget", 8000),
        ("extra", 0),
        ("scratch", 3),
        ("jitter", 0),
        ("seed", 721),
        ("bonus", 1),
    ]:
        p.add_argument("--" + k, type=int, default=d)
    run(p.parse_args())
