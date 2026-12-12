"""Transfer a set of heuristic prices through a changed set of copy operations."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from matmul.submissions.search_64431 import core

from .menus import BASE, RENTS, WORK


def current(sha, parent, target, certs=True):
    """Prefer a certificate for this witness, then the newest available one."""
    from matmul.compounding16 import archive

    files = []
    if certs:
        for area in ("certs", "schedule"):
            files.extend(
                x
                for x in (WORK.parent / area).glob("*.rents")
                if x.with_suffix(".certificate.json").exists()
            )
    if not files:
        project(BASE, parent, RENTS, target)
        return RENTS
    source = max(files, key=lambda p: (sha.startswith(p.stem), p.stat().st_mtime))
    file = target.parent / f"cert-{source.stem}.ir"
    file.write_bytes(archive.fetch(source.stem))
    project(file, parent, source, target)
    return source


def checkpoints(p):
    rows = [0] + [i for i, op in enumerate(p.ops, 1) if op.code != "copy"]
    return np.array([*rows, len(p.ops) + 1])


def project(src, dst, rent, out):
    old = checkpoints(core.load(src))
    new = checkpoints(core.load(dst))
    assert len(old) == len(new)
    table = Counter()
    for line in rent.read_text().splitlines():
        z, t, p = line.split()
        z, t = int(z), int(t)
        i = int(np.searchsorted(old, t, "right")) - 1
        left, right = int(new[i]), int(new[i + 1])
        loc = min(right - 1, left + t - int(old[i]))
        table[z, loc] += float(p)
    out.write_text("".join(f"{k} {t} {v:.7g}\n" for (k, t), v in sorted(table.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dst", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--src", type=Path, default=BASE)
    p.add_argument("--rents", type=Path, default=RENTS)
    a = p.parse_args()
    project(a.src, a.dst, a.rents, a.out)
