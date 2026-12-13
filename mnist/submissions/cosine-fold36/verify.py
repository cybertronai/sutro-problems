"""No benchmark data. Differential, edge-case and accounting checks for cf36.c."""

import argparse
from math import pi
from pathlib import Path

import numpy as np

from grid import build
from program import D, N
from run import interpret, require


def direct(images):
    # Independent dense basis and a float64 reference, for synthetic examples only.
    i, k = np.arange(9), np.arange(6)[:, None]
    b = np.cos(pi * k * (2 * i + 1) / 18) * np.sqrt(np.where(k == 0, 1, 2) / 9)
    b = np.rint(32768 * b) / 32768
    x = images[:, 0].astype(np.float64)
    return (b @ x @ b.T).reshape(-1, D) * (16 / (6 + x.sum((1, 2))))[:, None]


def oracle(tx, ty, vx):
    tx, vx = direct(tx), direct(vx)
    means, counts, scatter = [], [], []
    for digit in range(10):
        x = tx[ty == digit]
        means.append(x.mean(0))
        counts.append(len(x))
        y = x - means[-1]
        scatter.append(y.T @ y)
    pooled = sum(scatter) / (N * 32) + np.eye(D) / 256
    scores = []
    for mu, n, m in zip(means, counts, scatter):
        cov = (31 / 32) * m / n + pooled
        d = vx - mu
        sign, logdet = np.linalg.slogdet(cov)
        require(sign > 0, "singular oracle")
        scores.append((d * np.linalg.solve(cov, d.T).T).sum(1) + logdet - 2 * np.log(n))
    scores = np.stack(scores, axis=1)
    ordered = np.sort(scores, axis=1)
    return scores.argmin(1), ordered[:, 1] - ordered[:, 0]


def tests(work, exe):
    metrics = build(work)
    require(metrics["cycles"] - metrics["hub_accesses"] == 118768040, "transfer cycles")
    require(metrics["word_node_hops"] - metrics["hub_hops"] == 28134481360, "transfer energy")
    require(metrics["processors"] == 250 and metrics["heaviest_tile_bytes"] <= 49152, "capacity")

    x = np.zeros((N, 1, 9, 9), dtype=np.float32)
    y = np.arange(N) % 2 * 3 + 4
    out, _ = interpret(exe, work, x, y, x, audit=True)
    require(np.all(out == 4), "lowest nonempty class must win ties")
    print("blank frames, empty classes, tie break and all per-slot access counts: OK")

    rng = np.random.default_rng(20261213)
    shape = (N, 1, 9, 9)
    proto = rng.random((10, 1, 9, 9)) * 0.18
    y = rng.integers(0, 10, N)
    x = (proto[y] + 0.75 * rng.random(shape)).astype(np.float32)
    z = (proto[rng.integers(0, 10, N)] + 0.75 * rng.random(shape)).astype(np.float32)
    ref, margin = oracle(x, y, z)
    out, _ = interpret(exe, work, x, y, z)
    count = np.count_nonzero(out != ref)
    require(count < 10 and np.all(margin[out != ref] < 0.005), "large arithmetic mismatch")
    print("float64 synthetic disagreements:", count, "/", N)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("exe", type=Path)
    args = parser.parse_args()
    tests(args.work, args.exe)
