"""Independently verify secondary copy minimization from the original IR.
The price proposal comes from Rust. This check uses the original symbolic
scorer and a reverse recurrence with arbitrary-precision integers.
"""

import argparse
import json
from itertools import accumulate
from pathlib import Path

from matmul.submissions.search_64431 import core

from . import archive
from .treeproof import _reduce


def check(body, proof):
    ir = body.decode()
    original = core.verify_ir(ir)
    if original["sha256"] != proof["ir_sha256"]:
        raise ValueError("Wrong copy-minimization witness")
    p = core.parse_ir(ir)
    lives = core.lifetimes(p)
    k = proof["modeled_tiers"]
    scale, extra = proof["energy_weight"], proof["ticks_per_copy"]
    if (
        type(k) is not int
        or not 1 <= k <= 62
        or type(scale) is not int
        or type(extra) is not int
        or scale != 8000
        or extra != 1_000_000
    ):
        raise ValueError("Wrong tier count or charge units")
    unit = extra * scale
    copies = original["operations"]["copy"]
    if copies >= scale or any(not w for a, b, w in lives.values()):
        raise ValueError("Too many copies or unused values")
    rents = [[0] * (len(p.ops) + 2) for _ in range(k + 2)]
    capacity = 0
    for z, t, price in proof["ticks"]:
        if (
            any(type(x) is not int for x in (z, t, price))
            or not 1 <= z <= k
            or not 0 <= t <= len(p.ops)
            or not 0 < price <= 10**12
            or rents[z][t + 1]
        ):
            raise ValueError("Invalid or repeated price")
        rents[z][t + 1] = price
        capacity += (2 * z - 1) * price
    if capacity > 10**15:
        raise ValueError("Prices out of range")
    fee = [list(accumulate(row)) for row in rents]

    def interval(v):
        a, b, w = lives[v]
        return min(w * z * unit + fee[z][b] - fee[z][a] for z in range(1, k + 2))

    source = dict(enumerate(p.inputs))
    events = [[] for _ in p.inputs]
    initial = [interval(v) for v in p.inputs]
    fixed = partials = 0
    for t, op in enumerate(p.ops, 1):
        if op.code == "copy" and op.src[0] in source:
            r = source[op.src[0]]
            source[op.dest] = r
            events[r].append((t, True))
            initial[r] += extra + interval(op.dest)
            continue
        if op.code == "copy":
            partials += 1
            fixed += extra
        if op.code == "mul":
            for v in op.src:
                events[source[v]].append((t, False))
        fixed += interval(op.dest)
    if not all(
        sum(not move for _, move in items) == 16 and not items[-1][1]
        for items in events
    ):
        raise ValueError("Invalid input schedule")
    inputs = sum(
        _reduce(items, fee, unit, old, extra)
        for items, old in zip(events, initial, strict=True)
    )
    lower = inputs + fixed - capacity
    ceiling = -(-lower // extra)
    score = original["score"]
    if ceiling > score * scale + copies:
        raise ValueError("Impossible lower bound")
    result = {
        "score": score,
        "copies": copies,
        "fixed_copies": partials,
        "input_ticks": inputs,
        "fixed_ticks": fixed,
        "capacity_ticks": capacity,
        "lower_ticks": lower,
        "ceiling": ceiling,
        "minimum_copies_at_score": max(0, ceiling - scale * score),
        "energy_bound": max(0, -((copies - ceiling) // scale)),
    }
    if result != proof["result"] or any(
        type(v) is not int for v in proof["result"].values()
    ):
        raise ValueError("Rust and independent integer calculations disagree")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path, nargs="+")
    for path in parser.parse_args().prices:
        proof = json.loads(path.read_bytes())
        key = proof["ir_sha256"]
        result = check(archive.fetch(key), proof)
        print(key[:16], json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
