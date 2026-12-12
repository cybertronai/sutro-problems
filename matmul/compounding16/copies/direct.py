"""Resupply inputs in random order using only the storage slots actually free."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from itertools import chain
from random import Random
from time import perf_counter

import numpy as np

from matmul.compounding16 import archive
from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .menus import WORK, edits, grafts, schema


def release(room, intervals, amount):
    for a, b, z, w in intervals:
        room[a // UNIT : (b + UNIT - 1) // UNIT, z] += amount


def feasible(raw, plan, requests, room, candidates, score_limit):
    """Bound each tree with independent cheapest tiers, then color the survivors.

    Round interval ends outwards to keep both sides of inserted captures
    feasible against changes already booked in the same original gap.
    The emitted program uses the finer exact subevent order.
    """
    prefix = np.zeros(room.shape, dtype=np.int16)
    np.cumsum(room[:-1] <= 0, axis=0, dtype=np.int16, out=prefix[1:])
    prefix[:, 0] = np.arange(len(prefix))
    availability = {}

    def possible(a, b):
        if (a, b) not in availability:
            availability[a, b] = np.flatnonzero(prefix[b] == prefix[a]).tolist()
        return availability[a, b]

    seen = set()
    for tag, q in candidates:
        if q == plan and tag != "retier":
            continue
        cells = q.intervals(requests)
        signature = tuple((a, b, w) for a, b, z, w in cells)
        if signature in seen:
            continue
        seen.add(signature)
        bound = 0
        data = []
        for i, (a, b, _, w) in enumerate(cells):
            a = a // UNIT
            b = (b + UNIT - 1) // UNIT
            choices = possible(a, b)
            if not choices:
                break
            bound += choices[0] * w
            if bound > score_limit:
                break
            data.append((i, a, b, w, choices))
        else:
            assert len(data) == len(q.births)
            data.sort(key=lambda t: (len(t[-1]), -t[-2]))
            z = [0] * len(data)
            best = [score_limit + 1, None]

            def dfs(j, total, *, best=best, data=data, z=z):
                if total >= best[0]:
                    return
                if j == len(data):
                    best[:] = [total, tuple(z)]
                    return
                i, a, b, w, choices = data[j]
                for k in choices:
                    price = total + (k - choices[0]) * w
                    if price >= best[0]:
                        break
                    slot = room[a:b, k]
                    if slot.min() <= 0:
                        continue
                    slot -= 1
                    z[i] = k
                    dfs(j + 1, price)
                    slot += 1

            dfs(0, bound)
            if best[1] is not None:
                choice = replace(q, tiers=best[1])
                if choice != plan:
                    yield best[0], tag, choice


def sweep(c, seed, modes, extra, preference, ordering="shuffle"):
    rng = Random(seed)
    room = c.free.copy()
    owners = list(range(len(c.plans)))
    rng.shuffle(owners)
    if ordering == "expensive":
        owners.sort(key=lambda i: -c.cost[i])
    elif ordering == "cheap":
        owners.sort(key=lambda i: c.cost[i])
    elif ordering == "first":
        owners.sort(key=lambda i: c.requests[i][0])
    elif ordering == "last":
        owners.sort(key=lambda i: -c.requests[i][-1])
    templates = [{}, {}]
    if "g" in modes:
        for i, q in enumerate(c.plans):
            templates[i // 256][schema(q, c.requests[i])] = None
    changes = {}
    stats = Counter()
    for raw in owners:
        q, req = c.plans[raw], c.requests[raw]
        release(room, c.cells[raw], 1)
        trials = chain(edits(raw, q, req, modes), grafts(c, raw, templates))
        if "z" in modes:
            trials = chain([("retier", q)], trials)
        budget = min(1, extra) if rng.random() < 0.05 else 0
        options = list(feasible(raw, q, req, room, trials, c.cost[raw] + budget))
        stats["offers"] += len(options)
        if not options:
            release(room, c.cells[raw], -1)
            continue

        def order(row, *, budget=budget, raw=raw, req=req):
            cost, _tag, p = row
            benefit = 2 if budget and cost == c.cost[raw] + 1 else 0
            exposure = len(p.births)
            if abs(preference) == 2:
                exposure = sum((b - a) / (z * z) for a, b, z, _ in p.intervals(req))
            if abs(preference) == 3:
                exposure = sum(
                    np.count_nonzero(room[a // UNIT : (b + UNIT - 1) // UNIT, z] == 1)
                    / z
                    for a, b, z, _ in p.intervals(req)
                )
            return cost - benefit, preference * exposure, rng.random()

        cost, tag, plan = min(options, key=order)
        changes[raw] = plan
        loss = cost - c.cost[raw]
        stats["delta"] += loss
        stats[tag] += 1
        stats["worse" if loss > 0 else "better" if loss < 0 else "equal"] += 1
        if loss > 0:
            extra -= loss
        release(room, plan.intervals(req), -1)
    body = c.build(changes)
    score = core.assignment_score(core.parse_ir(body))
    assert score == core.assignment_score(c.p) + stats["delta"]
    return body, score, dict(stats)


def run(a):
    t0 = perf_counter()
    d = WORK / a.tag
    d.mkdir(exist_ok=True, parents=True)
    key = a.parent
    results = []
    for i in range(a.count):
        if perf_counter() - t0 >= a.seconds:
            break
        if i and getattr(a, "restart", 0) and i % a.restart == 0:
            key = None
        with archive.connect(True) as db:
            sha = (
                archive.identify(db, key)
                if key
                else db.execute(
                    "SELECT sha FROM programs ORDER BY score,seq LIMIT 1"
                ).fetchone()[0]
            )
        body = archive.fetch(sha).decode()
        start = perf_counter()
        seed = a.seed + 119 * i
        preference = a.preference if a.preference is not None else (i % 3 - 1)
        result, score, stats = sweep(
            Library(body), seed, a.modes, a.extra, preference, a.ordering
        )
        path = d / f"node-{i:03}"
        path.with_suffix(".ir").write_text(result)
        note = (
            f"Fit copy trees directly in available slots. Selected {stats.get('equal', 0)} equal-cost, "
            f"{stats.get('better', 0)} cheaper and {stats.get('worse', 0)} costlier input trees. Seed {seed}."
        )
        receipt = archive.submit(
            result, sha, "copies", note, seconds=perf_counter() - start
        )
        if receipt["score"] != score:
            raise ValueError(receipt)
        results.append(receipt)
        print(score, stats, round(perf_counter() - start, 2), receipt, flush=True)
        path.with_suffix(".json").write_text(
            json.dumps(
                {"receipt": receipt, "stats": stats, "options": vars(a)}, indent=2
            )
            + "\n"
        )
        if getattr(a, "refit", False):
            from .storage import refit

            rec = refit(receipt["sha"])
            path.with_suffix(".refit.json").write_text(json.dumps(rec, indent=2) + "\n")
            if "receipt" in rec:
                print("refit", rec["receipt"], flush=True)
                receipt = rec["receipt"]
                results.append(receipt)
        if a.chain:
            key = receipt["sha"]
        else:
            key = None
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--parent")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seed", type=int, default=2008)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--modes", default="rtsbg")
    p.add_argument("--preference", type=int, choices=range(-3, 4))
    p.add_argument(
        "--ordering",
        choices=["shuffle", "expensive", "cheap", "first", "last"],
        default="shuffle",
    )
    p.add_argument("--chain", action="store_true")
    p.add_argument(
        "--restart",
        type=int,
        default=0,
        help="Restart periodically from the current archive leader",
    )
    p.add_argument(
        "--refit",
        action="store_true",
        help="Also refit address tiers after each complete sweep",
    )
    run(p.parse_args())
