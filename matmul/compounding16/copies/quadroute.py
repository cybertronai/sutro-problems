"""Reorder two products that use four distinct inputs and reroute each input pair."""

from __future__ import annotations

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .. import team
from ..relay import Availability, book
from .relay_pairs import placements
from .transfer import parser, trial


def offers(c, kind, width):
    products = []
    for t, op in enumerate(c.p.ops, 1):
        if op.code != "mul":
            continue
        row = sorted((c.owner[v], t, k) for k, v in enumerate(op.src))
        dot = (row[0][0] // 16, row[1][0] % 16)
        products.append((t, c.lives[op.dest][1], dot, row))
    for k, (t, end, dot, args) in enumerate(products):
        for j in range(k + 1, len(products)):
            u, _, other, next_args = products[j]
            if width and u - t > width:
                break
            if kind == "cross" and u >= end:
                break
            if (kind == "dot") != (dot == other):
                continue
            if any(a[0] == b[0] for a, b in zip(args, next_args)):
                continue
            yield t, u, tuple(zip(args, next_args))


def demand(c, moves):
    """Update only the four ports whose products exchange operand tuples."""
    ports = {}
    for (i, t, k), (j, u, h) in moves:
        ports[i] = sorted((u, h) if s == (t, k) else s for s in c.ports[i])
        ports[j] = sorted((t, k) if s == (u, h) else s for s in c.ports[j])
    assert len(ports) == 4
    req = {r: [t * UNIT for t, k in items] for r, items in ports.items()}
    return ports, req


def stage(
    c, room, av, raws, req, rng, stats, limit, pref, mode, allow, delta, release_all
):
    """Try both orders. The first pair can claim either fixed or pooled capacity."""
    pairs = list(raws)
    rng.shuffle(pairs)
    for order in (pairs, pairs[::-1]):
        plans = {}
        edits = []

        def update(cells, step, *, edits=edits):
            book(room, cells, step)
            edits.append((cells, step))

        if release_all:
            for pair in order:
                for r in pair:
                    update(c.cells[r], 1)
        balance = delta
        for index, (i, j) in enumerate(order):
            if not release_all:
                for r in i, j:
                    update(c.cells[r], 1)
            # Favor a strict gain on the first matrix. Reverse the order if
            # the gain needs to come from the second matrix instead.
            required = not allow and not index
            credit = balance - int(not allow) if index else max(0, balance)
            costs = {i: c.cost[i] + credit, j: c.cost[j]}
            trial = SimpleNamespace(cost=costs, requests=req)
            av.refresh(room)
            out = team.route(
                room,
                trial,
                (i, j),
                stats,
                limit,
                pref,
                mode,
                rng,
                neutral=not required,
                availability=av,
            )
            if not out:
                break
            for r, row in zip((i, j), out, strict=True):
                plans[r] = row
                balance += c.cost[r] - row[0]
                update(row[2], -1)
        else:
            assert balance >= int(not allow)
            return plans, balance
        for cells, step in reversed(edits):
            book(room, cells, -step)
    return None


def attempt(
    c,
    room,
    av,
    t,
    u,
    moves,
    rng,
    stats,
    kind,
    limit,
    trials,
    allow,
    pref,
    mode,
    release_all,
):
    p, q = c.p.ops[t - 1], c.p.ops[u - 1]
    pairs = tuple((a[0], b[0]) for a, b in moves)
    ports, req = demand(c, moves)
    cross = kind == "cross"
    k, h = c.z[p.dest], c.z[q.dest]
    x, y = c.lives[p.dest][1], c.lives[q.dest][1]
    if cross:
        room[t:x, k] += 1
        room[u:y, h] += 1
        slots = placements(room, t, u, x, y, trials)
    else:
        slots = [(k + h, k, h)]
    for charge, z, w in slots:
        stats["placements"] += 1
        if cross:
            room[u:x, z] -= 1
            room[t:y, w] -= 1
        result = stage(
            c,
            room,
            av,
            pairs,
            req,
            rng,
            stats,
            limit,
            pref,
            mode,
            allow,
            k + h - charge,
            release_all,
        )
        if not result:
            if cross:
                room[u:x, z] += 1
                room[t:y, w] += 1
            continue
        plans, gain = result
        if cross:
            c.z[p.dest] = z
            c.z[q.dest] = w
            c.p.ops[t - 1] = core.Op(q.dest, "mul", p.src)
            c.p.ops[u - 1] = core.Op(p.dest, "mul", q.src)
        for r, (price, plan, cells, _) in plans.items():
            c.cost[r] = price
            c.cells[r] = cells
            c.plans[r] = plan
            c.requests[r] = req[r]
            c.ports[r] = ports[r]
        return plans, gain
    if cross:
        room[t:x, k] -= 1
        room[u:y, h] -= 1
    return None


def sweep(
    body,
    seed,
    kind="dot",
    width=32,
    count=0,
    neutral=0.2,
    pref=1,
    mode=0,
    limit=5,
    trials=2,
    release_all=False,
):
    rng = Random(seed)
    c = Library(body)
    before = core.assignment_score(c.p)
    room = np.ascontiguousarray(c.free, dtype=np.int16)
    candidates = list(offers(c, kind, width))
    rng.shuffle(candidates)
    av = Availability(room)
    stats = Counter(offers=len(candidates))
    touched = set()
    changed = {}
    events = []
    for t, u, moves in candidates:
        if t in touched or u in touched:
            continue
        stats["tested"] += 1
        result = attempt(
            c,
            room,
            av,
            t,
            u,
            moves,
            rng,
            stats,
            kind,
            limit,
            trials,
            rng.random() < neutral,
            pref,
            mode,
            release_all,
        )
        if result is not None:
            plans, gain = result
            touched.update((t, u))
            changed.update({r: c.plans[r] for r in plans})
            events.append((t, u, list(plans), gain))
            stats["gain"] += gain
            stats["better" if gain else "tied"] += 1
            if gain:
                print("gain", events[-1], stats["tested"], flush=True)
        if count and stats["tested"] >= count:
            break
    assert room[:, 1:].min() >= 0
    out = c.build(changed) if changed else body
    score = core.assignment_score(core.parse_ir(out))
    assert score == before - stats["gain"]
    return out, score, dict(stats), events


def run(key, tag, seed, kind, **opts):
    direction = "within a dot product" if kind == "dot" else "between distinct outputs"
    desc = f"Exchange terms {direction} and replan four changed inputs."
    return trial(key, tag, seed, sweep, desc, kind=kind, **opts)


if __name__ == "__main__":
    p = parser(__doc__, 32)
    p.add_argument("--kind", choices=["dot", "cross"], default="dot")
    p.add_argument("--release-all", action="store_true")
    run(**vars(p.parse_args()))
