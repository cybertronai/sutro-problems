"""Replan two inputs jointly after exchanging products that share an operand."""

from __future__ import annotations

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .. import team
from ..relay import Availability, book
from .transfer import parser, trial


def options(c, width, depth=0, late=False):
    """Offer product exchanges with distinct moved inputs and live results."""
    products = [
        (t, op, tuple(c.owner[v] for v in op.src))
        for t, op in enumerate(c.p.ops, 1)
        if op.code == "mul"
    ]
    if depth:
        from .delayed import handoffs

        chains = handoffs(c.p, c.lives, [op.dest for _, op, _ in products])
    for i, (t, p, raw) in enumerate(products):
        chain = chains[p.dest][: depth + 1] if depth else [p.dest]
        end = c.lives[chain[-1]][1]
        for j in range(i + 1, len(products)):
            u, _q, other = products[j]
            if u >= end or (width and u - t > width):
                break
            if raw[0] in other:
                a = 1
            elif raw[1] in other:
                a = 0
            else:
                continue
            b = 1 - other.index(raw[1 - a])
            assert raw[a] != other[b]
            pos = next(k for k, v in enumerate(chain) if c.lives[v][1] > u)
            if late and not pos:
                continue
            yield (t, a, raw[a]), (u, b, other[b]), chain[: pos + 1]


def placements(room, t, u, x, y, cap):
    """Try cheapest pairs of tiers for [u,x) and [t,y) with t<u<min(x,y)."""
    assert t < u < min(x, y)
    a = np.flatnonzero(room[u:x].min(axis=0) > 0).tolist()
    b = np.flatnonzero(room[t:y].min(axis=0) > 0).tolist()
    overlap = room[u : min(x, y)].min(axis=0)
    return sorted(
        (k + h, k, h)
        for k in a[: cap + 1]
        for h in b[: cap + 1]
        if k != h or overlap[k] >= 2
    )[:cap]


def rank_slots(room, segments, cap):
    """Choose input-independent tier costs for two products and rotated partials."""
    if len(segments) == 2:
        (_, u, x), (_, t, y) = segments
        return [(cost, (k, h)) for cost, k, h in placements(room, t, u, x, y, cap)]
    order = sorted(range(len(segments)), key=lambda i: segments[i][1] - segments[i][2])
    tiers = [0] * len(segments)
    options = []
    for j in order:
        _, a, b = segments[j]
        eligible = np.flatnonzero(room[a:b].min(axis=0) > 0).tolist()
        if not eligible:
            return []
        options.append(eligible)
    best = []

    def visit(i, bound):
        if i == len(order):
            best.append((bound, tuple(tiers)))
            best.sort()
            if len(best) > cap:
                best.pop()
            return
        j = order[i]
        _, a, b = segments[j]
        for z in options[i]:
            score = bound + z - options[i][0]
            if len(best) >= cap and score > best[-1][0]:
                break
            slots = room[a:b, z]
            if slots.min() <= 0:
                continue
            slots -= 1
            tiers[j] = z
            visit(i + 1, score)
            slots += 1

    visit(0, sum(row[0] for row in options))
    return best


def route(
    c,
    room,
    left,
    right,
    chain,
    rng,
    stats,
    limit,
    trials,
    allow,
    pref,
    mode,
    availability,
):
    t, a, i = left
    u, b, j = right
    p, q = c.p.ops[t - 1], c.p.ops[u - 1]
    x, y = c.lives[p.dest][1], c.lives[q.dest][1]
    assert c.lives[p.dest] == [t, x, 1] and c.lives[q.dest] == [u, y, 1]
    segments = [(p.dest, u, c.lives[chain[-1]][1]), (q.dest, t, y)]
    updates = {}
    if len(chain) > 1:
        for old, v in zip(chain, chain[1:] + chain[:1]):
            end = c.lives[old][1]
            op = c.p.ops[end - 1]
            assert op.code == "add" and old in op.src and v not in op.src
            args = tuple(v if z == old else z for z in op.src)
            updates[end] = core.Op(op.dest, "add", args)
            if v != p.dest:
                segments.append((v, c.lives[v][0], end))
    oldsum = sum(c.z[v] for v, _, _ in segments)
    iport = sorted([(u, b) if z == (t, a) else z for z in c.ports[i]])
    jport = sorted([(t, a) if z == (u, b) else z for z in c.ports[j]])
    ports = {i: iport, j: jport}
    req = {r: [t * UNIT for t, k in items] for r, items in ports.items()}
    cost = {i: c.cost[i], j: c.cost[j]}
    trial = SimpleNamespace(cost=cost, requests=req)
    for v, _, _ in segments:
        lo, hi, w = c.lives[v]
        assert w == 1
        room[lo:hi, c.z[v]] += 1
    for r in i, j:
        book(room, c.cells[r], 1)
    best = None
    for charge, tiers in rank_slots(room, segments, trials):
        stats["placements"] += 1
        cost[i] = c.cost[i] + oldsum - charge
        for (_, lo, hi), z in zip(segments, tiers, strict=True):
            room[lo:hi, z] -= 1
        if availability is not None:
            availability.refresh(room)
        paths = team.route(
            room,
            trial,
            (i, j),
            stats,
            limit,
            pref,
            mode,
            rng,
            neutral=allow and not best,
            availability=availability,
        )
        for (_, lo, hi), z in zip(segments, tiers, strict=True):
            room[lo:hi, z] += 1
        if not paths:
            continue
        gain = sum(cost.values()) - sum(item[0] for item in paths)
        best = (gain, tiers, paths)
        if gain > 0:
            break
    if best:
        gain, tiers, paths = best
        for (v, lo, hi), z in zip(segments, tiers, strict=True):
            room[lo:hi, z] -= 1
            c.z[v] = z
        for stamp, op in updates.items():
            c.p.ops[stamp - 1] = op
        c.p.ops[t - 1] = core.Op(q.dest, "mul", p.src)
        c.p.ops[u - 1] = core.Op(p.dest, "mul", q.src)
        for r, (price, plan, cells, _) in zip((i, j), paths, strict=True):
            c.cost[r] = price
            c.cells[r] = cells
            c.plans[r] = plan
            c.requests[r] = req[r]
            c.ports[r] = ports[r]
            book(room, cells, -1)
        return gain
    for v, _, _ in segments:
        lo, hi, _ = c.lives[v]
        room[lo:hi, c.z[v]] -= 1
    for r in i, j:
        book(room, c.cells[r], -1)
    return None


def sweep(
    body,
    seed,
    width=160,
    count=0,
    neutral=0.2,
    pref=1,
    mode=0,
    limit=5,
    trials=2,
    side="both",
    depth=0,
    late=False,
    fast=True,
):
    rng = Random(seed)
    c = Library(body)
    before = core.assignment_score(c.p)
    room = np.ascontiguousarray(c.free, dtype=np.int16)
    offers = list(options(c, width, depth, late))
    availability = Availability(room) if fast else None
    rng.shuffle(offers)
    stats = Counter(offers=len(offers))
    touched = set()
    changed = {}
    events = []
    for left, right, chain in offers:
        t, _, i = left
        u, _, j = right
        locks = {u, t}
        if len(chain) > 1:
            for v in chain:
                locks.update(c.lives[v][:2])
        if touched & locks:
            continue
        if side == "left" and i >= 256 or side == "right" and i < 256:
            continue
        stats["tested"] += 1
        gain = route(
            c,
            room,
            left,
            right,
            chain,
            rng,
            stats,
            limit,
            trials,
            rng.random() < neutral,
            pref,
            mode,
            availability,
        )
        if gain is not None:
            touched.update(locks)
            stats["late"] += int(len(chain) > 1)
            changed[i] = c.plans[i]
            changed[j] = c.plans[j]
            events.append((left, right, gain))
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


def run(key, tag, seed, **opts):
    desc = (
        "Exchange nearby products sharing one operand and replan both changed inputs."
    )
    return trial(key, tag, seed, sweep, desc, **opts)


if __name__ == "__main__":
    p = parser(__doc__, 160)
    p.add_argument("--side", choices=["both", "left", "right"], default="both")
    p.add_argument("--depth", type=int, default=0)
    p.add_argument("--late", action="store_true")
    p.add_argument("--no-fast", action="store_false", dest="fast")
    run(**vars(p.parse_args()))
