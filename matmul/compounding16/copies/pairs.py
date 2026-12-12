"""Exchange products while transporting their input captures and reassigning readers."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from matmul.compounding16 import archive
from matmul.compounding16.schedule.wide import Frame, Joint, U
from matmul.submissions.search_64431 import core

from .menus import WORK
from .project import current


@dataclass
class Edit:
    supplier: int
    changes: dict
    removed: set
    added: dict
    gain: float
    direct: int


@dataclass
class Pair:
    source: str
    changes: dict
    locks: set
    removed: set
    added: dict
    gain: float
    direct: int


class MatchFrame(Frame):
    def __init__(self, body, rents):
        super().__init__(body, rents)
        self.owner = list(range(512))
        self.alias = [[i] for i in range(512)]
        self.parent = {}
        self.reads = [[] for _ in range(self.n)]
        self.products = []
        self.by_dot = defaultdict(list)
        self.operands = {}
        for op in self.p.ops:
            assert op.dest == len(self.owner)
            if op.code == "copy":
                owner = self.owner[op.src[0]]
                assert owner >= 0
                self.parent[op.dest] = op.src[0]
                self.alias[owner].append(op.dest)
                self.owner.append(owner)
            else:
                self.owner.append(-1)
                if op.code == "mul":
                    v = op.dest
                    self.products.append(v)
                    a, b = sorted(op.src, key=self.owner.__getitem__)
                    ar, br = self.owner[a], self.owner[b]
                    assert ar < 256 <= br and ar % 16 == (br - 256) // 16
                    self.operands[v] = (a, b)
                    self.by_dot[ar // 16, br % 16].append(v)
                    self.reads[a].append(self.base[v][0])
                    self.reads[b].append(self.base[v][0])

    def adjust(self, source, old, new, offset):
        """Try retaining, advancing or delaying a capture chain plus changing its source."""
        raw = self.owner[source]
        nodes = self.alias[raw]
        move = {}

        def evaluate(s):
            requested = {v: self.reads[v].copy() for v in nodes}
            requested[source].remove(old)
            requested[s].append(new)
            dropped = set()
            updates = {}
            added = {}
            for v in reversed(nodes):
                times = requested[v]
                if not times:
                    assert v != raw
                    dropped.add(v)
                    updates[v] = None
                    continue
                a = move.get(v, self.base[v][0])
                if a >= min(times):
                    return
                if v != raw:
                    requested[self.parent[v]].append(a)
                entry = (a, max(times), len(times))
                if entry == self.base[v]:
                    continue
                if a != self.base[v][0]:
                    updates[v] = (a, self.p.ops[v - 512])
                added[v] = entry
            removed = dropped | added.keys()
            gain = sum(self.base_price[v] for v in removed) - sum(
                self.price(*x) for x in added.values()
            )
            direct = sum(self.old[v] * self.base[v][2] for v in removed) - sum(
                self.old[v] * x[2] for v, x in added.items()
            )
            return Edit(s, updates, removed, added, gain, direct)

        variants = []
        for s in nodes:
            move.clear()
            if self.base[s][0] < new:
                q = evaluate(s)
                if q:
                    variants.append(q)
            if s == raw:
                continue
            if self.base[s][0] < new and (s != source or new < old):
                continue
            t = new - offset
            v = s
            move[v] = t
            while self.base[self.parent[v]][0] >= t:
                v = self.parent[v]
                t -= 1
                move[v] = t
            q = evaluate(s)
            if q:
                variants.append(q)
        variants.sort(
            key=lambda q: (-q.gain, len(q.removed), len(q.changes), -q.direct)
        )
        return variants

    def relocate(self, p, new):
        if self.base[p][1] <= new:
            return None
        return {}, {p}, {p: (new, *self.base[p][1:])}

    def exchange(self, p, q, dot, offset, variants):
        t = self.base[p][0]
        u = self.base[q][0]
        assert t < u
        left, right = self.operands[p], self.operands[q]
        left_args = list(right)
        right_args = list(left)
        locks = {p, q}
        removed = set()
        added = {}
        sums = {}
        if not dot:
            moved = self.relocate(p, u)
            if moved is None:
                return
            sums, removed, added = moved
            locks.update(removed)
            locks.update(sums)
            removed.add(q)
            added[q] = (t, *self.base[q][1:])
        gain = sum(self.base_price[v] for v in removed) - sum(
            self.price(*x) for x in added.values()
        )
        choices = []
        for side in range(2):
            a, b = left[side], right[side]
            if self.owner[a] == self.owner[b]:
                left_args[side] = a
                right_args[side] = b
            else:
                locks.update([-1 - self.owner[a], -1 - self.owner[b]])
                gap = offset if side == 0 else U - offset
                choices.append((False, side, self.adjust(a, t, u, gap)))
                choices.append((True, side, self.adjust(b, u, t, gap)))
        if any(not opts for _, _, opts in choices):
            return
        kinds = "dot" if dot else ("shared" if len(choices) == 2 else "swap")
        if sums:
            kinds = "defer"
        selectors = [[-1, 0]]
        for k, (_, _, opts) in enumerate(choices):
            for j in range(1, min(variants, len(opts))):
                selectors.append((k, j))
        for alt, index in selectors:
            updates = sums.copy()
            rem = removed.copy()
            add = added.copy()
            saving = gain
            direct = 0
            for k, (first, side, opts) in enumerate(choices):
                entry = opts[index if k == alt else 0]
                if first:
                    left_args[side] = entry.supplier
                else:
                    right_args[side] = entry.supplier
                updates.update(entry.changes)
                rem.update(entry.removed)
                add.update(entry.added)
                saving += entry.gain
                direct += entry.direct
            l, r = (p, q) if dot else (q, p)
            updates[l] = (t, core.Op(l, "mul", tuple(left_args)))
            updates[r] = (u, core.Op(r, "mul", tuple(right_args)))
            yield Pair(kinds, updates, locks, rem, add, saving, direct)

    def trials(self, kind, radius):
        if kind == "dot":
            for group in self.by_dot.values():
                for p, q in combinations(group, 2):
                    if not radius or self.base[q][0] - self.base[p][0] <= radius * U:
                        yield p, q, True
            return
        for i, p in enumerate(self.products):
            start, end, _ = self.base[p]
            left = self.operands[p]
            for j in range(i + 1, len(self.products)):
                q = self.products[j]
                u = self.base[q][0]
                if u >= end or (radius and u - start > radius * U):
                    break
                if kind == "shared" and not any(
                    self.owner[a] == self.owner[b]
                    for a, b in zip(left, self.operands[q])
                ):
                    continue
                yield p, q, False

    def proposals(self, a):
        return self.collect(a, "pairs", self.trials(a.kind, a.radius), self.exchange)

    def collect(self, a, label, candidates, expand):
        rng = Random(a.seed)
        items = list(candidates)
        rng.shuffle(items)
        counts = Counter({label: len(items)})
        offers = {}
        for args in items[: a.samples]:
            for o in expand(*args, rng.choice([48, 192]), a.variants):
                counts["assessed"] += 1
                if o.gain < -a.slack - 1e-8:
                    continue
                key = (tuple(sorted(o.removed)), tuple(sorted(o.added.items())))
                if key in offers:
                    continue
                offers[key] = o
                counts[o.source] += 1
                if o.gain > 1e-7:
                    counts["promising"] += 1
        ranked = sorted(offers.values(), key=lambda q: -(q.gain + a.bias * q.direct))
        head = (a.limit + 1) // 2
        tail = ranked[head:]
        keep = ranked[:head] + rng.sample(tail, min(len(tail), a.limit - head))
        print(label, dict(counts), "kept", len(keep), flush=True)
        return keep


class Match(Joint):
    def realize(self, x):
        if self.violations(x):
            raise ValueError("Capacity violated")
        tiers = {
            int(self.which[j]): int(self.k[j])
            for j in np.flatnonzero(x[self.np :] > 0.5)
        }
        f = self.frame
        assigned = {v: z for v, z in tiers.items() if v < f.n}
        changed = {}
        locked = set()
        stats = Counter()
        for i in np.flatnonzero(x[: self.np] > 0.5):
            q = self.offers[i]
            assert not (locked & q.locks)
            locked.update(q.locks)
            changed.update(q.changes)
            stats[q.source] += 1
            for v, j in self.refs[i].items():
                assigned[v] = tiers[j]
        sequence = []
        for op in f.p.ops:
            row = changed.get(op.dest, (f.base[op.dest][0], op))
            if row is not None:
                sequence.append(row)
        assert len({t for t, op in sequence}) == len(sequence)
        p = core.Program(
            f.p.inputs, [op for t, op in sorted(sequence)], f.p.outputs, {}
        )
        p.assignment = core.color_tiers(p, assigned)
        score = core.assignment_score(p)
        assert score == round(self.cost @ x), (score, self.cost @ x)
        return core.emit(p), score, dict(stats)


def run(a):
    t0 = perf_counter()
    d = WORK / a.tag
    d.mkdir(exist_ok=True, parents=True)
    with archive.connect(True) as db:
        sha = (
            archive.identify(db, a.parent)
            if a.parent
            else db.execute(
                "SELECT sha FROM programs ORDER BY score,seq LIMIT 1"
            ).fetchone()[0]
        )
    parent = d / "parent.ir"
    parent.write_bytes(archive.fetch(sha))
    rent = d / "parent.rents"
    source = current(sha, parent, rent)
    if a.kind.startswith("push-"):
        from .slide import SlideFrame

        frame = SlideFrame(parent.read_text(), rent)
        unit = "products"
    elif a.kind in ("defer", "late-shared"):
        from .delayed import LateFrame

        frame = LateFrame(parent.read_text(), rent)
        unit = "pairs"
    elif a.kind in ("shared", "dot", "swap"):
        frame = MatchFrame(parent.read_text(), rent)
        unit = "pairs"
    else:
        from .cycles import CycleFrame

        frame = CycleFrame(parent.read_text(), rent)
        unit = "cycles"
    print(a.tag, sha[:16], frame.score, flush=True)
    offers = frame.proposals(a)
    report = {"options": vars(a), "parent": sha, "prices": str(source)}
    if offers:
        m = Match(frame, offers, a.tol, a.width, a.seed)
        if a.bonus:
            ids = np.flatnonzero(m.cost)
            m.h.addRow(-np.inf, frame.score + a.extra, len(ids), ids, m.cost[ids])
            m.eq += 1
        m.cut(m.seed_points)
        m.initialize(a.penalty)
        if a.bonus:
            bonus = a.bonus * np.random.default_rng(a.seed).uniform(0.65, 1.35, m.np)
            m.h.changeColsCost(m.np, np.arange(m.np), a.penalty - bonus)
        print("setup", round(perf_counter() - t0, 2), "s", flush=True)
        x = m.optimize(t0 + a.seconds)
        if x is not None:
            x = m.rounded(x, t0 + a.seconds)
        if x is not None:
            body, score, tags = m.realize(x)
            (d / "result.ir").write_text(body)
            msg = (
                f"Exchange products and move their input captures. Changed {sum(tags.values())} {unit} "
                f"of type {a.kind}, seed {a.seed}."
            )
            if a.bonus and a.extra:
                msg += f" Allow up to {a.extra} extra reads to encourage new schedules."
            report["receipt"] = archive.submit(
                body, sha, "copies", msg, seconds=perf_counter() - t0
            )
            report["changes"] = tags
            print(score, tags, report["receipt"], flush=True)
        report["history"] = m.hist
    report["elapsed"] = perf_counter() - t0
    (d / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("elapsed", report["elapsed"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--parent")
    p.add_argument("--seed", type=int, default=919)
    p.add_argument(
        "--kind",
        choices=[
            "shared",
            "dot",
            "swap",
            "triad",
            "quad",
            "ring",
            "cluster",
            "rect",
            "defer",
            "late-shared",
            "push-earlier",
            "push-later",
            "push-both",
            "push-end",
            "push-tight",
            "push-slide",
            "push-stretch",
            "push-split",
        ],
        default="shared",
    )
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--tol", type=float, default=0)
    p.add_argument("--radius", type=int, default=128)
    p.add_argument("--slack", type=float, default=2)
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--limit", type=int, default=2500)
    p.add_argument("--bias", type=float, default=0)
    p.add_argument("--penalty", type=float, default=0.00005)
    p.add_argument("--bonus", type=float, default=0)
    p.add_argument("--extra", type=int, default=3)
    p.add_argument("--seconds", type=int, default=75)
    run(p.parse_args())
