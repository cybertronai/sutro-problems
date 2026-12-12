"""Price and pack window rewrites, including their effects beyond both boundaries."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter

import highspy
import numpy as np

from matmul.compounding16 import archive
from matmul.compounding16.copies.pack import Pack
from matmul.compounding16.windows.search import OPS
from matmul.submissions.search_64431 import core

from .propose import WORK

U = 256


@dataclass
class Proposal:
    lo: int
    hi: int
    source: str
    index: int
    ops: list
    locks: set
    removed: set
    added: dict
    gain: float
    fixed: dict
    direct: int


class Frame:
    def __init__(self, body, rents):
        self.body = body
        self.p = p = core.parse_ir(body)
        self.n = n = len(p.assignment)
        self.old = [core.cost(p.assignment[i]) for i in range(n)]
        self.K = max(self.old)
        self.base = [(s * U, e * U, w) for s, e, w in core.lifetimes(p).values()]
        self.score = sum(z * w for z, (s, e, w) in zip(self.old, self.base))
        self.uses = [[] for _ in range(n)]
        for t, op in enumerate(p.ops, 1):
            for v in op.src:
                self.uses[v].append(t * U)
        for v in p.outputs:
            self.uses[v].append((len(p.ops) + 1) * U)
        assert all(self.uses)
        self.rent = np.zeros((len(p.ops) + 4, self.K + 1))
        for line in Path(rents).read_text().splitlines():
            k, t, z = line.split()
            if int(t) + 1 < len(self.rent) and int(k) <= self.K:
                self.rent[int(t) + 1, int(k)] += float(z)
        self.rent = self.rent.cumsum(axis=0)
        prefix = self.rent.tolist()

        @lru_cache(maxsize=300000)
        def price(s, e, w):
            left = prefix[(s + U - 1) // U]
            right = prefix[(e + U - 1) // U]
            return min(k * w + right[k] - left[k] for k in range(1, self.K + 1))

        self.price = price
        self.base_price = [price(*seg) for seg in self.base]

    def proposal(self, row, source, index):
        lo, hi, before, after, ops = row
        p = self.p
        lo_t = (lo - 511) * U
        hi_t = (hi - 511) * U
        width = hi - lo
        dead = set(range(lo, hi))
        old_in = {v for o in p.ops[lo - 512 : hi - 512] for v in o.src if v < lo}
        # Retain exact external IDs. Temporary IDs are local to the proposal.
        fresh = {}
        written = {}
        uses = defaultdict(list)
        fresh_ops = []
        fees = {}
        for j, (dest, code, x, y, z) in enumerate(ops):
            if dest >= self.n:
                fresh[dest] = self.n + len(fresh)
                dest = fresh[dest]
            src = tuple(fresh.get(v, v) for v in (x, y) if v >= 0)
            if not all(v < lo or v in written for v in src):
                raise ValueError("Invalid proposal dependency")
            t = lo_t + j * U * width // len(ops)
            for v in src:
                uses[v].append(t)
            assert dest not in written
            written[dest] = t
            fees[dest] = z
            fresh_ops.append(core.Op(dest, OPS[code], src))
        new_in = {v for v in uses if v < lo}
        claimed = dead | new_in | old_in
        removed = set()
        added = {}
        for v in claimed | written.keys():
            prior = v < self.n
            external = (
                [] if not prior else [s for s in self.uses[v] if s < lo_t or s >= hi_t]
            )
            reads = external + uses[v]
            if v >= lo and v not in written:
                if reads:
                    raise ValueError("Rewrite removed a live output")
                removed.add(v)
                continue
            if not reads:
                # The initial version leaves deleting external copies to the
                # input-tree solver to preserve the limited conflict domain.
                return None
            birth = written[v] if v >= lo else self.base[v][0]
            key = (birth, max(reads), len(reads))
            assert birth < min(reads)
            if prior and key == self.base[v]:
                continue
            if prior:
                removed.add(v)
            added[v] = key
        if not removed and not added:
            return None
        gain = sum(self.base_price[v] for v in removed) - sum(
            self.price(*x) for x in added.values()
        )
        fixed = {v: fees[v] for v, (s, e, w) in added.items() if v >= lo and e < hi_t}
        direct = sum(self.old[v] * self.base[v][2] for v in removed) - sum(
            (fixed[v] if v in fixed else self.old[v]) * seg[2]
            for v, seg in added.items()
        )
        return Proposal(
            lo,
            hi,
            source,
            index,
            fresh_ops,
            claimed,
            removed,
            added,
            gain,
            fixed,
            direct,
        )

    def filter(self, tags, limit, seed, slack, rank):
        rng = Random(seed)
        menus = {}
        counts = Counter()
        for tag in tags:
            data = json.loads((WORK / (tag + ".json")).read_text())
            if data["parent"] != self.sha:
                raise ValueError("Different parents")
            for j, row in enumerate(data["proposals"]):
                q = self.proposal(row, tag, j)
                counts["rows"] += 1
                if q is None:
                    continue
                counts["valid"] += 1
                if q.gain < -slack - 1e-8:
                    continue
                key = (tuple(sorted(q.removed)), tuple(sorted(q.added.values())))
                if key in menus:
                    continue
                menus[key] = q
                counts["improving"] += q.gain > 1e-7
        order = list(menus.values())
        rng.shuffle(order)
        counts["nominal_gain"] = sum(q.direct > 0 for q in order)
        if rank == "direct":
            order.sort(key=lambda q: -q.direct)
        elif rank == "mixed":
            order.sort(key=lambda q: -(q.direct + 0.12 * q.gain))
        elif rank == "price":
            order.sort(key=lambda q: -round(q.gain, 5))
        counts["distinct"] = len(order)
        if limit and len(order) > limit:
            head = (limit + 1) // 2
            order = order[:head] + rng.sample(order[head:], limit - head)
        print(
            "menu",
            dict(counts),
            "kept",
            len(order),
            "predicted",
            sum(q.gain for q in order),
            flush=True,
        )
        return order, counts


class Joint(Pack):
    """One binary selector per rewrite, one choice of tier per affected interval."""

    def __init__(self, frame, offers, tolerance=0, width=5, seed=1, fixed=False):
        self.frame = frame
        self.offers = offers
        self.h = h = highspy.Highs()
        h.setOptionValue("threads", 1)
        h.setOptionValue("output_flag", False)
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("presolve", "off")
        h.setOptionValue("random_seed", seed)
        locks = defaultdict(list)
        npl = self.np = len(offers)
        self.original = np.zeros(0, dtype=int)
        segments = frame.base.copy()
        pref = frame.old.copy()
        # A temporary is identified by its birth time and consumer interval.
        # Overlapping windows are mutually exclusive. Within one proposal
        # births are distinct, so a shared segment is never used twice.
        pool = {}
        locked = []
        self.refs = []
        row_idx = []
        col_idx = []
        coeff = []
        for i, q in enumerate(offers):
            for v in q.locks:
                locks[v].append(i)
            for v in q.removed:
                row_idx.append(v)
                col_idx.append(i)
                coeff.append(1.0)
            added = {}
            for v, seg in q.added.items():
                fixed_k = q.fixed.get(v) if fixed else None
                key = (v if v < frame.n else -1, seg, fixed_k)
                if key not in pool:
                    pool[key] = len(segments)
                    segments.append(seg)
                    pref.append(0)
                    if fixed_k is not None:
                        locked.append((pool[key], fixed_k))
                j = pool[key]
                row_idx.append(j)
                col_idx.append(i)
                coeff.append(-1.0)
                added[v] = j
            self.refs.append(added)
        self.start, self.end, self.weights = np.asarray(segments).T
        self.pref = np.array(pref)
        tiers = np.arange(1, frame.K + 1)
        red = (
            frame.rent[(self.end + U - 1) // U, 1:]
            - frame.rent[(self.start + U - 1) // U, 1:]
            + tiers * self.weights[:, None]
        )
        red -= red.min(axis=1, keepdims=True)
        allowed = (red <= tolerance + 1e-7) & (
            (self.pref[:, None] == 0) | (np.abs(tiers - self.pref[:, None]) <= width)
        )
        allowed |= self.pref[:, None] == tiers
        if locked:
            fixed_idx, assigned = np.array(locked).T
            allowed[fixed_idx] = False
            allowed[fixed_idx, assigned - 1] = True
        which, z = np.where(allowed)
        self.which = which
        self.k = z + 1
        self.vstart = self.start[which]
        self.vend = self.end[which]
        self.cost = np.r_[np.zeros(npl), self.weights[which] * self.k]
        n = len(self.cost)
        h.addCols(
            n,
            self.cost,
            np.zeros(n),
            np.full(n, highspy.kHighsInf),
            0,
            np.zeros(n + 1, np.int32),
            [],
            [],
        )
        rows = np.r_[np.array(row_idx, dtype=int), which]
        cols = np.r_[np.array(col_idx, dtype=int), npl + np.arange(len(which))]
        vals = np.r_[coeff, np.ones(len(which))]
        ix = np.argsort(rows, kind="stable")
        offsets = np.r_[0, np.bincount(rows, minlength=len(segments)).cumsum()]
        rhs = np.r_[np.ones(frame.n), np.zeros(len(segments) - frame.n)]
        h.addRows(len(segments), rhs, rhs, len(cols), offsets, cols[ix], vals[ix])
        conflicts = set(tuple(v) for v in locks.values() if len(v) > 1)
        if conflicts:
            ptr = np.r_[0, np.cumsum([len(x) for x in conflicts])]
            values = np.concatenate(list(conflicts))
            h.addRows(
                len(conflicts),
                np.full(len(conflicts), -highspy.kHighsInf),
                np.ones(len(conflicts)),
                len(values),
                ptr,
                values,
                np.ones(len(values)),
            )
        self.eq = len(conflicts) + len(segments)
        self.previous = npl + np.flatnonzero(self.pref[which] == self.k)
        self.times = np.unique(np.r_[self.start, self.end])
        self.a = np.searchsorted(self.times, self.vstart)
        self.b = np.searchsorted(self.times, self.vend)
        self.by = {k: np.flatnonzero(self.k == k) for k in range(1, frame.K + 1)}
        self.rows = []
        self.seen = set()
        self.cuts = {}
        self.hist = []
        self.seed_points = [
            (int(k), int(np.searchsorted(self.times, t * U, "right")) - 1)
            for t, k in zip(*np.where(np.diff(frame.rent, axis=0) > 1e-6))
        ]
        print(
            "joint",
            npl,
            "rewrites",
            len(conflicts),
            "conflicts",
            len(segments),
            "segments",
            n,
            "vars",
            flush=True,
        )

    def realize(self, x):
        if self.violations(x):
            raise ValueError("Capacity violated")
        tiers = {
            int(self.which[j]): int(self.k[j])
            for j in np.flatnonzero(x[self.np :] > 0.5)
        }
        p = self.frame.p
        n = self.frame.n
        z = {v: k for v, k in tiers.items() if v < n}
        next_id = n
        ops = []
        left = 512
        taken = []
        used = set()
        for i in sorted(
            np.flatnonzero(x[: self.np] > 0.5), key=lambda j: self.offers[j].lo
        ):
            q = self.offers[i]
            assert left <= q.lo and not (used & q.locks)
            used.update(q.locks)
            ops.extend(p.ops[left - 512 : q.lo - 512])
            mapping = {}
            for o in q.ops:
                if o.dest >= n:
                    mapping[o.dest] = next_id
                    next_id += 1
                ops.append(
                    core.Op(
                        mapping.get(o.dest, o.dest),
                        o.code,
                        tuple(mapping.get(v, v) for v in o.src),
                    )
                )
            for v, k in self.refs[i].items():
                z[mapping.get(v, v)] = tiers[k]
            taken.append([q.source, q.index, q.lo, q.hi, round(q.gain, 3)])
            left = q.hi
        ops.extend(p.ops[left - 512 :])
        out = core.Program(p.inputs, ops, p.outputs, {})
        out.assignment = core.color_tiers(out, z)
        score = core.assignment_score(out)
        assert score == round(self.cost @ x), (score, self.cost @ x)
        return core.emit(out), score, taken


def run(a):
    t0 = perf_counter()
    first = json.loads((WORK / (a.sources[0] + ".json")).read_text())
    body = archive.fetch(first["parent"]).decode()
    frame = Frame(body, a.rents)
    frame.sha = first["parent"]
    offers, counts = frame.filter(a.sources, a.limit, a.seed, a.slack, a.rank)
    m = Joint(frame, offers, a.tolerance, a.radius, a.seed, a.fixed)
    m.cut(m.seed_points)
    print("initialized", round(perf_counter() - t0, 3), "s", flush=True)
    x = m.optimize(t0 + a.seconds)
    report = dict(
        options=vars(a) | {"rents": str(a.rents)},
        parent=frame.sha,
        score=frame.score,
        history=m.hist,
        counts=counts,
    )
    if x is not None:
        report["relaxation"] = float(m.cost @ x)
        x = m.rounded(x, t0 + a.seconds)
    if x is not None:
        body, score, taken = m.realize(x)
        file = WORK / (a.tag + ".ir")
        file.write_text(body)
        report["chosen"] = taken
        print("selected", score, len(taken), "rewrites", flush=True)
        if a.archive:
            note = f"Combine {len(taken)} window rewrites with a whole-program allocation. {len(offers)} proposals, radius {a.radius}, run {a.tag}."
            report["result"] = archive.submit(
                body, frame.sha, "schedule", note, seconds=perf_counter() - t0
            )
        else:
            report["result"] = core.verify_ir(body)
        assert report["result"]["score"] == score
        print(report["result"], flush=True)
    report["elapsed"] = round(perf_counter() - t0, 3)
    (WORK / (a.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("rents", type=Path)
    p.add_argument("sources", nargs="+")
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--slack", type=float, default=0)
    p.add_argument("--tolerance", type=float, default=0)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--fixed", action="store_true")
    p.add_argument(
        "--rank", choices=("direct", "price", "mixed", "random"), default="price"
    )
    run(p.parse_args())
