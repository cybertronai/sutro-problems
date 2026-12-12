"""Generate dependency-safe clock and reduction variants for a classical 16×16 program."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from matmul.submissions.search_64431 import core

SEED = Path(__file__).resolve().parents[1] / "seeds/best_62036.ir"


@dataclass(frozen=True)
class Edit:
    op: str
    left: int
    right: int
    locks: tuple
    # Interval endpoints use 2*t for old instructions and 2*t+1 for inserted instructions.
    spans: tuple
    # Entries (instruction ID, new start time, new source IDs)
    ops: tuple


class Trace:
    def __init__(self, body, rents=None):
        self.body = body
        self.p = p = core.parse_ir(body)
        self.old = np.array([core.cost(a) for a in p.assignment.values()])
        self.n = len(p.ops) + 1
        self.max_tier = int(max(self.old))
        self.start, self.end, self.uses = np.array(
            list(core.lifetimes(p).values())
        ).T.tolist()
        self.start = [2 * x for x in self.start]
        self.end = [2 * x for x in self.end]
        self.op = {op.dest: op for op in p.ops}
        self.consumers = [[] for _ in self.start]
        self.owner = [-1] * len(self.start)
        for t, op in enumerate(p.ops, 1):
            for i, v in enumerate(op.src):
                self.consumers[v].append((2 * t, op.dest, i))
        for i, v in enumerate(p.outputs):
            self.consumers[v].append((2 * self.n, -1, i))
            self.owner[v] = i
        for op in reversed(p.ops):
            if op.code == "add":
                assert self.owner[op.dest] >= 0
                for v in op.src:
                    assert self.owner[v] < 0
                    self.owner[v] = self.owner[op.dest]
        assert all(self.consumers)
        assert all(
            op.code == "copy"
            or (
                op.code in ("add", "mul")
                and self.owner[op.dest] >= 0
                and self.uses[op.dest] == 1
            )
            for op in p.ops
        )
        self.cap = 2 * np.arange(self.max_tier + 1) - 1
        occ = np.zeros((self.max_tier + 1, 2 * self.n + 1), np.int32)
        np.add.at(occ, (self.old, self.start), 1)
        np.add.at(occ, (self.old, self.end), -1)
        self.free = self.cap[:, None] - occ.cumsum(axis=1)
        assert self.free[1:].min() >= 0
        self.price = np.zeros_like(occ)
        if rents:
            for l in Path(rents).read_text().splitlines():
                k, t, z = l.split()
                if int(k) <= self.max_tier and int(t) < self.n:
                    self.price[int(k), 2 * int(t) + 1] += round(float(z))
        self.pfx = self.price.cumsum(axis=1)
        self.score = int(self.old @ self.uses)

    def slides(self, radius=16, start=0, end=None, codes=None):
        start = 2 * start
        end = 2 * min(self.n - 1, end if end is not None else self.n - 1)
        for x in self.p.ops:
            if codes and x.code not in codes:
                continue
            v = x.dest
            t = self.start[v]
            if t < start or t > end:
                continue
            lo = max(start, max(self.start[a] for a in x.src), t - 2 * radius)
            hi = min(end, self.consumers[v][0][0] - 2, t + 2 * radius)
            if hi <= lo and lo in (t, t - 2):
                continue
            alt = [
                max((s for s, src, _ in self.consumers[u] if src != v), default=0)
                for u in x.src
            ]
            for j in range(lo, hi + 1, 2):
                if j in (t, t - 2):
                    continue
                new = j + 1
                spans = [(v, new, self.end[v])]
                for a, pred in zip(x.src, alt):
                    e = max(new, pred)
                    if e != self.end[a]:
                        spans.append((a, self.start[a], e))
                yield Edit(
                    x.code,
                    min(new, t),
                    max(new, t),
                    (*x.src, v, -new),
                    tuple(spans),
                    ((v, new, x.src),),
                )

    def reassociate(self):
        groups = defaultdict(list)
        for x in self.p.ops:
            if x.code != "add":
                continue
            v = x.dest
            t = self.start[v]
            for a in groups[self.owner[v]]:
                r = self.start[a.dest]
                for i, u in enumerate(a.src):
                    for j, w in enumerate(x.src):
                        if self.start[w] >= r:
                            continue
                        sa = list(a.src)
                        sx = list(x.src)
                        sa[i], sx[j] = w, u
                        yield Edit(
                            "tree",
                            r,
                            t,
                            (*a.src, *x.src, v, a.dest),
                            ((u, self.start[u], t), (w, self.start[w], r)),
                            ((v, t, tuple(sx)), (a.dest, r, tuple(sa))),
                        )
            groups[self.owner[v]].append(x)

    def build(self, changes, tiers):
        ops = {v: (self.start[v], op) for v, op in self.op.items()}
        locks = set()
        for edit in changes:
            if any(k in locks for k in edit.locks):
                raise ValueError("overlapping edits")
            locks.update(edit.locks)
            for v, t, src in edit.ops:
                ops[v] = (t, core.Op(v, self.op[v].code, src))
        p = core.Program(
            self.p.inputs, [op for t, op in sorted(ops.values())], self.p.outputs, {}
        )
        p.assignment = core.color_tiers(p, tiers)
        return core.emit(p)


class Price:
    def __init__(self, tr, cap=0):
        self.tr = tr
        self.prefix = tr.pfx.tolist()
        self.z = tr.max_tier
        self.old = tr.old.tolist()
        self.slack = np.cumsum(tr.free <= 0, axis=1).tolist() if cap else None
        self.rate = lru_cache(None)(self._rate)
        self.base = [self.rate(s, e, w) for s, e, w in zip(tr.start, tr.end, tr.uses)]

    def _rate(self, s, e, w):
        return min(
            k * w + self.prefix[k][e] - self.prefix[k][s] for k in range(1, self.z + 1)
        )

    def gain(self, x):
        return sum(
            self.base[v] - self.rate(s, e, self.tr.uses[v]) for v, s, e in x.spans
        )


if __name__ == "__main__":
    tr = Trace(SEED.read_text(), SEED.with_suffix(".rents"))
    price = Price(tr)
    for it in (tr.reassociate(), tr.slides(16)):
        stats = defaultdict(Counter)
        top = defaultdict(list)
        for x in it:
            gain = price.gain(x)
            stats[x.op][gain] += 1
            if gain > 0:
                top[x.op].append((gain, x))
        for op, s in stats.items():
            print(op, sum(s.values()), sum(v for k, v in s.items() if k > 0), s)
            for g, x in sorted(top[op], reverse=True, key=lambda a: a[0])[:3]:
                print(g, x)
