"""Combine independent index transpositions at many cuts with global tier fitting."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from matmul.compounding16 import archive
from matmul.submissions.search_64431 import core

from .reduced import Repriced
from .wide import WORK, Frame, U


@dataclass
class Swap:
    axis: str
    i: int
    j: int
    cut: int
    pairs: list
    locks: set
    removed: set
    added: dict
    gain: float
    direct: int
    fixed: dict = field(default_factory=dict)

    def brief(self):
        return [
            self.axis,
            self.i,
            self.j,
            self.cut,
            len(self.pairs),
            self.gain,
            self.direct,
        ]


def symbol_table(p):
    """A raw input has a singleton symbol. A partial sum records its dot and k mask."""
    symbols = list(range(512))
    for op in p.ops:
        assert op.dest == len(symbols)
        if op.code == "copy":
            z = symbols[op.src[0]]
            assert z < 512
        elif op.code == "mul":
            x, y = sorted(symbols[v] for v in op.src)
            i, k = divmod(x, 16)
            h, j = divmod(y - 256, 16)
            assert k == h
            z = ((512 + 16 * i + j) << 16) | (1 << k)
        else:
            x, y = (symbols[v] for v in op.src)
            assert op.code == "add" and x >> 16 == y >> 16 and not (x & y & 65535)
            z = x | y
        symbols.append(z)
    assert all(symbols[v] == ((512 + j) << 16 | 65535) for j, v in enumerate(p.outputs))
    return symbols


def swap_symbol(x, axis, i, j):
    def f(k):
        return i if k == j else j if k == i else k

    if x < 256:
        r, k = divmod(x, 16)
        return 16 * f(r) + k if axis == "r" else 16 * r + f(k) if axis == "k" else x
    if x < 512:
        k, c = divmod(x - 256, 16)
        return 256 + (
            16 * f(k) + c if axis == "k" else 16 * k + f(c) if axis == "c" else x - 256
        )
    r, c = divmod((x >> 16) - 512, 16)
    m = x & 65535
    if axis == "k":
        if ((m >> i) ^ (m >> j)) & 1:
            m ^= (1 << i) | (1 << j)
    elif axis == "r":
        r = f(r)
    elif axis == "c":
        c = f(c)
    return ((512 + 16 * r + c) << 16) | m


class Exchange:
    def __init__(self, frame):
        self.frame = f = frame
        self.symbols = symbol_table(f.p)
        self.by = defaultdict(list)
        for v, s in enumerate(self.symbols):
            self.by[s].append(v)
        self.final = set(f.p.outputs)
        self.counts = Counter()
        self.seen = set()
        self.times = [[t // U for t in reads] for reads in f.uses]

    def enumerate(self, axes="rck", keep_empty=False):
        for axis in axes:
            for i, j in combinations(range(16), 2):
                yield from self.swaps(axis, i, j, keep_empty)

    def swaps(self, axis, i, j, keep_empty):
        f = self.frame
        events = defaultdict(list)
        peer = {}
        for symbol, vs in self.by.items():
            dest = swap_symbol(symbol, axis, i, j)
            if symbol == dest:
                continue
            peer[symbol] = dest
            for v in vs:
                if v in self.final:
                    # Final values live through exit. No wire needs changing if
                    # both results already exist, but both must be present.
                    events[f.base[v][0] // U].append((symbol, v, 1))
                    continue
                events[f.base[v][0] // U].append((symbol, v, 1))
                events[self.times[v][-1]].append((symbol, v, -1))
                for t in self.times[v][:-1]:
                    events[t]
        live = defaultdict(set)
        mismatch = 0
        singles = set()
        for cut in sorted(events):
            for token, v, delta in events[cut]:
                other = peer[token]
                a, b = live[token], live[other]
                mismatch -= len(a) != len(b)
                if delta == 1:
                    a.add(v)
                else:
                    a.remove(v)
                mismatch += len(a) != len(b)
                name = min(token, other)
                if a and b and v not in self.final:
                    singles.add(name)
                elif not a or not b:
                    singles.discard(name)
            if mismatch or not singles or not cut:
                continue
            self.counts["symmetric"] += 1
            buckets = [(live[t], live[peer[t]]) for t in sorted(singles)]
            for reverse in range(1 + any(len(a) > 1 for a, b in buckets)):
                pairs = []
                for a, b in buckets:
                    if len(a) == 1:
                        pairs.append((next(iter(a)), next(iter(b))))
                    else:
                        pairs.extend(zip(sorted(a), sorted(b, reverse=bool(reverse))))
                q = self.offer(axis, i, j, cut, pairs, keep_empty)
                if q is not None:
                    yield q

    def offer(self, axis, i, j, cut, pairs, keep_empty):
        f = self.frame
        changed = {}
        locked = set()
        for x, y in pairs:
            assert x not in self.final and y not in self.final
            locked.update((x, y))
            # Both definitions remain live through the cut. Exchange all
            # their remaining readers, accounting for any earlier reads.
            nx = bisect_right(self.times[x], cut)
            ny = bisect_right(self.times[y], cut)
            sx, ex, wx = f.base[x]
            sy, ey, wy = f.base[y]
            if ex != ey or wx - nx != wy - ny:
                changed[x] = (sx, ey, nx + wy - ny)
                changed[y] = (sy, ex, ny + wx - nx)
        signature = tuple(sorted(changed.items()))
        if not keep_empty and (not signature or signature in self.seen):
            return
        self.seen.add(signature)
        gain = sum(f.base_price[v] - f.price(*seg) for v, seg in changed.items())
        direct = sum(f.old[v] * (f.base[v][2] - seg[2]) for v, seg in changed.items())
        self.counts["distinct"] += 1
        self.counts["predicted_gain"] += gain > 1e-8
        self.counts["direct_gain"] += direct > 0
        self.counts["neutral"] += abs(gain) < 1e-8
        return Swap(axis, i, j, cut, pairs, locked, set(changed), changed, gain, direct)

    def build(self, swaps, tiers):
        p = self.frame.p
        outputs = list(p.outputs)
        replace = {}
        # A change after cut t applies to every later operation. Applying
        # several changes in reverse time order preserves the earlier prefix.
        for q in sorted(swaps, key=lambda x: -x.cut):
            for v, w in q.pairs:
                assert v not in replace and w not in replace
                replace[v] = (q.cut, w)
                replace[w] = (q.cut, v)
            # If a result was already complete at this cut, both final wires
            # are immobile. Otherwise relabel the two pending output positions.
            if q.axis == "k":
                continue
            for h in range(16):
                a, b = (
                    (16 * q.i + h, 16 * q.j + h)
                    if q.axis == "r"
                    else (16 * h + q.i, 16 * h + q.j)
                )
                if p.outputs[a] - 511 <= q.cut:
                    assert p.outputs[b] - 511 <= q.cut
                    continue
                assert p.outputs[b] - 511 > q.cut
                outputs[a], outputs[b] = outputs[b], outputs[a]

        def wire(v, t):
            z = replace.get(v)
            return z[1] if z and t > z[0] else v

        ops = [
            core.Op(o.dest, o.code, tuple(wire(v, t) for v in o.src))
            for t, o in enumerate(p.ops, 1)
        ]
        out = core.Program(p.inputs, ops, tuple(outputs), {})
        symbol_table(out)
        out.assignment = core.color_tiers(out, tiers)
        return out


class Compose(Repriced):
    def realize_group(self, x, ex):
        if self.violations(x):
            raise ValueError("Capacity violated")
        tiers = {
            int(self.which[j]): int(self.k[j])
            for j in np.flatnonzero(x[self.np :] > 0.5)
        }
        z = {v: k for v, k in tiers.items() if v < self.frame.n}
        chosen = []
        for i in np.flatnonzero(x[: self.np] > 0.5):
            for v, k in self.refs[i].items():
                z[v] = tiers[k]
            chosen.append(self.offers[i])
        out = ex.build(chosen, z)
        score = core.assignment_score(out)
        assert score == round(self.cost @ x), (score, self.cost @ x)
        return core.emit(out), score, chosen


def run(a):
    t0 = perf_counter()
    body = archive.fetch(a.parent)
    f = Frame(body.decode(), a.rents)
    ex = Exchange(f)
    opts = [q for q in ex.enumerate(a.axes) if q.gain >= -a.slack - 1e-8]
    rng = Random(a.seed)
    rng.shuffle(opts)
    if a.rank == "price":
        opts.sort(key=lambda q: -round(q.gain, 6))
    elif a.rank == "direct":
        opts.sort(key=lambda q: -q.direct)
    elif a.rank == "mixed":
        opts.sort(key=lambda q: -q.direct - 0.25 * q.gain)
    if a.limit and len(opts) > a.limit:
        n = a.limit // 2
        opts = opts[:n] + rng.sample(opts[n:], a.limit - n)
    print(
        "screen",
        dict(ex.counts),
        "kept",
        len(opts),
        "top",
        [q.brief() for q in opts[:3]],
        "seconds",
        round(perf_counter() - t0, 2),
        flush=True,
    )
    report = dict(
        options=vars(a) | {"rents": str(a.rents)},
        parent=sha256(body).hexdigest(),
        score=f.score,
        counts=ex.counts,
    )
    if not opts or a.scan_only:
        (WORK / (a.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        return
    m = Compose(f, opts, a.tolerance, a.radius, a.seed)
    m.seed([rng.uniform(0.5, 1.5) * a.bonus for _ in opts], a.penalty, a.warm)
    x = m.optimize(t0 + a.seconds)
    report["history"] = m.hist
    if x is not None:
        report["relaxation"] = float(m.cost @ x)
        x = m.rounded(x, t0 + a.seconds)
    if x is not None:
        ir, score, chosen = m.realize_group(x, ex)
        (WORK / (a.tag + ".ir")).write_text(ir)
        report["chosen"] = [q.brief() for q in chosen]
        print("selected", score, len(chosen), "permutations", flush=True)
        if a.archive:
            counts = Counter(q.axis for q in chosen)
            note = f"Match row, column and k-index permutations at distinct cuts, refitting address tiers. Chose {counts['r']} row, {counts['c']} column and {counts['k']} k swaps."
            report["result"] = archive.submit(
                ir, a.parent, "schedule", note, seconds=perf_counter() - t0
            )
        else:
            report["result"] = core.verify_ir(ir)
        assert report["result"]["score"] == score
        print(report["result"], flush=True)
    report["elapsed"] = round(perf_counter() - t0, 3)
    (WORK / (a.tag + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("parent")
    p.add_argument("rents", type=Path)
    p.add_argument(
        "--rank", choices=["price", "direct", "mixed", "random"], default="price"
    )
    p.add_argument("--axes", default="rck")
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--limit", type=int, default=1200)
    p.add_argument("--slack", type=float, default=0)
    p.add_argument("--tolerance", type=float, default=0)
    p.add_argument("--seed", type=int, default=35)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument(
        "--warm", choices=["cold", "primal", "dual", "priced"], default="priced"
    )
    p.add_argument("--penalty", type=float, default=0.0)
    p.add_argument("--bonus", type=float, default=0.0001)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--scan-only", action="store_true")
    run(p.parse_args())
