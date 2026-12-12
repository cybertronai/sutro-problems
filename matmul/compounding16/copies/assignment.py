"""Fit arbitrary permutations of row, column or inner indices across input clusters."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from .. import archive
from .menus import WORK, load_rent
from .pack import Pack
from .project import current


@dataclass
class Assignment:
    i: int
    j: int
    wires: list
    segments: list

    @property
    def births(self):
        return [a for a, *_ in self.segments]

    def intervals(self, _):
        return self.segments


class Panels:
    """Connect independently chosen prefix and suffix trees at a single live copy."""

    def __init__(self, c, axis, band=10, panel=8, late=False):
        self.c = c
        self.axis = axis
        self.band = band
        self.panel = panel
        self.cut = {}
        self.pre = {}
        self.after = {}
        self.link = {}
        uses = defaultdict(list)
        columns = defaultdict(dict)
        for t, op in enumerate(c.p.ops, 1):
            for v in op.src:
                uses[v].append(t)
            if op.code == "mul":
                left, right = sorted(c.owner[v] for v in op.src)
                columns[left][t] = right % 16
                columns[right][t] = left // 16
        nodes = defaultdict(list)
        for v, r in enumerate(c.owner):
            if r >= 0:
                nodes[r].append(v)
        for r, rows in columns.items():
            if r < 256:
                is_after = lambda j: j >= panel
            elif r % 16 < panel:
                is_after = lambda i: i >= band
            else:
                is_after = lambda i: i < band
            a = max(t for t, x in rows.items() if not is_after(x))
            b = min(t for t, x in rows.items() if is_after(x))
            if a >= b:
                continue
            points = {a, b - 1}
            for v in nodes[r]:
                points.update(t for t in c.lives[v][:2] if a <= t < b)
            for cut in sorted(points, reverse=late):
                live = [v for v in nodes[r] if c.lives[v][0] <= cut < c.lives[v][1]]
                if len(live) != 1:
                    continue
                v = live[0]
                self.link[r] = v
                self.cut[v] = cut
                self.pre[v] = sum(t <= cut for t in uses[v])
                self.after[v] = [t for t in uses[v] if t > cut]
                break
        if axis == "ar":
            groups = {i: [16 * i + k for k in range(16)] for i in range(16)}
        elif axis == "ak":
            groups = {k: [16 * i + k for i in range(16)] for k in range(16)}
        elif axis == "bk":
            groups = {k: [256 + 16 * k + j for j in range(16)] for k in range(16)}
        elif axis == "bc":
            groups = {j: [256 + 16 * k + j for k in range(16)] for j in range(panel)}
        elif axis == "bd":
            groups = {
                j: [256 + 16 * k + j for k in range(16)] for j in range(panel, 16)
            }
        else:
            raise ValueError(axis)
        self.groups = {
            i: [self.link[r] for r in group]
            for i, group in groups.items()
            if all(r in self.link for r in group)
        }
        self.cells = {v for group in self.groups.values() for v in group}

    def join(self, i, j):
        wires = []
        segments = []
        c = self.c
        for k, (v, w) in enumerate(zip(self.groups[i], self.groups[j], strict=True)):
            # Right-hand columns in the second panel visit row bands in
            # reverse order. A row-specific k permutation therefore relabels
            # the prefix on this side and reconnects the suffix in reverse.
            if self.axis == "bk" and k >= self.panel:
                v, w = w, v
            lo = c.lives[v][0]
            if lo >= self.after[w][0]:
                return
            hi = self.after[w][-1]
            segments.append(
                (lo * UNIT, hi * UNIT, c.z[v], self.pre[v] + len(self.after[w]))
            )
            wires.append((v, w))
        assert len({b for a, b, z, w in segments}) == len(wires)
        return Assignment(i, j, wires, segments)

    def rewire(self, links):
        c = self.c
        mapping = {}
        ins = list(c.p.inputs)
        outs = list(c.p.outputs)
        for q in links:
            i, j = q.i, q.j
            for v, w in q.wires:
                assert w not in mapping
                mapping[w] = v
            if self.axis == "ar":
                for col in range(self.panel, 16):
                    outs[16 * i + col] = c.p.outputs[16 * j + col]
            if self.axis in ("ak", "bk"):
                for col in range(self.panel, 16):
                    ins[256 + 16 * i + col] = 256 + 16 * j + col
            if self.axis == "bk":
                for row in range(self.band, 16):
                    ins[16 * row + i] = 16 * row + j
            if self.axis in ("bc", "bd"):
                rows = range(self.band, 16) if self.axis == "bc" else range(self.band)
                for row in rows:
                    outs[16 * row + i] = c.p.outputs[16 * row + j]
        assert mapping.keys() == set(mapping.values()) == self.cells
        ops = []
        for t, op in enumerate(c.p.ops, 1):
            args = tuple(
                mapping[v] if v in mapping and t > self.cut[v] else v for v in op.src
            )
            ops.append(core.Op(op.dest, op.code, args))
        return core.Program(tuple(ins), ops, tuple(outs), {})


class Reassign(Pack):
    def __init__(self, layout, rent, tol, width, seed, bonus=0, penalty=0.00005):
        self.layout = layout
        c = layout.c
        choices = []
        for i in layout.groups:
            opts = [(0, "original", layout.join(i, i))]
            for j in layout.groups:
                if i == j:
                    continue
                q = layout.join(i, j)
                if q is not None:
                    opts.append((0, "link", q))
            choices.append(opts)
        owner = [0 if v in layout.cells else -1 for v in range(len(c.z))]
        ctx = SimpleNamespace(
            p=c.p,
            owner=owner,
            z=c.z,
            lives=c.lives,
            K=c.K,
            requests=[None] * len(choices),
        )
        super().__init__(ctx, choices, rent, tol, width, seed)
        for j in layout.groups:
            ids = [idx for idx, (_, q) in enumerate(self.sources) if q.j == j]
            self.h.addRow(1, 1, len(ids), ids, np.ones(len(ids)))
            self.eq += 1
        self.initialize(penalty)
        if bonus:
            ids = np.setdiff1d(np.arange(self.np), self.original)
            costs = penalty - bonus * np.random.default_rng(seed).uniform(
                0.7, 1.3, len(ids)
            )
            self.h.changeColsCost(len(ids), ids, costs)
        self.cut(self.seed_points)

    def realize(self, x):
        assert not self.violations(x)
        tiers = {
            self.which[j]: int(self.k[j]) for j in np.flatnonzero(x[self.np :] > 0.5)
        }
        assigned = {v: tiers[i] for v, i in self.fixed.items()}
        links = []
        for j in np.flatnonzero(x[: self.np] > 0.5):
            q = self.sources[j][1]
            links.append(q)
            for (v, w), i in zip(q.wires, self.refs[j], strict=True):
                assigned[v] = tiers[i]
        p = self.layout.rewire(links)
        p.assignment = core.color_tiers(p, assigned)
        score = core.assignment_score(p)
        assert score == round(self.cost @ x)
        return core.emit(p), score, [(q.i, q.j) for q in links if q.i != q.j]


def run(a):
    t0 = perf_counter()
    d = WORK / a.tag
    d.mkdir(exist_ok=True, parents=True)
    with archive.connect(True) as db:
        sha = (
            archive.identify(db, a.key)
            if a.key
            else db.execute(
                "SELECT sha FROM programs ORDER BY score,seq LIMIT 1"
            ).fetchone()[0]
        )
    parent = d / "parent.ir"
    parent.write_bytes(archive.fetch(sha))
    rent = d / "parent.rents"
    source = current(sha, parent, rent)
    c = Library(parent.read_text())
    layout = Panels(c, a.axis, a.band, a.panel, a.late)
    print(a.tag, sha[:16], a.axis, list(layout.groups), flush=True)
    report = {"options": vars(a), "parent": sha, "prices": str(source)}
    if len(layout.groups) > 1:
        model = Reassign(layout, load_rent(c, rent), a.tol, a.width, a.seed, a.bonus)
        x = model.optimize(t0 + a.seconds)
        if x is not None:
            x = model.rounded(x, t0 + a.seconds)
        if x is not None:
            out, score, changes = model.realize(x)
            (d / "result.ir").write_text(out)
            axis = {
                "ar": "row",
                "ak": "inner",
                "bk": "inner",
                "bc": "column",
                "bd": "column",
            }[a.axis]
            note = (
                f"Reconnect input trees across panels by permuting {len(changes)} {axis} indices. "
                f"Refit all storage tiers jointly. Seed {a.seed}."
            )
            receipt = archive.submit(
                out, sha, "copies", note, seconds=perf_counter() - t0
            )
            assert receipt["score"] == score
            report.update(receipt=receipt, changes=changes)
            print(score, changes, receipt["sha"][:16], flush=True)
        report["history"] = model.hist
    report["elapsed"] = perf_counter() - t0
    (d / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a.tag, round(report["elapsed"], 2), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--key")
    p.add_argument("--axis", choices=["ar", "ak", "bc", "bd", "bk"], default="ar")
    p.add_argument("--band", type=int, default=10)
    p.add_argument("--panel", type=int, default=8)
    p.add_argument("--late", action="store_true")
    p.add_argument("--seed", type=int, default=3092)
    p.add_argument("--tol", type=float, default=0)
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--bonus", type=float, default=0.002)
    p.add_argument("--seconds", type=int, default=90)
    run(p.parse_args())
