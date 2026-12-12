"""Rotate several products while preserving earlier input captures when possible."""

from collections import defaultdict
from itertools import combinations, permutations

from matmul.submissions.search_64431 import core

from .pairs import MatchFrame, Pair, U


class CycleFrame(MatchFrame):
    def cycles(self, kind, radius):
        def legal(cycle):
            return all(
                self.base[p][1] > self.base[q][0]
                for p, q in zip(cycle, cycle[1:] + cycle[:1])
            )

        def span(s):
            return not radius or (
                self.base[max(s)][0] - self.base[min(s)][0] <= radius * U
            )

        if kind in ("triad", "quad"):
            n = 3 if kind == "triad" else 4
            for group in self.by_dot.values():
                for slots in combinations(group, n):
                    if not span(slots):
                        continue
                    for tail in (slots[1:], slots[:0:-1]):
                        yield slots[:1] + tail, True
            return
        if kind == "rect":
            grid = {}
            for v, (a, b) in self.operands.items():
                i, k = divmod(self.owner[a], 16)
                j = self.owner[b] % 16
                grid[i, j, k] = v
            for k in range(16):
                for i, j in combinations(range(16), 2):
                    for left, right in combinations(range(16), 2):
                        v = (
                            grid[i, left, k],
                            grid[i, right, k],
                            grid[j, right, k],
                            grid[j, left, k],
                        )
                        if not span(v):
                            continue
                        for q in (v, v[::-1]):
                            if legal(q):
                                yield q, False
            return
        if kind == "ring":
            groups = defaultdict(list)
            for v in self.products:
                for s in self.operands[v]:
                    groups[self.owner[s]].append(v)
            for group in groups.values():
                for n in (3, 4):
                    for s in combinations(group, n):
                        if not span(s):
                            continue
                        for tail in permutations(s[1:]):
                            q = s[:1] + tail
                            if legal(q):
                                yield q, False
            return
        if kind != "cluster":
            raise ValueError(kind)
        for i, p in enumerate(self.products):
            last = self.base[p][0] + radius * U if radius else self.base[p][1] + 64 * U
            for j in range(i + 1, min(i + 24, len(self.products))):
                q = self.products[j]
                if self.base[q][0] >= self.base[p][1]:
                    break
                for m in range(j + 1, min(i + 24, len(self.products))):
                    v = self.products[m]
                    if self.base[v][0] > last:
                        break
                    for s in ((p, q, v), (p, v, q)):
                        if legal(s):
                            yield s, False

    def rotate(self, slots, dot, offset, variants, kind):
        old = defaultdict(dict)
        new = defaultdict(dict)
        args = {}
        locks = set(slots)
        removed = set()
        added = {}
        for p, q in zip(slots, slots[1:] + slots[:1]):
            for side, v in enumerate(self.operands[q]):
                old[self.owner[v]][q] = v
            for side, v in enumerate(self.operands[p]):
                new[self.owner[v]][q] = side
            args[q] = list(self.operands[p])
            if not dot:
                if self.base[p][1] <= self.base[q][0]:
                    return
                removed.add(p)
                added[p] = (self.base[q][0], *self.base[p][1:])
        gain = sum(self.base_price[v] for v in removed) - sum(
            self.price(*x) for x in added.values()
        )
        choices = []
        for raw, prior in old.items():
            wanted = new[raw]
            for q in wanted.keys() & prior.keys():
                args[q][wanted[q]] = prior[q]
            moved = prior.keys() - wanted.keys()
            if not moved:
                continue
            if len(moved) > 1:
                return
            p = moved.pop()
            q = (wanted.keys() - prior.keys()).pop()
            side = wanted[q]
            locks.add(-1 - raw)
            opts = self.adjust(
                prior[p],
                self.base[p][0],
                self.base[q][0],
                offset if side == 0 else U - offset,
            )
            if not opts:
                return
            choices.append((q, side, opts))
        selectors = [(-1, 0)] + [
            (k, j)
            for k, (_, _, opts) in enumerate(choices)
            for j in range(1, min(variants, len(opts)))
        ]
        for alt, index in selectors:
            updates = {}
            rem = removed.copy()
            add = added.copy()
            saving = gain
            direct = 0
            for k, (q, side, opts) in enumerate(choices):
                entry = opts[index if k == alt else 0]
                args[q][side] = entry.supplier
                updates.update(entry.changes)
                rem.update(entry.removed)
                add.update(entry.added)
                saving += entry.gain
                direct += entry.direct
            for p, q in zip(slots, slots[1:] + slots[:1]):
                dest = q if dot else p
                updates[dest] = (self.base[q][0], core.Op(dest, "mul", tuple(args[q])))
            yield Pair(kind, updates, locks, rem, add, saving, direct)

    def proposals(self, a):
        def expand(*args):
            return self.rotate(*args, a.kind)

        return self.collect(a, "cycles", self.cycles(a.kind, a.radius), expand)
