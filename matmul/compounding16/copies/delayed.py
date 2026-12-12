"""Permit a product to move past its own consumption by rerouting sum dependencies."""

from collections import defaultdict

from matmul.submissions.search_64431 import core

from .pairs import MatchFrame, U


def handoffs(p, base, products):
    """Find later use slots reachable by rotating nonfinal partial sums."""
    owner = {v: i for i, v in enumerate(p.outputs)}
    groups = defaultdict(list)
    for op in reversed(p.ops):
        if op.code == "copy":
            continue
        g = owner[op.dest]
        if op.dest != p.outputs[g]:
            groups[g].append(op.dest)
        if op.code == "add":
            for s in op.src:
                owner[s] = g
    chains = {}
    for prod in products:
        group = groups[owner[prod]]
        path = [prod]
        end = base[prod][1]
        while True:
            live = [v for v in group if base[v][0] < end < base[v][1]]
            if not live:
                break
            v = max(live, key=lambda v: base[v][1])
            path.append(v)
            end = base[v][1]
        chains[prod] = path

    return chains


class LateFrame(MatchFrame):
    def __init__(self, body, rents):
        super().__init__(body, rents)
        self.chains = handoffs(self.p, self.base, self.products)

    def trials(self, kind, radius):
        for i, p in enumerate(self.products):
            start, end, _ = self.base[p]
            limit = self.base[self.chains[p][-1]][1]
            if end == limit:
                continue
            for j in range(i + 1, len(self.products)):
                q = self.products[j]
                u = self.base[q][0]
                if u >= limit or (radius and u - start > radius * U):
                    break
                if u < end:
                    continue
                if kind == "late-shared" and not any(
                    self.owner[a] == self.owner[b]
                    for a, b in zip(self.operands[p], self.operands[q])
                ):
                    continue
                yield p, q, False

    def relocate(self, p, new):
        path = []
        for v in self.chains[p]:
            path.append(v)
            if self.base[v][1] > new:
                break
        else:
            return None
        added = {}
        updates = {}
        for old, v in zip(path, path[1:] + [p]):
            end = self.base[old][1]
            op = self.p.ops[end // U - 1]
            assert op.code == "add" and old in op.src and v not in op.src
            args = tuple(v if u == old else u for u in op.src)
            added[v] = (new if v == p else self.base[v][0], end, 1)
            updates[op.dest] = (end, core.Op(op.dest, "add", args))
        return updates, set(path), added
