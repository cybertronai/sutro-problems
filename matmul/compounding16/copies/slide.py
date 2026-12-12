"""Pack simultaneous product displacements, reassigned copies and partial sums."""

from types import SimpleNamespace

from matmul.submissions.search_64431 import core

from .displace import COUPLED, coupled, options
from .pairs import MatchFrame, Pair, U


class SlideFrame(MatchFrame):
    def slides(self, direction, width):
        c = SimpleNamespace(p=self.p, lives=core.lifetimes(self.p))
        if direction in COUPLED:
            yield from coupled(c, direction, width)
        else:
            for t, new in options(c, direction, width):
                yield t, new, None

    def shift(self, t, new, extra, offset, variants):
        op = self.p.ops[t - 1]
        p = op.dest
        old = t * U
        new = new * U // (3 if extra else 2)
        changes = {}
        moved = {}
        if extra:
            u, end, other, q = extra
            end = end * U // 3
            changes[q] = (end, self.p.ops[u - 1])
            moved[q] = (end, self.base[q][1], 1)
            moved[other] = (self.base[other][0], end, 1)
        else:
            end = self.base[p][1]
        moved[p] = (new, end, 1)
        assert all(0 < a < b for a, b, w in moved.values())
        locks = set(moved)
        # One proposal owns the complete gap containing each inserted operation.
        # This also separates the earlier copy subevents from other proposals.
        locks.add(-1000 - (new - 1) // U)
        if extra:
            locks.add(-1000 - (end - 1) // U)
        pairs = self.operands[p]
        opts = []
        for s, delay in zip(pairs, (20, 52) if offset < 128 else (52, 20)):
            locks.add(-1 - self.owner[s])
            row = self.adjust(s, old, new, delay)
            if not row:
                return
            opts.append(row)
        gain = sum(self.base_price[v] - self.price(*seg) for v, seg in moved.items())
        selectors = [(0, 0)]
        for i, row in enumerate(opts):
            selectors.extend(
                (j, 0) if i == 0 else (0, j) for j in range(1, min(variants, len(row)))
            )
        for a, b in selectors:
            left, right = opts[0][a], opts[1][b]
            updates = {**changes, **left.changes, **right.changes}
            updates[p] = (new, core.Op(p, "mul", (left.supplier, right.supplier)))
            remove = set(moved) | left.removed | right.removed
            added = {**moved, **left.added, **right.added}
            times = [x[0] for x in updates.values() if x is not None]
            if len(set(times)) != len(times):
                continue
            yield Pair(
                "slide",
                updates,
                locks,
                remove,
                added,
                gain + left.gain + right.gain,
                left.direct + right.direct,
            )

    def proposals(self, a):
        direction = a.kind.split("-", 1)[1]
        return self.collect(
            a, "moves", self.slides(direction, min(8, a.radius or 5)), self.shift
        )
