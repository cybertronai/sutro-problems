"""Generate exchanges of whole output updates and retime their input copies."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from matmul.submissions.search_64431 import core

from .groups import symbol_table
from .wide import U


@dataclass(frozen=True)
class Update:
    dot: int
    mask: int
    root: int
    prior: int
    nodes: tuple


@dataclass
class Trade:
    mask: int
    cells: tuple
    rule: str
    wires: list
    moved: dict
    dead: set
    locks: set
    removed: set
    added: dict
    gain: float
    direct: int

    def brief(self):
        return [
            self.rule,
            self.cells,
            self.mask,
            len(self.moved),
            len(self.dead),
            self.gain,
            self.direct,
        ]


class Blocks:
    def __init__(self, f):
        self.f = f
        p = f.p
        self.symbol = symbol_table(p)
        self.aliases = defaultdict(list)
        self.prod = {}
        self.op = [None] * 512 + p.ops
        self.readers = [[] for _ in self.op]
        self.counts = Counter()
        for v, s in enumerate(self.symbol):
            if s < 512:
                self.aliases[s].append(v)
        for o in p.ops:
            for i, v in enumerate(o.src):
                self.readers[v].append((o.dest, i))
            if o.code == "mul":
                symbol = self.symbol[o.dest]
                mask = symbol & 65535
                assert mask.bit_count() == 1
                self.prod[(symbol >> 16) - 512, mask] = o.dest
        for i, v in enumerate(p.outputs):
            self.readers[v].append((-1, i))
        self.end = (1 + len(p.ops)) * U

    def updates(self, minimum, maximum):
        for op in self.f.p.ops:
            if op.code == "copy":
                continue
            v = op.dest
            root = self.symbol[v]
            dot = (root >> 16) - 512
            whole = root & 65535

            def descend(u, exclude):
                if u == exclude:
                    return
                yield u
                if self.op[u].code == "add":
                    for c in self.op[u].src:
                        yield from descend(c, exclude)

            for prior in [-1, *list(descend(v, -1))[1:]]:
                mask = whole if prior < 0 else whole ^ (self.symbol[prior] & 65535)
                if minimum <= mask.bit_count() <= maximum:
                    yield Update(dot, mask, v, prior, tuple(descend(v, prior)))

    def trades(self, minimum=1, maximum=3, axes="rc", span=0, rules="e", maxmoves=8):
        by = defaultdict(list)
        seen = set()
        f = self.f
        for q in self.updates(minimum, maximum):
            self.counts["updates"] += 1
            r, c = divmod(q.dot, 16)
            for axis in axes:
                key = (
                    axis,
                    r if axis == "c" else c if axis == "r" else 0,
                    q.mask,
                    q.prior < 0,
                )
                bucket = by[key]
                for a in reversed(bucket):
                    if span and q.root - a.root > span:
                        break
                    if a.dot == q.dot:
                        continue
                    if axis == "x" and (a.dot // 16 == r or a.dot % 16 == c):
                        continue
                    self.counts["pairs"] += 1
                    # A product can't be consumed before it exists. Reject
                    # impossible arithmetic swaps before inspecting copies.
                    if f.base[a.root][1] <= f.base[q.root][0]:
                        continue
                    if a.prior >= 0 and (
                        f.base[a.prior][1] <= f.base[q.prior][0]
                        or f.base[q.prior][1] <= f.base[a.prior][0]
                    ):
                        continue
                    for rule in rules:
                        swap = self.offer(a, q, rule, maxmoves)
                        if swap is None:
                            continue
                        name = (
                            tuple(sorted(swap.removed)),
                            tuple(sorted(swap.added.items())),
                        )
                        if name in seen:
                            continue
                        seen.add(name)
                        self.counts["distinct"] += 1
                        self.counts["priced"] += swap.gain > 1e-8
                        self.counts["direct"] += swap.direct > 0
                        self.counts["retimed"] += bool(swap.moved)
                        self.counts["deleted"] += bool(swap.dead)
                        yield swap
                bucket.append(q)

    def offer(self, a, b, rule, maxmoves):
        f = self.f
        wires = []
        locks = set(a.nodes + b.nodes)
        pending = {}

        def reads(v):
            locks.add(v)
            if v not in pending:
                pending[v] = list(f.uses[v])
            return pending[v]

        def rewire(consumer, idx, v, other):
            t = self.end if consumer < 0 else f.base[consumer][0]
            wires.append((consumer, idx, other))
            reads(v).remove(t)
            reads(other).append(t)

        def interchange(v, w):
            ((dv, iv),) = self.readers[v]
            ((dw, iw),) = self.readers[w]
            rewire(dv, iv, v, w)
            rewire(dw, iw, w, v)

        # Reconnect incoming and outgoing accumulators. Only the changing
        # row or column operand of each multiplication needs a different wire.
        interchange(a.root, b.root)
        if a.prior >= 0:
            interchange(a.prior, b.prior)

        def best(v, t):
            if rule not in "artuvp":
                return v
            # A cheap replica may be nearby but dead at the old use. Let
            # the allocation pass decide whether its lifetime can be extended.
            halo = {"t": 16, "u": 48, "v": 150, "p": 70}.get(rule, 0) * U
            choices = [
                u
                for u in self.aliases[self.symbol[v]]
                if f.base[u][0] < t + halo and t <= f.base[u][1] + halo
            ]
            if not choices:
                return v
            if rule == "p":

                def marginal(u):
                    birth, death, weight = f.base[u]
                    return (
                        f.price(min(t - 1, birth), max(death, t), weight + 1)
                        - f.base_price[u]
                    )

                alt = min(choices + [v], key=marginal)
                return alt
            alt = min(
                choices,
                key=lambda u: (f.old[u], max(f.base[u][0] - t, t - f.base[u][1], 0)),
            )
            if f.base[v][0] >= t or f.old[alt] < f.old[v]:
                return alt
            return v

        m = a.mask
        raw = set()
        while m:
            bit = m & -m
            m ^= bit
            x = self.prod[a.dot, bit]
            y = self.prod[b.dot, bit]
            for i, v in enumerate(self.op[x].src):
                for j, w in enumerate(self.op[y].src):
                    if (self.symbol[v] < 256) != (self.symbol[w] < 256) or self.symbol[
                        v
                    ] == self.symbol[w]:
                        continue
                    u = best(w, f.base[x][0])
                    z = best(v, f.base[y][0])
                    rewire(x, i, v, u)
                    rewire(y, j, w, z)
                    raw.update((v, w, u, z))
        moved = {}
        dead = set()
        added = {}
        removed = set()
        while pending:
            # Descending SSA IDs visit all changed copy children before
            # deciding when their common source is needed.
            v = max(pending)
            uses = pending.pop(v)
            birth, death, weight = f.base[v]
            is_copy = v >= 512 and self.op[v].code == "copy"
            if not uses:
                if not is_copy:
                    return
                dead.add(v)
                removed.add(v)
                reads(self.op[v].src[0]).remove(birth)
                continue
            first = min(uses)
            t = birth
            if is_copy and (
                birth >= first or (rule in "dr" and v in raw and first - birth > U)
            ):
                if rule == "s" or len(moved) >= maxmoves:
                    return
                t = first - 1
                while -t in locks:
                    t -= 1
                if t % U == 0:
                    return
                moved[v] = t
                locks.add(-t)
                parent = self.op[v].src[0]
                reads(parent).remove(birth)
                reads(parent).append(t)
            if t >= first:
                return
            seg = (t, max(uses), len(uses))
            if seg != f.base[v]:
                removed.add(v)
                added[v] = seg
        if not removed:
            return
        gain = sum(f.base_price[v] for v in removed) - sum(
            f.price(*seg) for seg in added.values()
        )
        direct = sum(f.old[v] * f.base[v][2] for v in removed) - sum(
            f.old[v] * w for v, (_, _, w) in added.items()
        )
        return Trade(
            a.mask,
            (a.dot, b.dot),
            rule,
            wires,
            moved,
            dead,
            locks,
            removed,
            added,
            gain,
            direct,
        )

    def build(self, changes, tiers):
        f = self.f
        outputs = list(f.p.outputs)
        src = {}
        skip = set()
        timing = {}
        locked = set()
        for q in changes:
            if locked & q.locks:
                raise ValueError("Overlapping trades")
            locked.update(q.locks)
            skip.update(q.dead)
            timing.update(q.moved)
            for v, j, w in q.wires:
                if v < 0:
                    outputs[j] = w
                else:
                    src.setdefault(v, list(self.op[v].src))[j] = w
        ops = []
        for o in f.p.ops:
            v = o.dest
            if v not in skip:
                ops.append(
                    (
                        timing.get(v, f.base[v][0]),
                        core.Op(v, o.code, tuple(src.get(v, o.src))),
                    )
                )
        assert len({t for t, _ in ops}) == len(ops)
        out = core.Program(f.p.inputs, [o for _, o in sorted(ops)], tuple(outputs), {})
        out.assignment = core.color_tiers(out, tiers)
        return out
