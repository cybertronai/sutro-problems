"""Possible consumer assignments for the partial sums of each output."""

from bisect import bisect_right
from collections import defaultdict

from matmul.submissions.search_64431 import core


def alternatives(c):
    """Enumerate all allowed routing arcs for a fixed order of multiply and add slots.

    Each classical output has 16 leaves, 15 additions and a single exit read.
    An add can consume any pair from the same output with an earlier birth.
    A prefix where births and distinct consumption slots balance is closed.
    """
    group = {v: i for i, v in enumerate(c.p.outputs)}
    sources = defaultdict(list)
    sinks = defaultdict(list)
    for op in reversed(c.p.ops):
        if op.code == "copy":
            if c.owner[op.dest] < 0:
                raise ValueError("Only input copies are supported")
            continue
        i = group[op.dest]
        birth = c.lives[op.dest][0]
        if op.dest != c.p.outputs[i]:
            sources[i].append((birth, op.dest))
        if op.code == "add":
            for u in op.src:
                if u in group:
                    raise ValueError("Arithmetic values must be single-use")
                group[u] = i
                sinks[i].append(birth)
        elif op.code != "mul":
            raise ValueError("Only classical reductions are supported")
    route = {}
    for i in range(256):
        vals = sorted(sources[i])
        ends = sorted(sinks[i])
        assert len(vals) == len(ends) == 30
        for j, (b, v) in enumerate(vals):
            lo = bisect_right(ends, b)
            while j + 1 < len(vals) and vals[j + 1][0] < ends[j]:
                j += 1
            arc = sorted(set(ends[lo : j + 1]))
            assert c.lives[v][1] in arc
            if len(arc) > 1:
                route[v] = arc
    return route


def apply(c, landing):
    """Reconstruct signed dependencies without depending on the order of addition."""
    restore = []
    changed = 0
    for t, senders in sorted(landing.items()):
        op = c.p.ops[t - 1]
        assert op.code == "add" and len(senders) == 2 and len(set(senders)) == 2
        if sorted(senders) != sorted(op.src):
            restore.append((t - 1, op))
            c.p.ops[t - 1] = core.Op(op.dest, "add", tuple(senders))
            changed += 1
    return restore, changed
