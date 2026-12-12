"""Read the two actual witnesses in arithmetic order for the transfer study."""
from __future__ import annotations

from collections import Counter
from matmul.submissions.search_64431 import core


def timelines(program):
    """Trace each input through copies and products. Clocks omit all copies.

    Copy rows give the number of completed arithmetic operations, the
    read and write tiers, the source copy index (0 is the input itself)
    and whether it is retired. Product rows give the arithmetic ordinal,
    the tier that was read and its copy index.
    """
    live = core.lifetimes(program)

    def tier(v):
        return core.cost(program.assignment[v])

    rows = [dict(start=tier(r), copies=[], fee=0, peak=1, muls=[]) for r in range(512)]
    active = [1] * 512
    origin = list(range(512))
    index = [0] * 512
    arithmetic = []
    for t, op in enumerate(program.ops, 1):
        rank = len(arithmetic)
        dest = origin[op.src[0]]
        for v in op.src:
            r = origin[v]
            if r >= 512:
                continue
            closed = live[v][1] == t
            active[r] -= closed
            row = rows[r]
            row["fee"] += tier(v)
            if op.code == "mul":
                row["muls"].append([rank + 1, tier(v), index[v]])
            elif op.code == "copy":
                row["copies"].append([rank, tier(v), tier(op.dest), index[v], int(closed)])
            else:
                raise ValueError("Non-product used a raw operand")
        if op.code == "copy":
            if dest < 512:
                active[dest] += 1
                rows[dest]["peak"] = max(active[dest], rows[dest]["peak"])
            index.append(len(rows[dest]["copies"]) if dest < 512 else 0)
        else:
            if op.code == "mul":
                left, right = sorted(origin[v] for v in op.src)
                dest = 512 + 16 * (left // 16) + right % 16
                arithmetic.append(("mul", left, right))
            else:
                if dest != origin[op.src[1]]:
                    raise ValueError("Sum combined two output coordinates")
                arithmetic.append(("add", dest))
            index.append(0)
        origin.append(dest)
    if any(active) or len(arithmetic) != 7936 or any(len(r["muls"]) != 16 for r in rows):
        raise ValueError("Incomplete 16 by 16 read history")
    return rows, arithmetic


def compare(p, q):
    before, base = timelines(p)
    after, candidate = timelines(q)
    if base != candidate:
        raise ValueError("The fixed arithmetic order changed")
    changes = []
    for r, (old, new) in enumerate(zip(before, after, strict=True)):
        if old == new:
            continue
        def slots(row):
            return Counter(x[0] for x in row["copies"])
        changes.append(dict(input=r, delta=new["fee"] - old["fee"], before=old,
                            after=new, new_slots=sum((slots(new) - slots(old)).values())))
    return dict(changes=changes, fee_delta=sum(r["delta"] for r in changes),
                beyond_two=[r["input"] for r in changes
                            if r["after"]["peak"] > 2 and r["new_slots"]])
