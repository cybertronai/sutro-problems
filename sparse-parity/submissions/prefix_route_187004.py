"""Generate the prefix-routed MASK32 program on Python 3.10+.

Writes IR to stdout. Does not import an evaluator, read data or run a search.
"""

import itertools
import operator
import sys
from collections import Counter
from functools import reduce

ops = []


class V(int):
    """An SSA value. Arithmetic emits instructions. A Python int is a literal."""

    def __add__(a, b):
        return ins("add", a, b)

    def __sub__(a, b):
        return ins("sub", a, b)

    def __mul__(a, b):
        return ins("mul", a, b)

    def __floordiv__(a, b):
        return ins("div", a, b)

    def __xor__(a, b):
        return ins("xor", a, b)

    def __and__(a, b):
        return ins("and", a, b)

    def __or__(a, b):
        return ins("or", a, b)

    def __neg__(a):
        return ins("sub", 0, a)

    def same(a, b):
        return ins("cmp", a, b, extra="eq")

    def diff(a, b):
        return ins("cmp", a, b, extra="ne")

    def mux(a, t, f):
        return ins("select", a, t, f)

    def low(a):
        return a & -a

    def trim(a):
        return a & (a - 1)


def lit(x):
    return x if isinstance(x, V) else ins("set", extra=x)


def ins(op, *arg, extra=None):
    args = tuple(map(lit, arg))
    v = V(len(ops))
    ops.append((op, args, extra))
    return v


def assign(end, uses):
    """Assign one address per chain of non-overlapping SSA lifetimes.

    On each pass maximize reads served by the next cheap cell via a reverse
    interval DP. At equal read counts prefer longer total occupancy. Lifetimes
    end at the last read, allowing reuse by the same instruction's destination.
    """
    n = len(uses)
    scores = [0] * (n + 1)
    roots = [-1] * (n + 1)
    addr = [0] * n
    weights = [
        (10_000_000 * c + 5 * (end[j] - max(j, 593))) if c else 0
        for j, c in enumerate(uses)
    ]
    live = sum(bool(c) for c in uses)
    price = 0
    top = n - 1
    while live:
        price += 1
        while not weights[top]:
            top -= 1
        high, first = 0, -1
        for i in range(top, -1, -1):
            if weights[i]:
                candidate = weights[i] + (scores[end[i]] if end[i] <= top else 0)
                if candidate >= high:
                    high, first = candidate, i
            scores[i], roots[i] = high, first
        j = first
        gain = 0
        while j >= 0:
            addr[j] = price
            weights[j] = 0
            gain += uses[j]
            live -= 1
            j = roots[end[j]] if end[j] <= top else -1
        if gain == 1:
            # No pair of the remaining intervals can share a cell.
            for i in range(top + 1):
                if weights[i]:
                    price += 1
                    addr[i] = price
            break
    return addr


def compile_text(out):
    n = len(ops)
    end = [0] * n
    uses = [0] * n
    for a in out:
        end[a] = n
        uses[a] += 1
    for i in range(n - 1, -1, -1):
        if not uses[i]:
            continue
        for a in ops[i][1]:
            if not uses[a]:
                end[a] = i
            uses[a] += 1
    assert min(uses[:594])
    addr = assign(end, uses)

    def args(v):
        return ",".join(str(addr[j]) for j in v)

    rows = [args(range(594))]
    for j, (name, src, ex) in enumerate(ops):
        if j < 594 or not uses[j]:
            continue
        rows.append(
            name + " " + args((j, *src)) + ("," + str(ex) if ex is not None else "")
        )
    rows.append(args(out))
    return "\n".join(rows) + "\n"


def makeinputs():
    """X[:,31] is the anchor. Pack projected columns and labels in six-bit banks."""
    ops.clear()
    inputs = [ins("input") for i in range(594)]

    def pack(i, b):
        def get(k):
            return inputs[32 * k + i if i < 32 else 576 + k]

        p = get(b * 6 + 5)
        for k in range(4, -1, -1):
            p = (p + p) + get(b * 6 + k)
        return p

    base = [pack(31, b) for b in range(3)]
    return [tuple(pack(i, b) ^ base[b] for b in range(3)) for i in [*range(31), 32]]


def project(col):
    """Reduce columns online. Every pivot column becomes a unit vector."""
    avail = [lit(63) for _ in range(3)]
    flags = []
    positions = []
    count = lit(0)
    for j in range(31):
        a, b, c = [x & v for x, v in zip(avail, col[j])]
        p = a.low()
        q = a.mux(0, b.low())
        r = (a | b).mux(0, c.low())
        mask = (p, q, r)
        anybit = p | q | r
        positions.append(count)
        count = count + anybit.diff(0)
        # The two high bits encode the bank. Zero denotes a free column.
        flags.append(anybit | q.mux(64, r.mux(128, 0)))
        avail = [x ^ v for x, v in zip(avail, mask)]
        # XOR the pivot minus its chosen row into columns containing that row.
        trans = [x ^ v for x, v in zip(col[j], mask)]
        for t in range(j + 1, 32):
            col[t] = tuple(ins("copy", x) for x in col[t])
            h = reduce(operator.or_, [x & v for x, v in zip(col[t], mask)])
            col[t] = tuple(x ^ h.mux(v, 0) for x, v in zip(col[t], trans))
    # Route by the prefix counts, without per-column destination tags.
    lanes = col[:31]
    for stride in (1, 2, 4, 8, 16):
        destinations = {
            q + j for q in range(0, 19 - stride, 2 * stride) for j in range(13)
        }
        for i in sorted(destinations):
            move = positions[i + stride] & stride
            lanes[i] = tuple(
                move.mux(b, a) for a, b in zip(lanes[i], lanes[i + stride])
            )
    return lanes[:13], col[-1], flags


def reject(triple, weight):
    """Return zero iff the three banks have 4-weight or 5-weight set bits."""
    a, b, c = triple
    if weight == 5:
        return a | b | c
    if weight == 4:
        u = a | b | c
        return u.trim() | ((a + b + c) ^ u)
    if weight == 3:
        s = a ^ b ^ c
        d = (a & b) | (c & (a | b))
        return d.mux(s, s.same(0)) | d.mux(d, s.trim()).trim()

    def pop(x):
        u = x - ((x // 2) & 21)
        v = (u & 51) + ((u // 4) & 3)
        return (v & 7) + (v // 16)

    tot = pop(a) + pop(b) + pop(c)
    return (tot - (4 - weight)) & 254


def addrow(a, b):
    return tuple(x ^ y for x, y in zip(a, b))


def walk(lanes, bias):
    """Visit each bounded-weight mask once. Store low bits plus one per group."""
    path = [i ^ (i // 2) for i in range(8192) if (i ^ (i // 2)).bit_count() <= 5]
    path.reverse()
    delta = Counter(x ^ y for x, y in itertools.pairwise(path))

    def row(k):
        return reduce(addrow, (lanes[j] for j in range(13) if k >> j & 1))

    store = {
        i: row(i)
        for i, _ in sorted(
            [(i, n) for i, n in delta.items() if i.bit_count() > 1], key=lambda t: -t[1]
        )[:7]
    }
    bestlo = lit(0)
    besthi = lit(0)
    state = bias
    prev = 0
    acc = None
    last = None
    for key in path:
        hi = key >> 7
        if hi != last:
            if last is not None:
                bestlo = acc.mux(acc, bestlo)
                besthi = acc.mux(last, besthi)
            last = hi
            acc = lit(0)
        d = key ^ prev
        if d:
            state = addrow(state, store[d] if d in store else row(d))
        fail = reject(state, key.bit_count())
        acc = fail.mux(acc, (key & 127) + 1)
        prev = key
    bestlo = acc.mux(acc, bestlo)
    besthi = acc.mux(last, besthi)
    return bestlo, besthi


def unpack(lo, hi, lanes, bias, flags):
    """Rebuild the winning pivot values. Consume free coefficients in order."""
    known = lo.diff(0)
    lo = lo - 1
    piv = bias
    for j, row in enumerate(lanes):
        hit = (lo if j < 7 else hi) & (1 << (j % 7))
        piv = tuple(x ^ hit.mux(v, 0) for x, v in zip(piv, row))
    ans = []
    for mask in flags:
        used = ((mask & 64).mux(piv[1], (mask & 128).mux(piv[2], piv[0]))) & mask
        chosen = mask.mux(used.diff(0), lo & 1)
        ans.append(chosen & known)
        lo = mask.mux(lo, (lo // 2) + ((hi & 1) * 64))
        hi = mask.mux(hi, hi // 2)
    ans.append(reduce(operator.xor, ans, known))
    return ans


def generate():
    lanes, rhs, flags = project(makeinputs())
    lo, hi = walk(lanes, rhs)
    return compile_text(unpack(lo, hi, lanes, rhs, flags))


if __name__ == "__main__":
    sys.stdout.buffer.write(generate().encode("ascii"))
