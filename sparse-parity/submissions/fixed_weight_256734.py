"""Generate a fixed-weight MASK32 circuit for the 100% development target."""

from collections import Counter
from itertools import groupby
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packed_sparse_parity as packed


class Circuit:
    """Emit one temporary per operation before physical address allocation."""

    def __init__(self):
        self.last = 594
        self.lines = [",".join(map(str, range(1, self.last + 1)))]
        self.constants = {}

    def op(self, name, *args):
        self.last += 1
        self.lines.append(f"{name} {self.last}," + ",".join(map(str, args)))
        return self.last

    def const(self, value):
        if value not in self.constants:
            self.constants[value] = self.op("set", value)
        return self.constants[value]

    def or3(self, a, b, c):
        return self.op("or", self.op("or", a, b), c)

    def clear_lowest(self, value):
        return self.op("and", value, self.op("sub", value, self.const(1)))

    def equal(self, a, b):
        return self.op("cmp", a, b, "eq")

    def nonzero(self, value):
        return self.op("cmp", value, self.const(0), "ne")


def packed_inputs(c):
    """Pack each feature column, then the labels, in three six-row banks."""
    columns = []
    for col in range(33):
        parts = []
        for chunk in range(3):
            rows = range(6 * chunk, 6 * chunk + 6)
            bits = [1 + (32 * row + col if col < 32 else 576 + row) for row in rows]
            value = bits[0]
            for i in range(1, 6):
                term = c.op("mul", bits[i], c.const(1 << i))
                value = c.op("add", value, term)
            parts.append(value)
        columns.append(parts)
    return columns


def eliminate(c, columns):
    """Reduce [A|b] left to right. Record a pivot byte or a free-column rank."""
    zero = c.const(0)
    unused = [c.const(63)] * 3
    free_count = zero
    pivot_rows, ranks = [], []
    for col in range(len(columns) - 1):
        x = columns[col]
        eligible = [c.op("and", part, mask) for part, mask in zip(x, unused)]
        lows = [c.op("and", e, c.op("sub", zero, e)) for e in eligible]
        first_two = c.op("or", eligible[0], eligible[1])
        pivot = [lows[0], c.op("select", eligible[0], zero, lows[1]),
                 c.op("select", first_two, zero, lows[2])]
        is_free = c.equal(c.op("or", first_two, eligible[2]), zero)
        ranks.append(c.op("select", is_free, free_count, c.const(63)))
        free_count = c.op("add", free_count, is_free)
        unused = [c.op("xor", u, p) for u, p in zip(unused, pivot)]
        elim = [c.op("xor", v, p) for v, p in zip(x, pivot)]
        row_mask = c.or3(*pivot)
        bank = c.op("select", eligible[1], c.const(64), c.const(128))
        bank = c.op("select", eligible[0], zero, bank)
        pivot_rows.append(c.op("or", bank, row_mask))

        # Earlier free columns have zeros in every unused row. Later pivots
        # therefore cannot change those columns, so only the suffix is updated.
        for j in range(col + 1, len(columns)):
            v = columns[j]
            chosen = c.op("select", eligible[1], v[1], v[2])
            chosen = c.op("select", eligible[0], v[0], chosen)
            bit = c.nonzero(c.op("and", chosen, row_mask))
            columns[j] = [c.op("xor", a, c.op("mul", b, bit)) for a, b in zip(v, elim)]
    return pivot_rows, ranks


def first_free_columns(c, columns, ranks):
    """Route free column i with zero-based free rank r into lane r."""
    tags, vectors = list(ranks), list(columns[:-1])
    for stride in (1, 2, 4, 8, 16):
        mask = 2 * stride - 1
        old_tags, old_vectors = tags, vectors
        tags, vectors = list(old_tags), list(old_vectors)
        for dst in range(len(tags) - stride):
            src = dst + stride
            # Match the lower rank bits and exclude the sentinel 63. After
            # this stage the lane is r + 2*stride*floor((i-r)/(2*stride)).
            kept = c.op("and", old_tags[src], c.const(32 | mask))
            moves = c.equal(kept, c.const(dst & mask))
            tags[dst] = c.op("select", moves, old_tags[src], old_tags[dst])
            vectors[dst] = [c.op("select", moves, a, b)
                            for a, b in zip(old_vectors[src], old_vectors[dst])]
    return vectors[:13]


def pop6(c, v):
    pairs = c.op("sub", v, c.op("and", c.op("div", v, c.const(2)), c.const(21)))
    fours = c.op("add", c.op("and", pairs, c.const(51)),
                 c.op("and", c.op("div", pairs, c.const(4)), c.const(51)))
    return c.op("add", c.op("and", fours, c.const(15)), c.op("div", fours, c.const(16)))


def weight_test(c, parts, target):
    """Test whether the three-bank weight is target-1 or target.

    Return the predicate cell and whether zero denotes a match.
    """
    a, b, d = parts
    zero, one = c.const(0), c.const(1)
    if target == 0:
        return c.or3(a, b, d), True
    if target == 1:
        union = c.or3(a, b, d)
        total = c.op("add", c.op("add", a, b), d)
        bad = c.op("or", c.clear_lowest(union), c.op("xor", union, total))
        return bad, True

    # Each bit position contributes its parity plus twice its majority bit.
    ab = c.op("xor", a, b)
    parity = c.op("xor", ab, d)
    majority = c.op("or", c.op("and", a, b), c.op("and", ab, d))
    if target in (2, 3):
        p1 = c.clear_lowest(parity)
        p2 = c.clear_lowest(p1)
        m1 = c.clear_lowest(majority)
        if target == 2:
            no_carry = c.op("select", p2, zero, parity)
            one_carry = c.equal(c.op("or", parity, m1), zero)
        else:
            no_carry = c.op("select", c.clear_lowest(p2), zero, p1)
            one_carry = c.equal(c.op("or", p1, m1), zero)
        return c.op("select", majority, one_carry, no_carry), False
    carries = pop6(c, majority)
    total = c.op("add", pop6(c, parity), c.op("add", carries, carries))
    if target % 2 == 0:
        total = c.op("add", total, one)
    return c.equal(c.op("div", total, c.const(2)), c.const(target // 2)), False


def scan(c, base, basis):
    states = packed.bounded_weight_gray_states(13, 5)
    edges = Counter(a ^ b for a, b in zip(states, states[1:]))
    vectors = {1 << j: basis[j] for j in range(len(basis))}
    repeated = [d for d, n in edges.items() if packed._bit_count(d) > 1 and n >= 4]
    most_used = sorted(repeated, key=lambda d: (-edges[d], d))[:4]
    for delta in sorted(most_used):
        terms = [v for j, v in enumerate(basis) if delta & (1 << j)]
        value = terms[0]
        for term in terms[1:]:
            value = [c.op("xor", v, t) for v, t in zip(value, term)]
        vectors[delta] = value

    zero = c.const(0)
    # The shared allocator uses this instruction to mark the walk phase.
    marker = c.op("set", 0)
    best_tag = best_high = marker
    previous = 0
    v = base
    for high, group in groupby(states, key=lambda s: s >> 7):
        tag = zero
        for state in group:
            delta = state ^ previous
            if delta in vectors:
                v = [c.op("xor", x, y) for x, y in zip(v, vectors[delta])]
            else:
                for j, term in enumerate(basis):
                    if delta & (1 << j):
                        v = [c.op("xor", x, y) for x, y in zip(v, term)]
            condition, inverted = weight_test(c, v, 5 - packed._bit_count(state))
            # Store low+1 so zero is available for a group with no match.
            code = c.op("set", (state & 127) + 1)
            if inverted:
                tag = c.op("select", condition, tag, code)
            else:
                tag = c.op("select", condition, code, tag)
            previous = state
        best_high = c.op("select", tag, c.op("set", high), best_high)
        best_tag = c.op("select", tag, tag, best_tag)
    return best_tag, best_high, marker


def unpack(c, tag, high, base, basis, pivots):
    zero, one = c.const(0), c.const(1)
    low = c.op("select", tag, c.op("sub", tag, one), zero)
    residual = base
    for j, term in enumerate(basis):
        bank = low if j < 7 else high
        bit = j if j < 7 else j - 7
        enabled = c.nonzero(c.op("and", bank, c.const(1 << bit)))
        residual = [c.op("xor", v, c.op("mul", t, enabled)) for v, t in zip(residual, term)]
    residual = [c.op("select", tag, v, zero) for v in residual]
    outputs = []
    for row in pivots:
        is_free = c.equal(c.op("and", row, c.const(63)), zero)
        bank12 = c.op("select", c.op("and", row, c.const(64)), residual[1], residual[0])
        bank = c.op("select", c.op("and", row, c.const(128)), residual[2], bank12)
        pivot_bit = c.nonzero(c.op("and", bank, row))
        free_bit = c.op("and", low, one)
        outputs.append(c.op("select", is_free, free_bit, pivot_bit))
        hi_bit = c.op("and", high, one)
        shifted_low = c.op("or", c.op("div", low, c.const(2)),
                           c.op("mul", hi_bit, c.const(64)))
        low = c.op("select", is_free, shifted_low, low)
        shifted_high = c.op("div", high, c.const(2))
        high = c.op("select", is_free, shifted_high, high)
    anchor = one
    for bit in outputs:
        anchor = c.op("xor", anchor, bit)
    outputs.append(c.op("select", tag, anchor, zero))
    return outputs


def generate():
    c = Circuit()
    columns = packed_inputs(c)
    # For a weight-five secret, x[31] = 1 XOR parity(x[:31]).
    anchor = columns[-2]
    projected = [[c.op("xor", v, a) for v, a in zip(col, anchor)]
                 for col in columns[:-2] + columns[-1:]]
    pivots, ranks = eliminate(c, projected)
    basis = first_free_columns(c, projected, ranks)
    base = projected[-1]
    tag, high, marker = scan(c, base, basis)
    outputs = unpack(c, tag, high, base, basis, pivots)
    c.lines.append(",".join(map(str, outputs)))
    return packed._optimize_two_phase_ir("\n".join(c.lines), marker,
                                         walk_order_bias=15.0, remove_self_copies=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((generate() + "\n").encode("ascii"))
