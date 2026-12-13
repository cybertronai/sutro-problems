"""Generate a 40% MASK32 circuit with bank-restricted pivots and a final syndrome check.

The odd-weight projection follows cyanseek's PR #150. The generator reuses
Mizar-107's PR #151 packing, weight predicates, IR builder and allocator.
The consistency check adapts cyanseek's PR #155 to a single selected subset.
"""
import argparse
from pathlib import Path

if __package__:
    from . import projected_static40_53998 as static
else:
    import projected_static40_53998 as static

GROUPS = (4, 4, 3)
PANEL = 19
PAIRED = 0


def pivot_banks():
    local = [(q,) for q, count in enumerate(GROUPS) for _ in range(count)]
    pairs = [(0, 1), (1, 2), (0, 2)]
    local.extend(pairs[i % 3] for i in range(PAIRED))
    return local + [(0, 1, 2)] * (PANEL - len(local))


def choose_pivot(c, x, banks, unused):
    zero = c.const(0)
    eligible = [c.op("and", x[q], unused[q]) for q in banks]
    low = [c.op("and", a, c.op("sub", zero, a)) for a in eligible]
    bits = [low[0]]
    if len(banks) >= 2:
        bits.append(c.op("select", eligible[0], zero, low[1]))
    if len(banks) == 3:
        bits.append(c.op("select", c.op("or", eligible[0], eligible[1]), zero, low[2]))
    row = bits[0]
    for bit in bits[1:]:
        row = c.op("or", row, bit)
    # With no eligible row the update is a no-op, even if x has nonzero
    # entries in other banks. Its coefficient will be zero in the output.
    elim = list(x)
    for q, bit in zip(banks, bits):
        unused[q] = c.op("xor", unused[q], bit)
        elim[q] = c.op("xor", elim[q], bit)
    if len(banks) == 1:
        encoded = (banks[0], row)
    else:
        code = c.fresh_const(64 * banks[-1])
        for i in reversed(range(len(banks) - 1)):
            code = c.op("select", eligible[i], c.fresh_const(64 * banks[i]), code)
        encoded = (None, c.op("or", code, row))
    return encoded, (banks, eligible, row, elim)


def update(c, v, pivot, stage):
    banks, eligible, row, elim = pivot
    if stage:
        for q in banks:
            v[q] = c.op("copy", v[q])
    chosen = v[banks[-1]]
    for i in reversed(range(len(banks) - 1)):
        chosen = c.op("select", eligible[i], v[banks[i]], chosen)
    probe = c.op("and", chosen, row)
    bit = c.nonzero(probe)
    return [c.op("xor", a, c.op("mul", b, bit)) for a, b in zip(v, elim)]


def reduce_panel(c):
    c.const(0)
    anchor = [static._pack_chunk_horner(c, static._col_bits(31, q)) for q in range(3)]
    columns = [None] * 32
    unused = [c.fresh_const(63) for _ in range(3)]
    pivots = []
    schedule = pivot_banks()
    start = 0
    for width in (*GROUPS, *([1] * (PANEL - sum(GROUPS)))):
        stop = start + width
        # First reduce the group's own columns to build a short sequence
        # of operations. Apply the entire sequence to each trailing column
        # while its three chunks are still in short-lived cells.
        block = []
        for k in (*range(start, stop), *range(31, stop - 1, -1)):
            if start == 0:
                v = static._pack_projected_col(c, 32 if k == 31 else k, anchor)
            else:
                v = list(columns[k])
            for i, pivot in enumerate(block):
                v = update(c, v, pivot, stage=(start != 0 and i == 0))
            if k < stop:
                encoded, operation = choose_pivot(c, v, schedule[k], unused)
                pivots.append(encoded)
                block.append(operation)
            else:
                columns[k] = v
        start = stop
    return columns[-1], columns[PANEL:-1], pivots, unused


def search(c, base, basis):
    # Pack two 1-based tail indices in a byte. Nibble 15 means absent.
    # Byte 0 is reserved for a scan without any weight match.
    zero = c.const(0)
    tag = c.op("select", static.weight_test_pair(c, base, 5)[0], c.fresh_const(255), zero)
    for b, term in enumerate(basis):
        one = [c.op("xor", x, y) for x, y in zip(base, term)]
        tag = c.op("select", static.weight_test_pair(c, one, 4)[0], c.fresh_const(241 + b), tag)
        for a in range(b):
            two = [c.op("xor", x, y) for x, y in zip(one, basis[a])]
            code = 16 * (a + 1) + b + 1
            tag = c.op("select", static.weight_test_pair(c, two, 3)[0], c.fresh_const(code), tag)
    return tag


def decode(c, tag, base, basis, pivots, unused):
    zero = c.const(0)
    low = c.op("and", tag, c.fresh_const(15))
    high = c.op("and", tag, c.fresh_const(240))
    free = []
    value = base
    for j, term in enumerate(basis, 1):
        bit = c.op("or", c.equal(low, c.fresh_const(j)), c.equal(high, c.fresh_const(16 * j)))
        free.append(bit)
        value = [c.op("xor", v, c.op("mul", a, bit)) for v, a in zip(value, term)]

    # Weight is a filter. The retained candidate must also solve every
    # unused equation. Gate both pivot and tail outputs on this test.
    bad = c.or3(*(c.op("and", v, m) for v, m in zip(value, unused)))
    valid = c.op("select", bad, zero, tag)
    value = [c.op("select", valid, v, zero) for v in value]
    outputs = []
    for q, row in pivots:
        if q is None:
            row = c.op("copy", row)
            bank01 = c.op("select", c.op("and", row, c.fresh_const(64)), value[1], value[0])
            bank = c.op("select", c.op("and", row, c.fresh_const(128)), value[2], bank01)
        else:
            bank = value[q]
        outputs.append(c.nonzero(c.op("and", row, bank)))
    outputs.extend(c.op("select", valid, v, zero) for v in free)
    parity = c.const(1)
    for bit in outputs:
        parity = c.op("xor", parity, bit)
    outputs.append(c.op("select", valid, parity, zero))
    return outputs


def generate():
    c = static._Circuit()
    base, basis, pivots, unused = reduce_panel(c)
    tag = search(c, base, basis)
    outputs = decode(c, tag, base, basis, pivots, unused)
    c.lines.append(",".join(map(str, outputs)))
    return static.allocate_peeled("\n".join(c.lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((generate() + "\n").encode("ascii"))
