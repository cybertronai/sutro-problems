"""MASK32 scans with a pivot panel, a bounded queue of free columns, and a syndrome check.

The odd-weight anchor projection comes from cyanseek's #150. Mizar-107's
#151 supplies the byte-IR builder, Horner packing, weight predicates and
interval allocator. The elimination below adapts its reverse column update.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from . import projected_static40_53998 as static
else:
    import projected_static40_53998 as static


@dataclass(frozen=True)
class Scan:
    columns: int           # allowed projected features 0, ..., columns-1
    panel: int             # features on which to attempt elimination
    max_weight: int        # maximum number of selected free features
    tail_weight: int       # maximum among the static tail features


SCANS = {
    20: Scan(26, 16, 2, 2),
    60: Scan(31, 20, 3, 2),
    80: Scan(31, 21, 3, 3),
}


def reduce_panel(c, scan):
    zero = c.const(0)
    anchor = [static._pack_chunk_horner(c, static._col_bits(31, q)) for q in range(3)]
    # The entry after the last enabled feature is the projected right-hand side.
    columns = [None] * (scan.columns + 1)
    columns[0] = static._pack_projected_col(c, 0, anchor)
    unused = [c.fresh_const(63) for _ in range(3)]
    # An 18-row panel of width 18+d has at least d free columns.
    queue = [(zero, zero, zero)] * max(0, scan.panel - 18)
    pivots = []
    for j in range(scan.panel):
        x = columns[j]
        eligible = x if j == 0 else [c.op("and", v, m) for v, m in zip(x, unused)]
        low = [c.op("and", e, c.op("sub", zero, e)) for e in eligible]
        first_two = c.op("or", eligible[0], eligible[1])
        pivot = [low[0], c.op("select", eligible[0], zero, low[1]),
                 c.op("select", first_two, zero, low[2])]
        row = c.or3(*pivot)
        bank = c.op("select", eligible[1], c.fresh_const(64), c.fresh_const(128))
        bank = c.op("select", eligible[0], zero, bank)
        pivots.append(c.op("or", bank, row))
        # A free column vanishes on every unused row. Later pivots cannot
        # change it, so the current reduced value can enter the queue now.
        for slot in reversed(range(len(queue))):
            incoming = x if slot == 0 else queue[slot - 1]
            queue[slot] = [c.op("select", row, old, new) for old, new in zip(queue[slot], incoming)]
        unused = [c.op("xor", m, b) for m, b in zip(unused, pivot)]
        elim = [c.op("xor", v, b) for v, b in zip(x, pivot)]
        for col in range(scan.columns, j, -1):
            if j == 0:
                source = 32 if col == scan.columns else col
                v = static._pack_projected_col(c, source, anchor)
            else:
                v = [c.op("copy", t) for t in columns[col]]
            chosen = c.op("select", eligible[1], v[1], v[2])
            chosen = c.op("select", eligible[0], v[0], chosen)
            bit = c.nonzero(c.op("and", row, chosen))
            columns[col] = [c.op("xor", a, c.op("mul", b, bit)) for a, b in zip(v, elim)]
    return pivots, unused, columns[-1], queue + columns[scan.panel:-1]


def subset_values(c, basis, value, limit, start=0, mask=0, weight=0):
    """Visit each permitted subset once, forming each child by one vector XOR."""
    yield mask, weight, value
    if weight < limit:
        for j in range(start, len(basis)):
            child = [c.op("xor", x, y) for x, y in zip(value, basis[j])]
            yield from subset_values(c, basis, child, limit, j + 1, mask | (1 << j), weight + 1)


def syndrome(c, value, unused):
    return c.or3(*(c.op("and", v, m) for v, m in zip(value, unused)))


def scan_basis(c, scan, base, basis, unused):
    zero = c.const(0)
    split = min(7, len(basis))
    low_basis, high_basis = basis[:split], basis[split:]
    queued = max(0, scan.panel - 18)
    tail_mask = ((1 << split) - 1) ^ ((1 << queued) - 1)
    best_tag = best_high = zero
    for high, wh, v in subset_values(c, high_basis, base, scan.tail_weight):
        tag = zero
        for low, wl, candidate in subset_values(c, low_basis, v, scan.max_weight - wh):
            if wh + (low & tail_mask).bit_count() > scan.tail_weight:
                continue
            pred, inverted = static.weight_test_pair(c, candidate, 5 - wh - wl)
            # An unused row is a parity equation whose RHS must vanish.
            bad = syndrome(c, candidate, unused)
            code = c.fresh_const(low + 1)
            if inverted:
                tag = c.op("select", c.op("or", bad, pred), tag, code)
            else:
                tag = c.op("select", c.op("select", bad, zero, pred), code, tag)
        best_high = c.op("select", tag, c.fresh_const(high), best_high)
        best_tag = c.op("select", tag, tag, best_tag)
    return best_tag, best_high, split


def decode(c, scan, tag, high, split, base, basis, pivots):
    zero, one = c.const(0), c.const(1)
    low = c.op("select", tag, c.op("sub", tag, one), zero)
    bits, residual = [], base
    for j, term in enumerate(basis):
        bank, offset = (low, j) if j < split else (high, j - split)
        enabled = c.nonzero(c.op("and", bank, c.fresh_const(1 << offset)))
        bits.append(enabled)
        residual = [c.op("xor", v, c.op("mul", b, enabled)) for v, b in zip(residual, term)]
    residual = [c.op("select", tag, v, zero) for v in residual]
    queued = max(0, scan.panel - 18)
    packed = c.op("and", low, c.fresh_const((1 << queued) - 1)) if queued else zero
    panel_outputs = []
    # The most recent failed pivot is queue slot zero. Traverse the panel
    # backwards, consuming one coefficient only when a free column is seen.
    for pivot in reversed(pivots):
        row = c.op("copy", pivot)
        b01 = c.op("select", c.op("and", row, c.fresh_const(64)), residual[1], residual[0])
        bank = c.op("select", c.op("and", row, c.fresh_const(128)), residual[2], b01)
        bit = c.nonzero(c.op("and", row, bank))
        if queued:
            used = c.op("and", row, c.fresh_const(63))
            bit = c.op("select", used, bit, c.op("and", packed, one))
            packed = c.op("select", used, packed, c.op("div", packed, c.fresh_const(2)))
        panel_outputs.append(bit)
    outputs = list(reversed(panel_outputs)) + bits[queued:]
    outputs.extend(c.fresh_const(0) for _ in range(31 - scan.columns))
    anchor = one
    for bit in outputs[:scan.columns]:
        anchor = c.op("xor", anchor, bit)
    outputs.append(c.op("select", tag, anchor, zero))
    return outputs


def generate_scan(scan):
    if not 1 <= scan.panel <= scan.columns <= 31 or not 0 <= scan.tail_weight <= scan.max_weight <= 5:
        raise ValueError("invalid panel dimensions or subset weight caps")
    queued = max(0, scan.panel - 18)
    if queued > 7 or queued + scan.columns - scan.panel > 15:
        raise ValueError("free coordinates exceed the two byte-sized subset tags")
    c = static._Circuit()
    pivots, unused, base, basis = reduce_panel(c, scan)
    tag, high, split = scan_basis(c, scan, base, basis, unused)
    outputs = decode(c, scan, tag, high, split, base, basis, pivots)
    c.lines.append(",".join(map(str, outputs)))
    return static.allocate_peeled("\n".join(c.lines))


def generate(band):
    return generate_scan(SCANS[band])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band", choices=sorted(SCANS), type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((generate(args.band) + "\n").encode("ascii"))
