"""Reproduce the grouped 40% MASK32 result and check every output against a coverage oracle."""
import argparse
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

import numpy as np

if __package__:
    from . import syndrome40 as gen
else:
    import syndrome40 as gen

mp = gen.static.mp
HERE = Path(__file__).resolve().parent
SUITES = (("mask-dev", 128), ("cyanseek-mask32-syndrome40-20261212-a", 256),
          ("cyanseek-mask32-syndrome40-20261212-b", 256))


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(data):
    return sha256(data).hexdigest()


def coverage(inputs):
    """Track original-column combinations by forward XOR elimination on 18-bit integers."""
    matrix = inputs[:, :576].reshape(-1, 18, 32).astype(np.int32)
    row_bits = 1 << np.arange(18, dtype=np.int32)
    columns = row_bits @ matrix
    projected = columns[:, :31] ^ columns[:, 31:]
    rhs = (inputs[:, 576:] @ row_bits) ^ columns[:, 31]
    masks = [sum(63 << (6 * q) for q in banks) for banks in gen.pivot_banks()]
    predictions = []
    for cols, label in zip(projected, rhs):
        basis = []

        def decompose(value):
            value = int(value)
            coefficients = 0
            for bit, signature, representation in basis:
                if value & bit:
                    value ^= signature
                    coefficients ^= representation
            return value, coefficients

        for j, allowed in enumerate(masks):
            v, chosen = decompose(cols[j])
            available = v & allowed
            if available:
                basis.append((available & -available, v, chosen ^ (1 << j)))

        def encode(value):
            # In this representation the high bits are the syndrome and the
            # low bits index original columns, independently of the IR layout.
            remainder, selected = decompose(value)
            return (remainder << 32) | selected

        base = encode(label)
        tail = [encode(v) for v in cols[gen.PANEL:]]
        winner = base if base.bit_count() in (4, 5) else None
        for b, term in enumerate(tail):
            value = base ^ term
            if value.bit_count() in (3, 4):
                winner = value
            for other in tail[:b]:
                pair = value ^ other
                if pair.bit_count() in (2, 3):
                    winner = pair
        predictions.append(winner is not None and winner >> 32 == 0)
    return np.array(predictions)


def trace(lines):
    addresses = [int(x) for x in lines[0].split(",")]
    reads = [int(x) for x in lines[-1].split(",")]
    for line in lines[1:-1]:
        op, args = gen.static._parse_instruction(line)
        addresses.append(int(args[0]))
        reads.extend(gen.static._source_addresses(op, args))
    return {"weighted_reads": sum(isqrt(a - 1) + 1 for a in reads), "reads": len(reads),
            "max_address": max(addresses), "lines": len(lines)}


def check_witnesses(scalar, vector):
    # A unique weight-five solution using the first two tail columns.
    x = np.zeros((18, 32), dtype=np.int16)
    x[0, 0] = x[1, 1] = x[2, 2] = 1
    x[3, gen.PANEL] = x[4, gen.PANEL + 1] = 1
    mask = np.zeros(32, dtype=np.int16)
    mask[[0, 1, 2, gen.PANEL, gen.PANEL + 1]] = 1
    y = (x @ mask) & 1
    assert mp._unique_ksparse(x, y, mp._candidate_columns(32, 5))
    good = np.r_[x.ravel(), y]
    # Moving the first unit column to another bank preserves uniqueness.
    # The first local pivot now fails, so the circuit must return zero.
    x[[0, 12]] = x[[12, 0]]
    miss = np.r_[x.ravel(), (x @ mask) & 1]
    inconsistent = np.zeros(594, dtype=np.int16)
    inconsistent[576:580] = 1
    inputs = np.stack([good, miss, inconsistent])
    want = np.stack([mask, np.zeros_like(mask), np.zeros_like(mask)])
    assert np.array_equal(vector(inputs), want)
    assert all(np.array_equal(scalar(x.tolist()), y) for x, y in zip(inputs, want))


def run():
    audit = {"suite_version": mp.SUITE_VERSION, "groups": list(gen.GROUPS), "panel": gen.PANEL, "paired": gen.PAIRED,
             "scorer_sha256_lf": digest(lf(Path(mp.__file__))),
             "generator_sha256_lf": digest(lf(Path(gen.__file__))),
             "helper_sha256_lf": digest(lf(Path(gen.static.__file__))), "circuits": {}, "suites": []}
    circuits = {}
    for name in ("projected_static40_53998", "syndrome40"):
        raw = lf(HERE / (name + ".ir"))
        ir = raw.decode("ascii")
        lines = ir.splitlines()
        scalar, cost, inputs = mp._compile_ir(ir, mp.OP_CAP)
        vector, cost_v, inputs_v = mp._compile_vector(ir, mp.OP_CAP)
        row = trace(lines)
        assert inputs == inputs_v == 594 and len(lines[-1].split(",")) == 32
        assert cost == cost_v == row["weighted_reads"] and len(lines) <= mp.OP_CAP
        if name == "syndrome40":
            assert len(set(lines[-1].split(","))) == 32
            assert raw == (gen.generate() + "\n").encode("ascii")
            check_witnesses(scalar, vector)
            row.update(regenerated=True, constructed_cases=3)
        else:
            assert cost == 53998
        row.update(ir_sha256_lf=digest(raw), inputs=inputs, outputs=32)
        audit["circuits"][name] = row
        circuits[name] = ir, scalar, vector
    seen = set()
    for key, secrets in SUITES:
        params = dict(suite_key=key, n_secrets=secrets, repetitions=8)
        x, truth, _ = mp.mask_suite(**params)
        packed = {row.tobytes() for row in np.packbits(x, axis=1)}
        assert len(packed) == len(x) and not seen.intersection(packed)
        seen.update(packed)
        suite = {"key": key, "secrets": secrets, "repetitions": 8, "instances": len(x),
                 "inputs_sha256_int16_le": digest(x.astype("<i2").tobytes()),
                 "targets_sha256_int16_le": digest(truth.astype("<i2").tobytes()), "results": {}}
        for name, (ir, scalar, vector) in circuits.items():
            score = mp.evaluate_mask(ir, **params)
            actual = vector(x)
            exact = np.all(actual == truth, axis=1)
            hits = int(exact.sum())
            assert score.recovery == hits / len(x) and score.n_instances == len(x) == 8 * secrets
            assert score.cost == audit["circuits"][name]["weighted_reads"]
            result = {"successes": hits, "wrong_nonzero": int((~exact & actual.any(axis=1)).sum()),
                      "exact_bits_lsb_first_hex": np.packbits(exact, bitorder="little").tobytes().hex()}
            if name == "syndrome40":
                covered = coverage(x)
                assert np.array_equal(actual, np.where(covered[:, None], truth, 0))
                for index in (0, len(x) // 2, len(x) - 1):
                    assert np.array_equal(scalar(x[index].tolist()), actual[index])
                result["oracle_mismatches"] = 0
            suite["results"][name] = result
        audit["suites"].append(suite)
        print(key, {k: v["successes"] for k, v in suite["results"].items()}, flush=True)
    audit["distinct_inputs"] = len(seen)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
    elif result != json.loads((HERE / "syndrome40.audit.json").read_bytes()):
        raise SystemExit("Audit differs from the checked-in result")
    else:
        print("All checks match the audit.")
