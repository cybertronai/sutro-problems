"""Reproduce the projected panel-scan scores and the per-instance coverage check."""
import argparse
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import sys

import numpy as np

SUB = Path(__file__).resolve().parent
sys.path.insert(0, str(SUB.parent))
import mask_sparse_parity as mp
if __package__:
    from . import projected_bands as gen
else:
    import projected_bands as gen

SUITES = (("development", "mask-dev", 128),
          ("held_out_a", "cyanseek-mask32-panel-20261211-a", 256),
          ("held_out_b", "cyanseek-mask32-panel-20261211-b", 256))
REFERENCES = {20: ("packedstatic20_mask32.ir", 86753),
              40: ("projected_static40_53998.ir", 53998),
              60: ("packedfrontier60_mask32.ir", 149665),
              80: ("packedfrontier80_mask32.ir", 182744)}


def digest(raw):
    return sha256(raw).hexdigest()


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def read_trace(lines):
    inputs = list(map(int, lines[0].split(",")))
    outputs = list(map(int, lines[-1].split(",")))
    highest = max(inputs + outputs)
    reads = len(outputs)
    cost = sum(isqrt(a - 1) + 1 for a in outputs)
    for line in lines[1:-1]:
        op, args = gen.static._parse_instruction(line)
        sources = gen.static._source_addresses(op, args)
        highest = max(highest, int(args[0]), *sources)
        reads += len(sources)
        cost += sum(isqrt(a - 1) + 1 for a in sources)
    return {"unweighted_reads": reads, "weighted_reads": cost, "highest_address": highest}


def covered_cases(inputs, masks, scan):
    """Identify searched secrets by column independence in the original matrix."""
    features = inputs[:, :576].reshape(-1, 18, 32).astype(np.int32)
    row_weights = 1 << np.arange(18, dtype=np.int32)
    signatures = row_weights @ features
    projected = signatures[:, :31] ^ signatures[:, 31:]
    queued = max(0, scan.panel - 18)
    covered = []
    for columns, truth in zip(projected, masks):
        basis, free = {}, []
        for j, column in enumerate(columns[:scan.panel]):
            value = int(column)
            while value and value.bit_length() in basis:
                value ^= basis[value.bit_length()]
            if value:
                basis[value.bit_length()] = value
            else:
                free.append(j)
        retained = free[-queued:] if queued else []
        excluded = free[:len(free) - len(retained)]
        tail = int(truth[scan.panel:scan.columns].sum())
        covered.append(not truth[scan.columns:31].any() and not any(truth[j] for j in excluded)
                       and tail <= scan.tail_weight
                       and tail + sum(int(truth[j]) for j in retained) <= scan.max_weight)
    return np.asarray(covered)


def check_diagnostics(scalar, vector, scan):
    # The last column is zero. With column 18 disabled, eleven independent
    # unit columns are forced. With it enabled, four more positions are forced.
    x = np.zeros((18, 32), dtype=np.int16)
    x[:, :18] = np.eye(18, dtype=np.int16)
    x[5:12, 18] = 1
    mask = np.zeros(32, dtype=np.int16)
    mask[[0, 1, 2, 3, 18]] = 1
    assert mp._unique_ksparse(x, (x @ mask) & 1, mp._candidate_columns(32, 5))
    good = np.r_[x.ravel(), (x @ mask) & 1]
    # Swapping columns 16 and 18 preserves uniqueness and moves the required
    # dependent column inside the first 18. The 20- and 21-column panels
    # retain it in the queue. A shorter static panel can deliberately omit it.
    x[:, [16, 18]] = x[:, [18, 16]]
    mask16 = mask.copy()
    mask16[[16, 18]] = mask16[[18, 16]]
    dependent = np.r_[x.ravel(), (x @ mask16) & 1]
    retains16 = scan.panel <= 16 or scan.panel >= 19
    # With no columns and a nonzero RHS no candidate can be consistent,
    # even if the residual happens to have the requested Hamming weight.
    inconsistent = np.zeros(594, dtype=np.int16)
    inconsistent[576:580] = 1
    rows = np.stack([good, dependent, inconsistent])
    want = np.stack([mask, mask16 if retains16 else np.zeros_like(mask), np.zeros_like(mask)])
    assert np.array_equal(vector(rows), want)
    assert all(np.array_equal(scalar(row.tolist()), y) for row, y in zip(rows, want))
    return {"unique_column18_witness_recovered": True, "unique_column16_witness_recovered": retains16,
            "inconsistent_nonzero_labels_rejected": True}


def run():
    protocols = {f"reference{band}": name for band, (name, _) in REFERENCES.items()}
    protocols.update({f"panel{band}": f"projected_bands{band}_mask32.ir" for band in gen.SCANS})
    info = {"upstream_base": "08773c852efafa0834afd02088fb28de86a18c94",
            "scorer_sha256_lf": digest(normalized(SUB.parent / "mask_sparse_parity.py")),
            "generator_sha256_lf": digest(normalized(SUB / "projected_bands.py")),
            "parent_generator_sha256_lf": digest(normalized(SUB / "projected_static40_53998.py")),
            "models": {}, "suites": []}
    engines = {}
    for name, filename in protocols.items():
        raw = normalized(SUB / filename)
        ir = raw.decode("ascii")
        lines = ir.splitlines()
        scalar, cost, n_inputs = mp._compile_ir(ir, mp.OP_CAP)
        vector, v_cost, v_inputs = mp._compile_vector(ir, mp.OP_CAP)
        assert cost == v_cost and n_inputs == v_inputs == 594
        assert len(set(lines[0].split(","))) == 594 and len(lines[-1].split(",")) == 32
        assert len(lines) <= mp.OP_CAP
        row = {"file": filename, "ir_sha256_lf": digest(raw), "weighted_reads": cost,
               "inputs": n_inputs, "outputs": 32, "lines": len(lines)}
        if name.startswith("panel"):
            band = int(name[5:])
            assert (gen.generate(band) + "\n").encode("ascii") == raw
            assert len(set(lines[-1].split(","))) == 32
            trace = read_trace(lines)
            assert trace["weighted_reads"] == cost
            row.update(scan=vars(gen.SCANS[band]), regenerated=True, read_trace=trace,
                       diagnostics=check_diagnostics(scalar, vector, gen.SCANS[band]))
        else:
            assert cost == REFERENCES[int(name[9:])][1]
        info["models"][name] = row
        engines[name] = ir, scalar, vector

    previous_inputs = set()
    for role, key, n_secrets in SUITES:
        args = dict(suite_key=key, n_secrets=n_secrets, repetitions=8)
        inputs, masks, _ = mp.mask_suite(**args)
        packed = {row.tobytes() for row in np.packbits(inputs, axis=1, bitorder="little")}
        assert len(packed) == len(inputs) and packed.isdisjoint(previous_inputs)
        previous_inputs.update(packed)
        suite = {"role": role, "key": key, "n_secrets": n_secrets, "repetitions": 8,
                 "instances": len(inputs), "distinct_inputs": len(packed), "input_overlap_with_prior_suites": 0,
                 "inputs_sha256_int16_le": digest(inputs.astype("<i2", copy=False).tobytes()),
                 "masks_sha256_int16_le": digest(masks.astype("<i2", copy=False).tobytes()), "models": {}}
        for name, (ir, scalar, vector) in engines.items():
            score = mp.evaluate_mask(ir, **args)
            actual = vector(inputs)
            hits = (actual == masks).all(axis=1)
            successes = int(hits.sum())
            wrong = int(((~hits) & actual.any(axis=1)).sum())
            assert score.n_instances == n_secrets * 8 == len(hits)
            assert score.cost == info["models"][name]["weighted_reads"]
            assert score.recovery == successes / score.n_instances
            result = {"successes": successes, "wrong_nonzero": wrong,
                      "exact_match_bits_little_endian_hex": np.packbits(hits, bitorder="little").tobytes().hex()}
            if name.startswith("panel"):
                scan = gen.SCANS[int(name[5:])]
                covered = covered_cases(inputs, masks, scan)
                assert np.array_equal(actual, np.where(covered[:, None], masks, 0))
                for index in (0, len(inputs) // 2, len(inputs) - 1):
                    assert np.array_equal(scalar(inputs[index].tolist()), actual[index])
                result["coverage_oracle_mismatches"] = 0
            suite["models"][name] = result
        info["suites"].append(suite)
        print(key, {name: s["successes"] for name, s in suite["models"].items()}, flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write an audit JSON instead of comparing the checked-in one")
    args = parser.parse_args()
    result = run()
    if args.output:
        args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
    else:
        expected = json.loads((SUB / "projected_bands.audit.json").read_bytes())
        if result != expected:
            raise SystemExit("audit differs from the checked-in result")
        print("All checks match the audit.")
