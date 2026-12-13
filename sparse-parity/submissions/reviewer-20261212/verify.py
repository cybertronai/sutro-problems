"""Reproduce fixed CPU checks from repository root, with Python and NumPy.

python -B <path/to/verify.py> 155 sparse-parity > /tmp/review-155.json
Use 156 for the grouped-pivot entry. Run on the reviewed commit or integrated
tree. The official evaluator and shared packing code are pinned below.
"""
import hashlib
import importlib
import json
from math import isqrt
from pathlib import Path
import sys

import numpy as np

BASE = "08773c852efafa0834afd02088fb28de86a18c94"
HEADS = {155: "fe3d9b98624e0aac4757fcbf90efe3777b427dd1",
         156: "09f7e3a173f8939f3085c085821c66eae210f276"}
KEYS = [f"sutro-maintainer-20261212-mask32-{i:02d}" for i in range(1, 4)]
SCORER = "b033d43118bfe2efa1ad7641665c548d7c83efea42f266cab17e966d785f2019"
HELPER = "c55989fd2696dddfd176ea1a3b8352b874db3530077821b3d918f7e51663fcaa"
COSTS = {20: 41493, 40: 45147, 60: 79849, 80: 105209}
PANELS = {20: 16, 40: 19, 60: 20, 80: 21}
BASELINES = {20: "packedstatic20_mask32", 40: "projected_static40_53998",
             60: "packedfrontier60_mask32", 80: "packedfrontier80_mask32"}
BITCOUNT = np.array([i.bit_count() for i in range(1 << 18)], dtype=np.int8)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def static_read_trace(raw):
    lines = raw.decode("ascii").splitlines()
    inputs, outputs = [list(map(int, line.split(","))) for line in (lines[0], lines[-1])]
    assert len(lines) <= 2000000
    assert len(inputs) == len(set(inputs)) == 594
    assert len(outputs) == len(set(outputs)) == 32
    live, reads = set(inputs), []
    for line in lines[1:-1]:
        opcode, data = line.split(" ", 1)
        addr, *args = data.split(",")
        dest = int(addr)
        if opcode == "set":
            assert len(args) == 1 and -128 <= int(args[0]) <= 255
            args = []
        elif opcode == "cmp":
            assert args.pop() in {"eq", "ne", "lt", "le", "gt", "ge"}
        elif opcode in ("add", "sub", "mul", "div", "and", "or", "xor"):
            if len(args) == 1:
                args.insert(0, addr)
        else:
            assert opcode in {"copy", "select", "not", "abs"}
        assert dest > 0 and all(int(v) in live for v in args)
        reads.extend(map(int, args))
        live.add(dest)
    assert set(outputs).issubset(live)
    reads.extend(outputs)
    return dict(lines=len(lines), highest_address=max(live), reads=len(reads),
                weighted_reads=sum(isqrt(x - 1) + 1 for x in reads))


def recoverable(x, truth, band):
    # Whole 18-bit column words. Each input in the batch may select a
    # different pivot row. The actual IR stores a column in three bytes.
    weights = 1 << np.arange(18, dtype=np.int32)
    matrix = weights @ x[:, :576].reshape(-1, 18, 32)
    cols = matrix[:, :31] ^ matrix[:, 31, None]
    rhs = (x[:, 576:] @ weights) ^ matrix[:, 31]
    panel = PANELS[band]
    free_rows = np.full(len(x), (1 << 18) - 1, dtype=np.int32)
    skipped = np.zeros((len(x), panel), dtype=bool)
    for j in range(panel):
        available = cols[:, j] & free_rows
        if band == 40 and j < 11:
            available &= 63 << (6 * (j // 4))
        chosen = available & -available
        skipped[:, j] = chosen == 0
        eliminate = cols[:, j] ^ chosen
        free_rows ^= chosen
        following = cols[:, j + 1:]
        following ^= ((following & chosen[:, None]) != 0) * eliminate[:, None]
        rhs ^= ((rhs & chosen) != 0) * eliminate
    if band != 40:
        end = 26 if band == 20 else 31
        n_keep = max(0, panel - 18)
        reverse_order = skipped[:, ::-1].cumsum(axis=1)[:, ::-1]
        needed = skipped & truth[:, :panel].astype(bool)
        blocked = np.any(needed & (reverse_order > n_keep), axis=1)
        tail = truth[:, panel:end].sum(axis=1)
        return (~blocked & ~truth[:, end:31].any(axis=1)
                & (tail <= (3 if band == 80 else 2))
                & (tail + needed.sum(axis=1) <= (2 if band == 20 else 3)))
    # For the grouped circuit the last weight match wins, even if it
    # subsequently fails the unused-equation check.
    success = np.zeros(len(x), dtype=bool)

    def consider(residual, n):
        valid = (BITCOUNT[residual] + n >= 4) & (BITCOUNT[residual] + n <= 5)
        success[valid] = (residual[valid] & free_rows[valid]) == 0
    consider(rhs, 0)
    for j in range(panel, 31):
        one = rhs ^ cols[:, j]
        consider(one, 1)
        for k in range(panel, j):
            consider(one ^ cols[:, k], 2)
    return success


def verify(pr, root):
    assert __debug__, "Run with assertions enabled"
    sub = root / "submissions"
    assert digest((root / "mask_sparse_parity.py").read_bytes()) == SCORER
    assert digest((sub / "projected_static40_53998.py").read_bytes()) == HELPER
    sys.path.insert(0, str(root))
    import mask_sparse_parity as mp
    name = "projected_bands" if pr == 155 else "syndrome40"
    bands = (20, 60, 80) if pr == 155 else (40,)
    audit = json.loads((sub / (name + ".audit.json")).read_bytes())
    authored = {s["key"]: s for s in audit["suites"]}
    key_prefix = "cyanseek-mask32-panel-20261211-" if pr == 155 else "cyanseek-mask32-syndrome40-20261212-"
    assert list(authored) == ["mask-dev", key_prefix + "a", key_prefix + "b"]
    generator_sha = digest((sub / (name + ".py")).read_bytes())
    assert generator_sha == audit["generator_sha256_lf"]
    report = dict(pr=pr, base=BASE, reviewed_head=HEADS[pr], generator_sha256=generator_sha,
                  scorer_sha256=SCORER, helper_sha256=HELPER, models={}, suites=[])
    suite_fn, score_fn = mp.mask_suite, mp.evaluate_mask

    def blocked(*args, **kwargs):
        raise AssertionError("Generator accessed a scoring function")

    mp.mask_suite = mp.evaluate_mask = blocked
    module = importlib.import_module("submissions." + name)
    entries = {}
    for band in bands:
        model = "panel" + str(band) if pr == 155 else name
        ir_path = sub / (f"projected_bands{band}_mask32.ir" if pr == 155 else "syndrome40.ir")
        raw = ir_path.read_bytes()
        for i in range(2):
            rebuilt = module.generate(band) if pr == 155 else module.generate()
            assert raw == (rebuilt + "\n").encode("ascii")
        trace = static_read_trace(raw)
        scalar, cost, n = mp._compile_ir(raw.decode("ascii"), mp.OP_CAP)
        vector, cost_v, nv = mp._compile_vector(raw.decode("ascii"), mp.OP_CAP)
        assert n == nv == 594 and cost == cost_v == trace["weighted_reads"] == COSTS[band]
        author_model = audit["models" if pr == 155 else "circuits"][model]
        assert digest(raw) == author_model["ir_sha256_lf"]
        baseline = (sub / (BASELINES[band] + ".ir")).read_text()
        prev, prev_cost, _ = mp._compile_vector(baseline, mp.OP_CAP)
        assert prev_cost > cost
        report["models"][model] = dict(target_pct=band, ir_sha256=digest(raw), **trace,
                                       prior_cost=prev_cost, prior=BASELINES[band],
                                       scalar_and_vector_cost_match=True, identical_regenerations=2)
        entries[model] = (band, raw.decode("ascii"), scalar, vector, prev)
    mp.mask_suite, mp.evaluate_mask = suite_fn, score_fn
    seen = set()
    for key in [*authored, *KEYS]:
        params = dict(suite_key=key, n_secrets=128 if key == "mask-dev" else 256, repetitions=8)
        x, truth, _ = mp.mask_suite(**params)
        packed = {row.tobytes() for row in np.packbits(x, axis=1)}
        assert len(packed) == len(truth) and packed.isdisjoint(seen)
        seen.update(packed)
        suite = dict(key=key, instances=len(x), role="submitted" if key in authored else "reviewer",
                     inputs_sha256_int16_le=digest(x.astype("<i2").tobytes()),
                     targets_sha256_int16_le=digest(truth.astype("<i2").tobytes()), models={})
        if key in authored:
            expected = authored[key]
            assert suite["inputs_sha256_int16_le"] == expected["inputs_sha256_int16_le"]
            target_hash = expected["masks_sha256_int16_le" if pr == 155 else "targets_sha256_int16_le"]
            assert suite["targets_sha256_int16_le"] == target_hash
        for model, (band, ir, scalar, vector, prev) in entries.items():
            actual, old = vector(x), prev(x)
            hits, prior_hits = [(arr == truth).all(axis=1) for arr in (actual, old)]
            oracle = recoverable(x, truth, band)
            assert np.array_equal(actual, truth * oracle[:, None])
            assert np.array_equal(oracle, hits)
            for idx in range(0, len(x), len(x) // 16):
                assert scalar(x[idx].astype(int).tolist()) == actual[idx].tolist()
            score = mp.evaluate_mask(ir, **params)
            assert score.cost == COSTS[band] and score.n_instances == len(x)
            success = int(hits.sum())
            assert score.recovery == success / len(x)
            if key in authored:
                expect = expected["models" if pr == 155 else "results"]
                before = f"reference{band}" if pr == 155 else BASELINES[band]
                bits = "exact_match_bits_little_endian_hex" if pr == 155 else "exact_bits_lsb_first_hex"
                for model_id, flags in [(model, hits), (before, prior_hits)]:
                    assert int(flags.sum()) == expect[model_id]["successes"]
                    assert np.packbits(flags, bitorder="little").tobytes().hex() == expect[model_id][bits]
            suite["models"][model] = dict(successes=success, prior_successes=int(prior_hits.sum()),
                                          target_met=bool(success * 100 >= len(x) * band),
                                          wrong_nonzero=0, oracle_disagreements=0)
        report["suites"].append(suite)
        print(pr, key, {m: v["successes"] for m, v in suite["models"].items()}, file=sys.stderr)
    report["reviewer_totals"] = {
        model: dict(successes=sum(s["models"][model]["successes"] for s in report["suites"][3:]),
                    instances=sum(s["instances"] for s in report["suites"][3:]))
        for model in entries}
    report["status"] = "PASS" if all(v["target_met"] for v in report["suites"][0]["models"].values()) else "FAIL"
    report["checks"] = ("Static integer read cost including outputs, both trusted compilers, two exact "
                        "regenerations with suite and scoring functions disabled, all official scores, "
                        "submitted exact-match bitmaps and suite hashes, 16 scalar checks per suite per "
                        "entry, whole-word GF(2) coverage oracle on every instance, distinct inputs.")
    report["scope"] = ("Published bands are based on mask-dev exact recovery. Three fixed reviewer "
                       "keys use 256 secrets with eight trials per secret. Results describe these samples. "
                       "Historical timing of author holdout selection cannot be verified. "
                       "Weighted reads are a static cost, not measured power consumption.")
    report["limitations"] = ("Restricted feature prefixes, dropped panel columns and subset caps can omit valid masks."
                             if pr == 155 else "Bank-local pivots and tail weight caps can miss valid masks. "
                             "The last weight match can displace a consistent earlier match before the final syndrome test.")
    return report


if __name__ == "__main__":
    print(json.dumps(verify(int(sys.argv[1]), Path(sys.argv[2]).resolve()), indent=2))
