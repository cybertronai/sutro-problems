"""Regression and verification tests for the 53,998 40%-target MASK32 submission."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mask_sparse_parity as mp  # noqa: E402
from submissions import projected_static40_53998 as sub  # noqa: E402

EXPECTED_LINES = 9_264
EXPECTED_COST = 53_998
EXPECTED_DEV_SUCCESSES = 520
EXPECTED_SHA256 = "a9fbc4479defe5f5b45588cd070b4853949bf26e77b3f36dd13ef7b08336f270"


def test_ir_reproduces_byte_identically_and_matches_dev_score():
    generated = sub.generate()
    ir_path = HERE / "submissions" / "projected_static40_53998.ir"
    stored = ir_path.read_text(encoding="utf-8")
    assert generated == stored.rstrip("\n")
    assert len(generated.splitlines()) == EXPECTED_LINES
    assert hashlib.sha256(stored.encode("utf-8")).hexdigest() == EXPECTED_SHA256
    assert sub._global_frequency_layout(generated) == generated
    assert not any(
        line.startswith("copy ") and len(set(line[5:].split(","))) == 1
        for line in generated.splitlines()
    )

    result = mp.evaluate_mask(generated)
    assert result.cost == EXPECTED_COST
    assert result.n_instances == 1_024
    assert result.recovery == EXPECTED_DEV_SUCCESSES / result.n_instances


def test_scalar_and_vector_evaluators_agree():
    ir = (HERE / "submissions" / "projected_static40_53998.ir").read_text(encoding="utf-8")
    sim_scalar, scalar_cost, scalar_in = mp._compile_ir(ir, mp.OP_CAP)
    run_vec, vec_cost, vec_in = mp._compile_vector(ir, mp.OP_CAP)
    assert scalar_cost == vec_cost == EXPECTED_COST
    assert scalar_in == vec_in == 594

    dev_in, _dev_m, _meta = mp.mask_suite()
    vec_out = run_vec(dev_in[:16])
    for i in range(16):
        assert sim_scalar([int(v) for v in dev_in[i]]) == [int(v) for v in vec_out[i]]


def test_weight_predicates_exhaustive():
    sub.verify_predicates_exhaustive()


def test_audit_json_structure_and_band_margin():
    audit_path = HERE / "submissions" / "projected_static40_53998_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["ir_sha256"] == EXPECTED_SHA256
    assert audit["cost"] == EXPECTED_COST
    assert audit["lines"] == EXPECTED_LINES
    assert audit["dev"]["successes"] == EXPECTED_DEV_SUCCESSES
    assert audit["dev"]["denominator"] == 1_024
    assert audit["dev"]["recovery"] == EXPECTED_DEV_SUCCESSES / 1_024

    for key, summary_key, expected_draws in (
        ("official_frontier_suites", "official_frontier_summary", 16),
        ("heldout_suites", "heldout_summary", 4),
    ):
        rows = audit[key]
        assert len(rows) == expected_draws
        for row in rows:
            assert row["denominator"] == 2_048
            assert row["successes"] / row["denominator"] == row["recovery"]
            assert row["recovery"] >= 0.40
        summary = audit[summary_key]
        total_successes = sum(row["successes"] for row in rows)
        total_instances = sum(row["denominator"] for row in rows)
        recoveries = [row["recovery"] for row in rows]
        assert summary["draws"] == expected_draws
        assert summary["total_successes"] == total_successes
        assert summary["total_instances"] == total_instances
        assert summary["min_recovery"] == min(recoveries)
        assert summary["mean_recovery"] == total_successes / total_instances
        assert summary["max_recovery"] == max(recoveries)
        assert summary["min_recovery"] >= 0.40

    for draw in audit["fresh_adjudication_draws"]:
        assert draw["instances"] == 2_048
        assert draw["successes"] / draw["instances"] == draw["recovery"]
        assert draw["recovery"] >= 0.40
