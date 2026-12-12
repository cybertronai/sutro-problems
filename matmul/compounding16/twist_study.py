"""Validate and present frozen Rust prices for contraction permutations."""

import argparse
import gzip
import json
import re
import subprocess
from functools import lru_cache
from hashlib import sha256

from . import archive, relayproof, paired_study, demand_study

ROOT = archive.HERE / "packing/twists"


def files():
    return (
        sorted(ROOT.glob("*.json*"))
        + sorted(paired_study.ROOT.glob("*.json"))
        + demand_study.files()
    )


def download(digest):
    for path in [
        *ROOT.glob("*.relay.json"),
        *paired_study.ROOT.glob("*.json"),
        *demand_study.files(),
    ]:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() == digest:
            return raw
    return None


def analyze(row):
    """Check all cycle lengths by constructing feasible vertex potentials."""
    if len(row) != 256 or any(type(v) is not int for v in row):
        raise ValueError("Invalid 16 by 16 price table")
    if any(row[17 * k] for k in range(16)):
        raise ValueError("Identity must have zero cost")
    # Start with a zero-cost edge from an extra source to each vertex.
    # After convergence each arc costs at least potential[end]-potential[start].
    # These differences sum to zero over every cycle in a permutation.
    price = [0] * 16
    for _ in range(16):
        old = price.copy()
        for k, value in enumerate(old):
            for d, delta in enumerate(row[16 * k : 16 * k + 16]):
                price[d] = min(price[d], value + delta)
        if price == old:
            break
    else:
        raise ValueError("Negative cycle in contraction prices")
    return [
        row[k * 16 + d] + row[d * 16 + k] for k in range(16) for d in range(k + 1, 16)
    ]


def validate(study):
    fixed, reverse, initial = (study[k] for k in ("fixed", "reverse", "initial"))
    key = fixed["sha"]
    fields = ("sha", "score", "unit", "capacity", "inputs", "tied_pairs", "arc_sha256")
    if (
        not re.fullmatch(r"[a-f0-9]{64}", key)
        or any(fixed[k] != reverse[k] for k in fields)
        or initial["sha"] != key
        or initial["score"] != fixed["score"]
        or initial["negative_pairs"] != len(initial["pairs"])
        or initial["negative_cells"] != len(initial["permutations"])
        or not 1 <= fixed["unit"] <= 1_000_000
        or fixed["base"] != fixed["inputs"] + fixed["outputs"] - fixed["capacity"]
        or fixed["lower"] != fixed["base"]
        or fixed["base"] != fixed["unit"] * fixed["score"]
        or fixed["ceiling"] != fixed["score"]
        or fixed["negative_cells"]
        or fixed["negative_pairs"]
        or fixed["raw_changes"] != 512 * 16 * 15
    ):
        raise ValueError("Inconsistent permutation results")
    file = ROOT / (key[:16] + ".relay.json")
    proof = file.read_bytes()
    cert = json.loads(proof)
    if (
        cert["ir_sha256"] != key
        or cert["input_trees"] != {"first": 0, "count": 512}
        or cert["relay_paths"]["scope"] != "sums"
        or cert["relay_paths"]["owners"]
        or not set(cert["relay_paths"])
        <= {"scope", "owners", "stripped_ops", "expanded_prices"}
    ):
        raise ValueError("Unexpected contraction price domain")
    matrix = gzip.decompress((ROOT / (key[:8] + ".json.gz")).read_bytes())
    if sha256(matrix).hexdigest() != fixed["arc_sha256"]:
        raise ValueError("Cost matrices differ")
    costs = [analyze(row) for row in json.loads(matrix)]
    if len(costs) != 256 or sum(row.count(0) for row in costs) != fixed["tied_pairs"]:
        raise ValueError("Incorrect pair count")
    return {
        "sha": key,
        "score": fixed["score"],
        "unit": fixed["unit"],
        "pairs": costs,
        "tied": fixed["tied_pairs"],
        "proof": sha256(proof).hexdigest(),
        "first": initial["pairs"],
        "firstUnit": initial["unit"],
        "digest": fixed["arc_sha256"],
        "bound": fixed["lower"],
    }


@lru_cache(maxsize=2)
def read(revision):
    rows = [validate(s) for s in json.loads((ROOT / "checks.json").read_bytes())]
    pair = paired_study.read()
    found = [r for r in rows if r["sha"] == pair["forward"]["sha"]]
    if len(found) != 1:
        raise ValueError("Missing or repeated two-read program")
    row = found[0]
    row["paired"] = paired_study.validate(pair, row["sha"], row["score"])
    row["wider"] = [
        demand_study.validate(demand_study.read(n), n, row["sha"], row["score"])
        for n in demand_study.cases()
    ]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--both", action="store_true", help="Repeat the forward tree search too"
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Also rerun the exhaustive forward check of every two-read combination",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        help="Replay the larger read limits too. Use with --both to test both directions",
    )
    args = parser.parse_args()
    binaries = ROOT.parent / "target/release"
    for study in json.loads((ROOT / "checks.json").read_bytes()):
        info = validate(study)
        key = info["sha"]
        file = ROOT / (key[:16] + ".relay.json")
        base = relayproof.check(archive.fetch(key), json.loads(file.read_bytes()))
        if base != info["score"]:
            raise ValueError(
                "Independent arithmetic and transfer calculation disagrees"
            )
        result = json.loads(
            subprocess.check_output([binaries / "backcheck", str(args.jobs), file])
        )
        if {k: v for k, v in result.items() if k not in ("states", "seconds")} != {
            k: v for k, v in study["reverse"].items() if k != "states"
        }:
            raise ValueError("Reverse search differs from archived result")
        if args.both:
            forward = json.loads(
                subprocess.check_output([binaries / "twist", key, file, str(args.jobs)])
            )
            if any(forward[k] != v for k, v in study["fixed"].items() if k != "states"):
                raise ValueError("Forward search differs from archived result")
        print(key[:16], base, info["tied"], "tied swaps", info["digest"], flush=True)
    paired_study.replay(binaries, args.jobs, args.paired)
    if args.wide:
        demand_study.replay(binaries, args.jobs, args.both)


if __name__ == "__main__":
    main()
