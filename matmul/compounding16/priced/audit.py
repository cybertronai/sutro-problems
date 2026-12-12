"""Cross-check price-search trial outcomes against the shared attempt ledger."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shlex
from statistics import median

from .. import archive, receipts

HERE = Path(__file__).resolve().parent
LANE = "rust_priced"


def history(source):
    if source is None:
        with archive.connect(True) as db:
            scores = dict(db.execute("SELECT sha, score FROM programs"))
            attempts = {
                row["seq"]: dict(row)
                for row in db.execute("SELECT * FROM attempts WHERE lane=?", (LANE,))
            }
        return scores, attempts
    snapshot = receipts.read(source)
    scores = {p["sha"]: p["score"] for p in snapshot["programs"]}
    attempts = {r["seq"]: r for r in snapshot["attempts"] if r["lane"] == LANE}
    return scores, attempts


def audit(rows, scores, attempts):
    summary = Counter()
    seen = set()
    programs = Counter(sha[:16] for sha in scores)
    for trial in rows:
        if programs[trial["reference"]] != 1 or programs[trial["parent"]] != 1:
            raise ValueError(f"Unknown or ambiguous source in {trial['trial']}")
        if trial.get("error"):
            empty = ("receipts", "passes", "improved", "neutral", "unchanged", "seconds")
            score = next(v for k, v in scores.items() if k.startswith(trial["parent"]))
            if any(trial[k] for k in empty) or score != trial["best"] or score != trial["before"]:
                raise ValueError(f"Solver failure mixed with receipts in {trial['trial']}")
            summary["trials"] += 1
            summary["failed_before_submit"] += 1
            continue
        if not trial["receipts"]:
            raise ValueError(f"Missing receipts in {trial['trial']}")
        counts = Counter()
        changes = []
        first = trial["parent"]
        chain = "--chain" in shlex.split(trial["args"])
        expected = first
        best = trial["before"]
        elapsed = 0.0
        for step, seq in enumerate(trial["receipts"]):
            if seq in seen or seq not in attempts:
                raise ValueError(f"Missing or repeated receipt {seq}")
            seen.add(seq)
            rec = attempts[seq]
            parent = rec["parent"]
            child = rec["child"]
            if not child or parent[:16] != expected or scores[child] > scores[parent]:
                raise ValueError(f"Unexpected parent or child in receipt {seq}")
            if not step and scores[parent] != best:
                raise ValueError(f"Unexpected initial score in receipt {seq}")
            counts["passes"] += 1
            if scores[child] < scores[parent]:
                counts["improved"] += 1
                changes.append([step, child[:16], scores[child], rec["status"]])
            elif child == parent:
                counts["unchanged"] += 1
            else:
                counts["neutral"] += 1
            best = min(best, scores[child])
            expected = child[:16] if chain else first
            summary[rec["status"]] += 1
            elapsed += rec["seconds"]
        fields = ("passes", "improved", "neutral", "unchanged")
        if (
            best != trial["best"]
            or changes != trial.get("improvements", [])
            or any(trial[k] != counts[k] for k in fields)
            or abs(trial["seconds"] - elapsed) > 0.0001
            or ("tie" in trial and child[:16] != trial["tie"])
        ):
            raise ValueError(f"Outcome mismatch in {trial['trial']}")
        summary["trials"] += 1
        summary.update(counts)
    return dict(summary)


def check_replays(trials, scores, attempts):
    """Link the replay suite and its price tables to the original trials."""
    data = json.loads((HERE / "replay.json").read_bytes())
    proofs = HERE.parent / "packing/proofs"
    cases = {case["name"]: case for case in data["cases"]}
    if len(cases) != len(data["cases"]):
        raise ValueError("Repeated replay name")
    for case in [*data["cases"], *data["trails"]]:
        name = case["name"]
        row = trials[f"t{case['trial']:03d}"]
        ref = case["reference"]
        parent = case["parent"]
        proof = proofs / f"{ref[:16]}.certificate.json"
        if (
            ref[:16] != row["reference"]
            or scores[parent] != case["before"]
            or any(key not in scores for key in [ref, *case.get("donors", [])])
            or case["certificate"] != sha256(proof.read_bytes()).hexdigest()
            or json.loads(proof.read_bytes())["ir_sha256"] != ref
        ):
            raise ValueError(f"Invalid sources in {name}")
        for step in case.get("steps", [case]):
            seq = step["receipt"]
            rec = attempts[seq]
            if (
                row["receipts"][step["step"]] != seq
                or parent != rec["parent"]
                or step["sha"] != rec["child"]
                or step["score"] != scores[step["sha"]]
                or step["duration"] != round(rec["seconds"], 5)
            ):
                raise ValueError(f"Replay disagrees with receipt {seq} in {name}")
            parent = step["sha"]
        if parent != cases[name]["sha"]:
            raise ValueError(f"Replay chain ends at a different program in {name}")
    bench = json.loads((HERE / "benchmark.json").read_bytes())
    for name in bench["cases"]:
        samples = bench["seconds"][name]
        case = cases[name]
        if (
            len(samples) != bench["pairs"]
            or min(samples) <= 0
            or median(samples) != bench["medians"][name]
            or case["before"] != bench["before"]
            or case["score"] != bench["after"]
            or case["parent"][:16] != bench["parent"]
            or case["sha"][:16] != bench["output"]
        ):
            raise ValueError(f"Inconsistent benchmark for {name}")
    medians = bench["medians"]
    if medians["integer-final"] / medians["graft-final"] != bench["integer_over_relaxation"]:
        raise ValueError("Inconsistent benchmark ratio")
    return {"cases": len(cases), "trails": len(data["trails"]), "pairs": bench["pairs"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ledger", type=Path, default=HERE.parent / "results/ledger.json.gz")
    source.add_argument("--live", action="store_true", help="Read the local archive")
    args = parser.parse_args()
    scores, attempts = history(None if args.live else args.ledger)
    with (HERE / "trials.jsonl").open(encoding="utf-8") as rows:
        ledger = list(map(json.loads, rows))
    summary = audit(ledger, scores, attempts)
    trials = {row["trial"]: row for row in ledger}
    if len(trials) != len(ledger):
        raise ValueError("Repeated trial name")
    summary.update(check_replays(trials, scores, attempts))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
