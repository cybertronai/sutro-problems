"""Export one database snapshot, including the complete evaluation ledger.

By default retain executable bodies for all records, ancestors (including
recombination donors), references, control arms and lane winners. Use --full
for every body. The running database is never modified.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import archive as A, receipts, snapshot, studies

DEFAULT = A.HERE / "results"
PROGRAM_FIELDS = "seq,sha,ts,kind,parent,lane,note,score,operations,costs,peak,depth"


def ledger(db):
    result = {}
    existing = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    for table in (
        "programs",
        "attempts",
        "briefs",
        "sections",
        "mixtures",
        "fusions",
        "fusion_sources",
    ):
        if table in ("fusions", "fusion_sources") and table not in existing:
            result[table] = []
            continue
        fields = PROGRAM_FIELDS if table == "programs" else "*"
        order = {
            "sections": "child,part",
            "fusion_sources": "child,part",
            "fusions": "child",
            "mixtures": "child",
        }.get(table, "seq")
        result[table] = [
            dict(r)
            for r in db.execute(f"SELECT {fields} FROM {table} ORDER BY {order}")
        ]
    for r in result["programs"]:
        for name in ("costs", "operations"):
            r[name] = json.loads(r[name])
    # Pin replay recipes with the evaluated programs. A new search can
    # extend the live list while a previous export is being restored.
    available = {p["sha"] for p in result["programs"]}
    rotations = json.loads((A.HERE / "lab/rotations.json").read_bytes())
    result["rotation_recipes"] = [
        r
        for r in rotations
        if r["parent"] in available
        and all(step["sha"] in available for step in r["rows"])
    ]
    return result


def study_seeds(programs):
    """Resolve the current optional study dependencies once per snapshot."""
    prefixes = tuple(json.loads((A.HERE / "replay_seeds.json").read_bytes()))
    required = {key for key in programs if key.startswith(prefixes)}
    cases = json.loads((A.HERE / "rust/stitch_cases.json").read_bytes())
    for case in cases:
        required.update(key for key in case["donors"] if key in programs)
    for case in json.loads((A.HERE / "joint/cases.json").read_bytes()):
        required.update(
            key
            for key in (case["receipt"]["sha"], case["receipt"]["parent"])
            if key in programs
        )
    for item in [
        *studies.tight_cases(),
        *studies.clock_cases(),
        *studies.transfer_cases(),
        *studies.movement_cases(),
    ]:
        required.update(
            key for key in (item["parent"], item["child"]) if key in programs
        )
    for item in [*studies.timing(), *studies.timing_pairs()]:
        required.update(
            key for key in (item["parent"], item["child"]) if key in programs
        )
    from . import parent_study

    required.update(parent_study.keys().intersection(programs))
    for file in sorted((A.HERE / "lab/corpus").glob("*.parents")):
        required.update(key for key in file.read_text().split() if key in programs)
    for file in sorted((A.HERE / "lab").glob("priority-*.jsonl")):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            for key in [row["parent"], *[item["sha"] for item in row["arms"]]]:
                if key in programs:
                    required.add(key)
    for _, branch in studies.panel_series():
        required.update(s["sha"] for s in branch["steps"] if s["sha"] in programs)
    # The layout chart can open every displayed intermediate. Ties may
    # differ in bytes from the first best body for a construction.
    for design in studies.layouts()["cases"]:
        required.update(key for key, _ in design["path"] if key in programs)
    chart, trials = studies.trajectories()
    for series in chart["series"]:
        required.update(key for _, key, _ in series["path"] if key in programs)
    # Retain tied intermediates too so the restored lane is directly usable.
    for source, target, _, _ in trials.values():
        required.update(key for key in (source, target) if key in programs)
    for batch in studies.movement_replays():
        for trial in batch:
            for step in trial["rows"]:
                required.update(
                    key for key in (step["parent"], step["sha"]) if key in programs
                )
    return required


def selection(data, extra=()):
    programs = {p["sha"]: p for p in data["programs"]}
    required = set(extra)
    lanes = {}
    roots = {}
    descendants = {}
    for p in data["programs"]:
        key = p["sha"]
        root = roots[key] = roots[p["parent"]] if p["parent"] else key
        for mapping, where in ((lanes, p["lane"]), (descendants, root)):
            if where not in mapping or programs[mapping[where]]["score"] > p["score"]:
                mapping[where] = key
        if (
            not p["parent"]
            or p["lane"] in ("panels", "controls", "portfolio")
            or p["note"].startswith("Paired control")
        ):
            required.add(key)
        if key.startswith(
            (
                "646e27ac62532157",
                "eab38b2740e2631a",
                "af743f0317c009be",
                "842dad0e5b5487e3",
                "4f4f1bf1d17baf46",
                "12f5e10485a986ba",
                "91525225af2bb456",
                "15fe5ac82195471b",
                "ab518ca8f81aafa0",
                "6a61eb31f89c",
                "4208f85e6fa5a9ca",
            )
        ):
            required.add(key)
    configured = (
        data["study_programs"] if "study_programs" in data else study_seeds(programs)
    )
    if not set(configured) <= programs.keys():
        raise ValueError("Unrecognized study program in snapshot")
    for recipe in data.get("rotation_recipes", ()):
        required.add(recipe["parent"])
        required.update(row["sha"] for row in recipe["rows"])
    required.update(configured)
    required.update(lanes.values())
    required.update(descendants.values())
    required.update(x["child"] for x in data["attempts"] if x["status"] == "record")
    matched = {
        "controls",
        "rust_controls",
        "rust_copy_controls",
        "rust_map_controls",
        "rust_priority_controls",
        "rust_band_controls",
        "rust_region_controls",
        "rust_recheck_controls",
        "rust_project_factors",
        "rust_turns_matched",
        "rust_ends_matched",
        "rust_ramps_matched",
        "rust_order_grid",
        "rust_turns_controls",
        "rust_turns_isolate",
    }
    for x in data["attempts"]:
        if x["lane"] in matched:
            required.update(key for key in (x["parent"], x["child"]) if key)
    sources = defaultdict(set)
    for s in data["sections"]:
        sources[s["child"]].add(s["donor"])
    for item in data.get("fusion_sources", ()):
        sources[item["child"]].add(item["donor"])
    for m in data.get("mixtures", ()):
        sources[m["child"]].update((m["donor0"], m["donor1"]))
    for p in reversed(data["programs"]):
        if p["sha"] in required:
            if p["parent"]:
                required.add(p["parent"])
            required.update(sources.get(p["sha"], ()))
    return required, lanes, descendants


def metrics(data):
    programs = {r["sha"]: r for r in data["programs"]}
    best = min(programs.values(), key=lambda x: (x["score"], x["seq"]))
    attempts = [r for r in data["attempts"] if r["kind"] in ("trial", "design")]
    counts = Counter(r["status"] for r in attempts)
    history = [
        dict(
            seq=r["seq"],
            ts=r["ts"],
            lane=r["lane"],
            sha=r["child"],
            score=programs[r["child"]]["score"],
        )
        for r in attempts
        if r["status"] == "record"
    ]
    parent_changes = Counter()
    for r in attempts:
        if r["child"] and r["parent"]:
            delta = programs[r["child"]]["score"] - programs[r["parent"]]["score"]
            parent_changes[
                "higher" if delta > 0 else "lower" if delta < 0 else "equal"
            ] += 1
    return dict(
        scorer=A.SCORER_ID,
        seed=A.SEED_ID,
        leader=best,
        attempts=len(attempts),
        verified=len(attempts) - counts["rejected"],
        distinct=counts["record"] + counts["accepted"],
        counts=dict(counts),
        versus_parent=dict(parent_changes),
        records=history,
    )


def freeze(out, full=False, extra=()):
    A.check_scorer()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as d, A.connect(True) as db:
        tmp = Path(d)
        db.execute("BEGIN")
        data = ledger(db)
        meta = metrics(data)
        leader = meta["leader"]
        # A long verification may overlap a new study. Pin the exact study
        # inputs in the hashed ledger so an older snapshot stays restorable.
        requested = study_seeds({p["sha"] for p in data["programs"]})
        requested.update(A.identify(db, k) for k in extra)
        data["study_programs"] = sorted(requested)
        chosen, lanes, desc = selection(data)
        if full:
            chosen = {p["sha"] for p in data["programs"]}
        meta.update(
            last_evaluation=datetime.fromtimestamp(
                data["attempts"][-1]["ts"], timezone.utc
            ).isoformat(),
            full=full,
            included=len(chosen),
            total_programs=len(data["programs"]),
            lane_best=lanes,
            root_best=desc,
        )
        paths = {}
        proof = A.WORK / "certs" / (leader["sha"][:16] + ".certificate.json")
        stronger = A.WORK / "certs" / (leader["sha"][:16] + ".regroup.json")
        if stronger.exists():
            proof = stronger
        published = A.WORK / "proofs" / (leader["sha"] + ".json")
        if published.exists():
            name = json.loads(published.read_bytes())["proof"]
            proof = published.with_name(name + ".proof")
            assert sha256(proof.read_bytes()).hexdigest() == name
        if proof.exists():
            cert = json.loads(proof.read_bytes())
            assert cert["ir_sha256"] == leader["sha"]
            (tmp / "leader.certificate.json").write_bytes(proof.read_bytes())
            meta["leader_certificate"] = True
        else:
            meta["leader_certificate"] = False
        # The archive is append-only. Release the database snapshot once
        # the ledger and hashes are pinned, before lengthy compression.
        blob = db.execute(
            "SELECT ir FROM programs WHERE sha=?", (leader["sha"],)
        ).fetchone()[0]
        ir = gzip.decompress(blob)
        if sha256(ir).hexdigest() != leader["sha"]:
            raise ValueError("Broken leader")
        (tmp / "leader.ir").write_bytes(ir)
        db.commit()
        snapshot.dump(tmp, db, data["programs"], chosen, meta)
        receipts.dump(tmp,data,meta)
        for src in sorted(tmp.iterdir()):
            paths[src.name] = sha256(src.read_bytes()).hexdigest()
            src.replace(out / src.name)
        if not meta["leader_certificate"]:
            (out / "leader.certificate.json").unlink(missing_ok=True)
        meta["checksums"] = paths
        (tmp / "summary.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
        )
        (tmp / "summary.json").replace(out / "summary.json")
    print(
        f"{leader['score']:,} · saved {len(chosen):,} bodies and all {len(data['attempts']):,} evaluation receipts"
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--full", action="store_true")
    p.add_argument("--extra", nargs="*", default=[])
    freeze(**vars(p.parse_args()))
