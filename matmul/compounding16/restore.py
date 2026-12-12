"""Rebuild a new, independently checked research database from a frozen run.

A selected export retains only the original receipts and joins whose program
bodies are present. The complete historical ledger stays in the source folder.
The new directory is installed atomically. An existing run is never overwritten.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import tempfile
import time

from . import archive as A
from .freeze import DEFAULT
from .proofs import publish
from .verify import check_ledger, load, verify_loaded


def subset(data, bodies):
    keys = set(bodies)
    programs = [p for p in data["programs"] if p["sha"] in keys]
    attempts = [
        r
        for r in data["attempts"]
        if (not r["child"] or r["child"] in keys)
        and (not r["parent"] or r["parent"] in keys)
    ]
    briefs = [r for r in data["briefs"] if not r["parent"] or r["parent"] in keys]
    sections = [r for r in data["sections"] if r["child"] in keys]
    mixtures = [r for r in data.get("mixtures", ()) if r["child"] in keys]
    saved = dict(
        programs=programs,
        attempts=attempts,
        briefs=briefs,
        sections=sections,
        mixtures=mixtures,
        fusions=[r for r in data.get("fusions", ()) if r["child"] in keys],
        fusion_sources=[
            r for r in data.get("fusion_sources", ()) if r["child"] in keys
        ],
    )
    check_ledger(saved)
    return saved


def populate(data, bodies):
    with A.connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(A.SCHEMA)
        db.execute("BEGIN IMMEDIATE")
        for table in (
            "programs",
            "attempts",
            "briefs",
            "sections",
            "mixtures",
            "fusions",
            "fusion_sources",
        ):
            fields = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
            names = ",".join(fields)
            params = ",".join(":" + f for f in fields)
            sql = f"INSERT INTO {table}({names}) VALUES({params})"
            for item in data[table]:
                row = item.copy()
                if table == "programs":
                    row["ir"] = gzip.compress(
                        bodies[row["sha"]], compresslevel=3, mtime=0
                    )
                    for name in ("operations", "costs"):
                        row[name] = json.dumps(row[name])
                if set(row) != set(fields):
                    raise ValueError(f"Unexpected schema for {table}")
                db.execute(sql, row)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Restored database failed integrity checks")
    db.close()


def restore(out, folder=DEFAULT, jobs=1, current_studies=False):
    out = out.expanduser().absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    meta, data, bodies = loaded = load(folder)
    verify_loaded(folder, loaded, True, jobs, current_studies=current_studies)
    saved = subset(data, bodies)
    out.parent.mkdir(exist_ok=True, parents=True)
    old = A.WORK
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        try:
            A.WORK = Path(stage) / "replay"
            populate(saved, bodies)
            stamp = dict(
                original_programs=len(data["programs"]),
                original_attempts=len(data["attempts"]),
                restored_programs=len(bodies),
                restored_attempts=len(saved["attempts"]),
                source_verified_at=time.time(),
                snapshot=meta["last_evaluation"],
            )
            (A.WORK / "restored.json").write_text(json.dumps(stamp, indent=2) + "\n")
            if "rotation_recipes" in data:
                (A.WORK / "rotation_recipes.json").write_text(
                    json.dumps(data["rotation_recipes"], sort_keys=True) + "\n"
                )
            latest = {r["lane"]: r for r in saved["briefs"]}
            for lane, b in latest.items():
                if b["status"] in ("active", "queued"):
                    A.brief(
                        lane,
                        "paused",
                        "Restored from a checkpoint. No worker is attached to this direction.",
                        b["parent"],
                    )
            publish(A.SEED.with_suffix(".certificate.json"))
            if meta["leader_certificate"]:
                cert = folder / "leader.certificate.json"
                publish(cert)
                dest = A.WORK / "certs"
                dest.mkdir(exist_ok=True)
                name = meta["leader"]["sha"][:16]
                payload = json.loads(cert.read_bytes())
                # A relay proof is on a timeline with arithmetic copies
                # contracted. Its prices cannot serve as fixed-graph hints.
                if "relay_paths" in payload:
                    suffix=".relay-sites.json" if payload["relay_paths"].get("sites") else ".relay.json"
                    (dest / (name + suffix)).write_bytes(cert.read_bytes())
                else:
                    (dest / (name + ".certificate.json")).write_bytes(cert.read_bytes())
                    prices = payload["capacity_prices"]
                    (dest / (name + ".rents")).write_text(
                        "".join(f"{z} {t} {n / d:.12g}\n" for z, t, n, d in prices)
                    )
            if out.exists() or out.is_symlink():
                raise FileExistsError(out)
            A.WORK.rename(out)
        finally:
            A.WORK = old
    print(
        f"Restored {len(bodies):,} of {len(data['programs']):,} programs and {len(saved['attempts']):,} of {len(data['attempts']):,} receipts to {out}"
    )
    return stamp


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--current-studies",
        action="store_true",
        help="Also require the current study inputs during the full replay",
    )
    restore(**vars(p.parse_args()))
