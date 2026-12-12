"""Reproduce the price experiments from frozen programs without submitting."""
import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from matmul.submissions.search_64431 import core
from .. import archive
from ..verify import certificate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def load_bodies(source, keys):
    if source is None:
        return {key: archive.fetch(key) for key in keys}
    bodies = {}
    with lzma.open(source, "rb") as stream:
        while header := stream.readline(128):
            key, size = header.decode().split()
            if not 0 < int(size) <= 1_000_000:
                raise ValueError(f"Bad size for {key}")
            body = stream.read(int(size))
            if key in keys:
                if sha256(body).hexdigest() != key:
                    raise ValueError(f"Program digest mismatch for {key}")
                bodies[key] = body
                if len(bodies) == len(keys):
                    return bodies
    raise ValueError(f"Missing frozen inputs {sorted(keys - bodies.keys())}")


def check_prices(cases, proofs, bodies, bounds):
    """Recompute the exact fixed-graph lower bound once per price table."""
    seen = set()
    for case in cases:
        ref = case["reference"]
        if ref in seen:
            continue
        path = proofs / f"{ref[:16]}.certificate.json"
        lower = certificate(bodies[ref], path)
        if lower != bounds[ref] or lower > core.verify_ir(bodies[ref].decode())["score"]:
            raise ValueError(f"Allocation bound changed for {ref}")
        seen.add(ref)


def check_run(binary, folder, bodies, proofs, case, step, parent):
    name = case["name"]
    ref = case["reference"]
    proof = proofs / f"{ref[:16]}.certificate.json"
    if sha256(proof.read_bytes()).hexdigest() != case["certificate"]:
        raise ValueError(f"The price certificate changed for {name}")
    root = folder / f"{name}-{step['step']}"
    root.mkdir()

    def save(key):
        path = root / f"{key}.ir"
        path.write_bytes(bodies[key])
        return path

    command = [
        binary, "--file", save(parent), "--reference-file", save(ref),
        "--cert", proof, "--out", root, "--expect", step["sha"],
        "--first", str(step["first"]), "--stop", str(step["stop"]),
        "--seed", str(step["seed"]), "--seconds", "180", *case["args"].split(),
    ]
    for key in case.get("donors", []):
        command.extend(["--donor-file", save(key)])
    raw = subprocess.check_output(command, text=True)
    receipt = json.loads(raw)
    digest = step["sha"]
    body = bodies[parent] if parent == digest else (root / f"0-{digest[:16]}.ir").read_bytes()
    checked = core.verify_ir(body.decode())
    if not (
        receipt["parent"] == parent
        and receipt["sha"] == digest == checked["sha256"]
        and receipt["score"] == step["score"] == checked["score"]
        and receipt["selected"]["count"] == step["count"]
        and receipt["selected"]["tiers"] == step["switches"]
    ):
        raise ValueError(f"Replay mismatch for {name}, step {step['step']}")
    bodies[digest] = body
    return receipt["seconds"]


def main():
    data = json.loads((HERE / "replay.json").read_bytes())
    names = {case["name"] for case in data["cases"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--programs", type=Path, default=BASE / "results/programs.xz")
    source.add_argument("--live", action="store_true", help="Read source programs from the live archive")
    parser.add_argument("--proofs", type=Path, default=BASE / "packing/proofs")
    parser.add_argument("--only", choices=sorted(names), nargs="+")
    parser.add_argument("--trails", action="store_true", help="Replay changed predecessors of each chained result")
    parser.add_argument("--benchmark", type=int, metavar="N",
                        help="Measure the two final graft solvers in N alternating pairs")
    args = parser.parse_args()
    if args.benchmark is not None:
        if args.benchmark < 1:
            parser.error("--benchmark requires at least one pair")
        args.only = ["graft-final", "integer-final"]
    archive.check_scorer()
    chosen = set(args.only or names)
    trails = {t["name"]: t for t in data["trails"]} if args.trails else {}
    cases = [trails.get(c["name"], c) for c in data["cases"] if c["name"] in chosen]
    keys = {key for c in cases for key in (c["parent"], c["reference"], *c.get("donors", []))}
    bodies = load_bodies(None if args.live else args.programs, keys)
    check_prices(cases, args.proofs, bodies, data["allocation_bounds"])
    work = archive.WORK / "priced"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as directory:
        if args.benchmark:
            times = {case["name"]: [] for case in cases}
            print("Checking the digest and score of each result. Durations are in seconds.")
            for i in range(args.benchmark):
                pair = Path(directory) / str(i)
                pair.mkdir()
                for case in cases[::1 if i % 2 == 0 else -1]:
                    seconds = check_run(args.binary.resolve(), pair, bodies, args.proofs,
                                        case, case, case["parent"])
                    times[case["name"]].append(seconds)
            print(json.dumps({"seconds": times,
                              "integer_over_relaxation": median(times["integer-final"]) /
                                                         median(times["graft-final"])}, indent=2))
            return
        for case in cases:
            parent = case["parent"]
            if core.verify_ir(bodies[parent].decode())["score"] != case["before"]:
                raise ValueError(f"Parent score changed for {case['name']}")
            for step in case.get("steps", [case]):
                if "steps" in case and step["sha"] == parent:
                    # This scheduled attempt exhausted its time budget and
                    # the original trace continued with the unchanged parent.
                    print(case["name"], step["step"], "unchanged parent", flush=True)
                    continue
                check_run(args.binary.resolve(), Path(directory), bodies, args.proofs, case, step, parent)
                parent = step["sha"]
                print(case["name"], step["step"], parent[:16], step["score"], flush=True)


if __name__ == "__main__":
    main()
