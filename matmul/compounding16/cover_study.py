"""Audit the coverage of paired shifts using multiple price vectors.

Each bound conditions selected product shifts and minimizes over the
remaining choices. No floating-point LP objective, solver status or claimed
branch restriction contributes to the final lower bound.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from matmul.submissions.search_64431 import core
from . import archive as A, relayproof
from .clock_study import encoded

HERE = A.HERE / "packing" / "cover"
BIN = A.HERE / "packing" / "target" / "release"
PARENT = "6397a40193f1451ab01263d4041a2c630b1ccee38a4f26403d1c20f8097fb5d7"
KEEP = [4186, 5409, 2124, 4142, 2200, 157]
DIRECTIONS = [
    "carry-joint-61594",
    "branch-60-A1",
    *[f"branch-60-D0{i}{j}1" for i, j in product(range(2), repeat=2)],
    *[f"branch-60-F0{i}{j}0{k}{l}" for i, j, k, l in product(range(2), repeat=4)],
]


@dataclass(frozen=True)
class Scope:
    parent:str
    score:int
    keep:tuple[int,...]
    directions:tuple[str,...]
    source:str
    limit:int
    scaled_center:int
    filename:str
    length:int=60
    batch:str="joint"
    sites:int=0
    probe:str=""

STANDARD=Scope(PARENT,61594,tuple(KEEP),tuple(DIRECTIONS),"self-61594",1,61594000000,"cases.json")
PROJECTED=Scope("ace7498f48017841dd3e065b9b79830884f7fb228f2f7813d20aa26c929df99b",61574,(4768,5207,7057,9193),
    ("carry-joint-61574",*("projected-61574-"+bits for bits in ("0000","1000","0010","1010","1110","1011","1111"))),
    "fork-hot16-61574",2,61573999996,"projected.json")
TURNS=Scope("7347543d579d091cb0834bb1f659b3101aeeaae368fec9570a5ab262f5fc6fef",61572,(3687,5430,8701),
    ("carry-joint-61572",*(f"@masks-turns572b/mask-{m:04}" for m in range(8))),
    "fork-hot16-61572",2,61571999923,"turns.json")
WIDE=replace(TURNS, length=96, limit=3, batch="wide", filename="wide.json",
    directions=("carry-wide-61572",*(f"@masks-wide572/mask-{m:04}" for m in range(8))))

COMBINED=Scope("ef617f63041784c7e2b57bb40016329ffcf37175a2359830ad83d350073a0c66",61576,
    (151,145,154,6707,7285),
    ("multi2-sites-carry-61576","@masks-multiple576/mask-0000","@masks-multiple576/mask-0001",
     *(f"@masks-multiple576b/mask-{m:04}" for m in (4,5,8,9,10,11,13,14,16,17,20,21,24,25,29))),
    "fork-hot16-61576",2,61575999781,"combined.json",length=52,sites=2058,probe="sites-61576")

EXPANDED=replace(WIDE, sites=1889,probe="sites-fork-61572",keep=(3687,5430,7384,8701),
    directions=("wide-sites-carry-61572",*(f"@masks-broad572/mask-{m:04}" for m in (0,1,2,4,6,8,9,10,12,14,15))),
    filename="expanded.json")

def key_for(score, length, sites=0):
    base = str(score) if length == 60 else f"{score}-{length}"
    return base + "-sites" if sites and length == 96 else base

SCOPES={key_for(s.score, s.length, s.sites):s for s in (STANDARD,PROJECTED,TURNS,WIDE,COMBINED,EXPANDED)}

def save(name,scope=STANDARD):
    key = scope.parent[:16]
    folder=name.removeprefix("move-@") if name.startswith("move-@") else ("relay-"+name)
    path = A.WORK / "carriers" / folder / (key + ".relay.json")
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    (HERE / f"{digest}.json.gz").write_bytes(gzip.compress(data, mtime=0))
    return digest


def read(digest):
    raw = gzip.decompress((HERE / f"{digest}.json.gz").read_bytes())
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Movement proof digest mismatch")
    return raw


def check_one(job):
    key, digest, kept = job
    body = A.fetch(key)
    start = time.perf_counter()
    actual = relayproof.check(body, json.loads(read(digest)), keep=list(kept))
    elapsed = time.perf_counter() - start
    return actual, elapsed


def scan(center, slots, opts,scope=STANDARD):
    with TemporaryDirectory() as d:
        path = Path(d) / "center.json"
        path.write_bytes(read(center))
        output = path.with_name("offers.json")
        subprocess.run(
            [
                BIN / "timing-scan",
                scope.parent,
                "--kind",
                "carry",
                "--limit",
                str(scope.length),
                "--per-output",
                "2",
                "--deltas",
                ",".join(map(str, opts["deltas"])),
                "--jobs",
                "1",
                "--prices",
                path,
                "--out",
                output,
            ],
            check=True,
            capture_output=True,
        )
        data = json.loads(output.read_bytes())
    if (
        data["slots"] != slots
        or data["sha"] != scope.parent
        or data["center"] != center
        or data["selected"] != [r[:-1] for r in data["detail"] if r[-1]]
        or sha256(encoded(data["detail"])).hexdigest() != opts["digest"]
        or data["unit"]!=1000000 or data["bound"] != scope.scaled_center
        or not data["carry"]
    ):
        raise ValueError("Rust shift ranking changed")
    by_op = {r[1]: r for r in data["selected"]}
    bits = [by_op[k][:4] for k in list(scope.keep)]
    return dict(
        bits=bits,
        tested=len(data["detail"]),
        positive=sum(r[4] > 0 for r in data["detail"]),
        selected=len(data["selected"]),
    )


def validate(row):
    scope=SCOPES.get(key_for(row["score"],row["selected"],row.get("sites",0)))
    if scope is None or row.get('moves_per_input',1)!=scope.limit:
        raise ValueError('Different request limit or score')
    if (
        row["parent"] != scope.parent
        or row["score"] != scope.score
        or [r[1] for r in row["bits"]] != list(scope.keep)
        or row["selected"] != scope.length
        or row.get("sites",0) != scope.sites
        or row["width"] != len(list(scope.keep))
        or len(row["tables"]) != len(scope.directions)
    ):
        raise ValueError("Invalid movement coverage summary")
    if len(set(t["proof"] for t in row["tables"])) != len(row["tables"]):
        raise ValueError("Repeated price table")
    for t in row["tables"]:
        if (
            t["unit"] <= 0
            or len(t["cost"]) != 1 << len(list(scope.keep))
            or not all(type(c) is int or (scope.sites and c is None) for c in t["cost"])
        ):
            raise ValueError("Invalid integral price table")
    if (
        sum(row["components"]) != row["selected"]
        or not 0 < int(row["legal"]) <= 2 ** row["selected"]
    ):
        raise ValueError("Improper movement components")
    for mask, (best, which) in enumerate(row["cases"]):
        if any(t["cost"][mask] is None for t in row["tables"]):
            if (mask==0 or best is not None or which is not None
                or not all(t["cost"][mask] is None for t in row["tables"])):
                raise ValueError(f"Inconsistent feasibility for case {mask}")
            continue
        if type(which) is not int or not 0<=which<len(row["tables"]):
            raise ValueError("Invalid winning table")
        bounds = [Fraction(t["cost"][mask], t["unit"]) for t in row["tables"]]
        if (
            max(bounds) != Fraction(best)
            or bounds[which] != max(bounds)
            or math.ceil(Fraction(best)) < row["score"]
        ):
            raise ValueError(f"Uncovered case {mask}")
    if (
        len(row["cases"]) != 1 << len(list(scope.keep))
        or Fraction(row["cases"][0][0]) > row["score"]
    ):
        raise ValueError("Movement coverage has no witness")
    return row


def verify(capture=False,jobs=1,scope=STANDARD):
    if jobs < 1:
        raise ValueError("Invalid concurrency")
    body = A.fetch(scope.parent)
    if (
        core.verify_ir(body.decode())["score"] != scope.score
        or sha256(body).hexdigest() != scope.parent
    ):
        raise ValueError("Invalid program witness")
    manifest = HERE / scope.filename
    if capture:
        HERE.mkdir(exist_ok=True, parents=True)
        opts = json.loads((A.WORK / f"scan-move-carry-{scope.batch}-{scope.score}.json").read_bytes())
        center = save(scope.source,scope)
        opts = dict(
            deltas=opts["deltas"], digest=sha256(encoded(opts["detail"])).hexdigest()
        )
        proofs = [save("move-" + s,scope) for s in scope.directions]
    else:
        source = validate(json.loads(manifest.read_bytes()))
        opts = source["ranking"]
        center = source["center"]
        proofs = [r["proof"] for r in source["tables"]]
    if relayproof.check(body, json.loads(read(center))) != scope.score:
        raise ValueError("Incomplete price center")
    with TemporaryDirectory() as d:
        sites=[]
        if scope.sites:
            from .relay_study import SITE_RUNS
            src, args = SITE_RUNS[scope.probe]
            if src!=scope.source or "|" in args:
                raise ValueError("Invalid input site selector")
            initial=Path(d)/"center.json"
            initial.write_bytes(read(center))
            output=Path(d)/"sites.json"
            subprocess.run([BIN/"probe",scope.parent,"--jobs","1","--center",initial,"--out",output,*args.split()],check=True, capture_output=True)
            selected=json.loads(output.read_bytes())
            sites=selected["sites"]
            if selected["sha"]!=scope.parent or len(sites)!=selected["selected"] or len(sites)!=scope.sites:
                raise ValueError("Mismatched copy site selection")
        files = []
        slots = None
        for i, key in enumerate(proofs):
            data = read(key)
            paths = json.loads(data)["relay_paths"]
            spec = paths["motion"]
            slots = slots or spec["slots"]
            if (not spec["carry"] or spec["slots"]!=slots or spec.get("moves_per_input",1)!=scope.limit or paths.get("sites",[])!=sites):
                raise ValueError("Mismatched product timing options")
            file = Path(d) / f"{i}.json"
            file.write_bytes(data)
            files.append(file)
        rows = [
            json.loads(line)
            for line in subprocess.check_output(
                [BIN / "cover", ",".join(map(str, list(scope.keep))), *files]
            ).splitlines()
        ]
    result = dict(
        parent=scope.parent,
        score=scope.score,
        center=center,
        ranking=opts,
        **scan(center,slots,opts,scope),
        width=len(list(scope.keep)),
    )
    if scope.limit>1:result["moves_per_input"]=scope.limit
    if scope.sites:result["sites"]=scope.sites
    elapsed = []
    tables = []
    with ProcessPoolExecutor(jobs) as pool:
        replay = pool.map(check_one, [(scope.parent,k,scope.keep) for k in proofs])
        for i, (digest, r, (actual, seconds)) in enumerate(
            zip(proofs, rows, replay, strict=True)
        ):
            if (
                r["keep"] != list(scope.keep)
                or r["sha"] != scope.parent
                or r["score"] != scope.score or r["moves_per_input"]!=scope.limit or r["sites"]!=scope.sites
                or actual["original"] != Fraction(r["base"], r["unit"])
                or actual["conflicts"] != r["exclusions"]
                or actual["cost"] != [Fraction(v, r["unit"]) if v is not None else None for v in r["cost"]]
            ):
                raise ValueError(
                    f"Rust and independent price tables disagree at {digest}"
                )
            if i == 0:
                result.update(
                    components=actual["components"],
                    legal=str(actual["count"]),
                    conflicts=actual["conflicts"],
                )
            elif result["components"] != actual["components"] or result["legal"] != str(
                actual["count"]
            ):
                raise ValueError("Inconsistent shift domain")
            print(
                f"{i + 1}/{len(rows)} matched all {len(r['cost'])} exact costs for {digest[:12]}.",
                flush=True,
            )
            tables.append(dict(proof=digest, unit=r["unit"], cost=r["cost"]))
            elapsed.append([r["seconds"], seconds])
    cases = []
    for mask in range(1 << len(list(scope.keep))):
        if all(t["cost"][mask] is None for t in tables):
            cases.append([None,None])
            continue
        best, i = max(
            (Fraction(t["cost"][mask], t["unit"]), -j) for j, t in enumerate(tables)
        )
        cases.append([str(best), -i])
    result.update(cases=cases, tables=tables)
    validate(result)
    if capture:
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(manifest)
    if result != json.loads(manifest.read_bytes()):
        raise ValueError("Movement summary changed")
    print(
        f"All {len(cases)} cases verified for {result['legal']} possible shift patterns. Exact optimum {scope.score:,}."
    )
    print(
        "Elapsed seconds across the Rust and independent checks",
        list(map(sum, zip(*elapsed))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--score",choices=SCOPES)
    args=p.parse_args()
    for scope in (SCOPES.values() if args.score is None else [SCOPES[args.score]]):
        verify(args.capture,args.jobs,scope)
