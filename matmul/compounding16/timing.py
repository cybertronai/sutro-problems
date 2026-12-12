"""Verify the copy timing studies, including membership in the priced schedule.

The optimizer runs in Rust. This check is intentionally independent. It
compares each program with its advertised search space and recalculates
both its energy and the bound using exact arithmetic.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core

from . import archive as A, sumproof
from .verify import certificate

FOLDER = A.HERE / "packing" / "timing"
CASES = (
    ("trees-62036", "Existing sites", []),
    ("before-62036-A", "Before products", ["--sites", "before", "--site-budget", "2"]),
    ("trees-61644", "Existing sites", []),
    ("before-61644-A", "Before products", ["--sites", "before", "--site-budget", "2"]),
    ("slide-61644-A", "Shift by four", ["--sites", "slide", "--site-budget", "2", "--distance", "4"]),
    ("slideA-repair-61643", "Integer repair", ["--sites", "slide", "--site-budget", "2", "--distance", "4"]),
    ("slideC-61640", "Shift by two", ["--sites", "slide", "--site-budget", "4", "--distance", "2", "--seed", "15"]),
    ("slideA-61638", "Shift by four", ["--sites", "slide", "--site-budget", "2", "--distance", "4"]),
    ("everyMul-61639", "Before all products", ["--sites","before","--site-budget","16"]),
    ("guided-products-61638","Near products",["--mode","products","--span","24","--budget","3","--policy","gain"]),
    ("guided-far-61625","Wider search",["--mode","both","--span","384","--budget","4","--policy","energy","--spacing","20","--left"]),
    ("guided-both-61617","Mixed placements",["--mode","both","--span","90","--budget","6","--policy","balanced"]),
    ("guided-left-61617","Earlier prices",["--mode","copies","--span","270","--budget","5","--policy","gain","--left"]),
)


def labels(p):
    coordinates = {v: i for i, block in enumerate(sumproof._groups(p)) for v in block}
    origin = list(p.inputs)
    events = []
    for op in p.ops:
        if op.code == "copy":
            r = origin[op.src[0]]
            origin.append(r)
            events.append(("copy",r))
        elif op.code == "mul":
            events.append(("mul",tuple(sorted(origin[v] for v in op.src))))
            origin.append(None)
        else:
            events.append(("add",coordinates[op.dest]))
            origin.append(None)
    return events


def match(source, child, sites):
    """Match the child's operations in order, skipping only dormant copies."""
    base = labels(core.parse_ir(source.decode()))
    candidate = labels(core.parse_ir(child.decode()))
    return match_events(base,candidate,sites)


def match_events(base,candidate,sites):
    """Match the earliest compatible optional read in each gap."""
    slots = {}
    for gap,r in sites:
        slots.setdefault(gap,[]).append(("copy",r))
    cursor = used = removed = old = 0
    for gap, op in enumerate(base):
        for option in slots.get(gap, ()):
            if cursor < len(candidate) and candidate[cursor] == option:
                used += 1
                cursor += 1
        if op[0] == "copy":
            old += 1
        if cursor < len(candidate) and candidate[cursor] == op:
            cursor += 1
        elif op[0] == "copy":
            removed += 1
        else:
            raise ValueError(f"Different arithmetic instruction at {gap+1}")
    if cursor != len(candidate):
        raise ValueError("Child has operations outside the timing model")
    return old, used, removed


def checked(record):
    parent, key = record["parent"], record["child"]
    before, after = A.fetch(parent), A.fetch(key)
    old = core.verify_ir(before.decode())
    new = core.verify_ir(after.decode())
    proof = (FOLDER/(record["proof"]+".json.gz")).read_bytes()
    payload = gzip.decompress(proof)
    if sha256(payload).hexdigest() != record["proof"]:
        raise ValueError("Timing certificate checksum mismatch")
    data = json.loads(payload)
    tree = data["input_trees"]
    if tree["count"] != 512 or data.get("regrouping") is not True:
        raise ValueError("Expected free input routing and sum grouping")
    sites = tree.get("sites",[])
    original, used, removed = match(before,after,sites)
    with TemporaryDirectory() as temp:
        path=Path(temp)/"case.json"
        path.write_bytes(payload)
        bound=certificate(before,path)
        extra={}
        if "center" in record:
            center=record["center"]
            raw=gzip.decompress((FOLDER/(center+".json.gz")).read_bytes())
            if sha256(raw).hexdigest()!=center:
                raise ValueError("Invalid reference prices")
            ref=Path(temp)/"center.json"
            ref.write_bytes(raw)
            out=Path(temp)/"choices.json"
            subprocess.run([str(A.HERE/"packing/target/release/probe"),parent,"--out",str(out),"--jobs","1","--center",str(ref),*record["args"]],check=True,stdout=subprocess.DEVNULL)
            data=json.loads(out.read_bytes())
            if data["sites"]!=sites or data["sha"]!=parent:
                raise ValueError("Copy locations do not match Rust replay")
            extra=dict(center=center,tested=data["trials"])
    if math.ceil(bound) != new["score"]:
        raise ValueError(f"The integer bound {bound} and program {new['score']} disagree")
    return dict(**extra,**{k:record[k] for k in ("name","title","args","parent","child","proof")},
                score=old["score"],best=new["score"],lower=str(bound),before=old["read_costs"],
                after=new["read_costs"],copies=original,sites=len(sites),used=used,removed=removed)


def capture():
    FOLDER.mkdir(exist_ok=True,parents=True)
    records=[]
    for name,title,args in CASES:
        case=json.loads((A.WORK/f"rent-{name}.log").read_bytes())
        key=case["sha"]
        path=A.WORK/"carriers"/name/(key[:16]+".certificate.json")
        data=json.loads(path.read_bytes())
        if not case["trees"] or not case["all"] or not case["reduction_edges"] or not data["allows_sums"]:
            raise ValueError("Missing complete witness")
        data["regrouping"]=True
        payload=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
        digest=sha256(payload).hexdigest()
        child=(case["assignment"] or {}).get("sha",key)
        (FOLDER/(digest+".json.gz")).write_bytes(gzip.compress(payload,mtime=0))
        receipt=dict(name=name,title=title,args=args,parent=key,child=child,proof=digest)
        if name.startswith("guided-"):
            center=json.loads((A.WORK/"certs"/(key[:16]+".trees.json")).read_bytes())
            raw=(json.dumps(center,sort_keys=True,separators=(",",":"))+"\n").encode()
            receipt["center"]=sha256(raw).hexdigest()
            (FOLDER/(receipt["center"]+".json.gz")).write_bytes(gzip.compress(raw,mtime=0))
        records.append(receipt)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true",help="Rebuild the study from local Rust outputs")
    parser.add_argument("--jobs",type=int,default=1)
    args=parser.parse_args()
    A.check_scorer()
    summary=FOLDER/"cases.json"
    cases=capture() if args.capture else json.loads(summary.read_bytes())
    with ProcessPoolExecutor(args.jobs) as pool:
        result=[]
        for row in pool.map(checked,cases):
            print(row["name"],row["score"],row["best"],row["lower"],row["used"],row["removed"],flush=True)
            result.append(row)
    if args.capture:
        summary.write_text(json.dumps(result,indent=2)+"\n")
    elif result!=cases:
        raise ValueError("Report disagrees with the verified cases")


if __name__=="__main__":
    main()
