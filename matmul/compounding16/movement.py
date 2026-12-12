"""Audit three Rust timing scans and the exact binary cases for paired moves.

The price tables are dual witnesses. Reading a certificate requires no
optimizer. Recomputing the candidate ranking uses the native timing-scan
executable. Solver timings and floating-point objectives are immaterial.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from fractions import Fraction
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core
from . import archive as A,relayproof
from .timing import labels
from .clock_study import encoded

HERE=A.HERE/"packing"/"movement"
BIN=A.HERE/"packing"/"target"/"release"/"timing-scan"
PARENT="43cb9b9be154e3430bea1998f37ab1b78fb9ce295231f5d8e5896da56fa41882"
# Constructive witnesses from the independent sparse schedule solver.
WITNESSES={(-1,-1):PARENT,(-1,1):"f5bbadb3",(1,-1):"a11f04c6",(1,1):"ccb8f0fb"}


def save(raw):
    digest=sha256(raw).hexdigest()
    (HERE/(digest+".json.gz")).write_bytes(gzip.compress(raw,mtime=0))
    return digest


def read(digest):
    raw=gzip.decompress((HERE/(digest+".json.gz")).read_bytes())
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Mismatched movement proof")
    return raw


def capture():
    HERE.mkdir(parents=True,exist_ok=True)
    def prices(tag):
        return (A.WORK/f"carriers/relay-{tag}"/(PARENT[:16]+".relay.json")).read_bytes()
    center=save(prices("fork-hot16-61596"))
    rows=[]
    for kind in ("sum","mul","carry"):
        tag=f"move-{kind}-joint-61596"
        run=json.loads((A.WORK/f"scan-{tag}.json").read_bytes())
        if run["sha"]!=PARENT or run["center"]!=center or not run["relay"]:
            raise ValueError("Unexpected movement center")
        rows.append(dict(kind=kind,proof=save(prices(tag)),parent=PARENT,child=PARENT,center=center,
            deltas=run["deltas"],digest=sha256(encoded(run["detail"])).hexdigest()))
    for signs,prefix in WITNESSES.items():
        name="move-branch-52-"+"-".join("on" if sign>0 else "off" for sign in signs)
        log=json.loads((A.WORK/f"relay-{name}.log").read_bytes())
        if log["conditions"]!=[a*b for a,b in zip(signs,(150,2201))]:
            raise ValueError("Incorrect disjunction")
        body=A.fetch(prefix)
        witness=sha256(body).hexdigest()
        payload=dict(conditions=log["conditions"],weight=log["weight"],prices=json.loads(prices(name)))
        rows.append(dict(kind="case",proof=save(encoded(payload)),parent=PARENT,child=witness))
    # Matched alternative. Move the first pair one operation less.
    payload=dict(conditions=[150,2201],weight=18,
        prices=json.loads(prices("move-branch-near-on-on")))
    rows.append(dict(kind="adjacent",proof=save(encoded(payload)),parent=PARENT,
        child=sha256(A.fetch("8e93a0e55b9d2d1d")).hexdigest()))
    return rows


def branch_check(body,payload):
    """Check a conditional lower bound, including both signed incentives."""
    if set(payload)!={"conditions","weight","prices"} or not payload["conditions"]:
        raise ValueError("Missing conditions")
    return relayproof.check(body,payload["prices"],branch=payload["conditions"],weight=payload["weight"])


def check_trace(start,child,slots,conditions):
    # These witnesses retain all original raw copy sites. Verify the
    # shifted operation order, output identities and both input ports.
    original=labels(relayproof.flatten(core.parse_ir(start.decode()))[0])
    result=labels(relayproof.flatten(core.parse_ir(child.decode()))[0])
    ranks=[0]
    for code,_ in original:
        ranks.append(ranks[-1]+(code=="mul"))
    selected={v for v in conditions if v>0}
    omitted=selected|{v+1 for v in selected}
    by_gap=defaultdict(list)
    used=set()
    for gap,v in slots:
        if v not in omitted:
            continue
        op=original[v-1]
        if v in selected:
            if op[0]!="mul" or used.intersection(op[1]):
                raise ValueError("Multiple shifted requests for one input")
            used.update(op[1])
        by_gap[gap].append(op)
    expected=[]
    for i,op in enumerate(original):
        expected.extend(by_gap[i])
        if i+1 not in omitted:
            expected.append(op)
    if expected!=result:
        raise ValueError("The witness disagrees with the fixed execution times")
    return [ranks[abs(v)] for v in conditions]


def audit(row):
    body=A.fetch(row["parent"])
    candidate=A.fetch(row["child"])
    if row["parent"]!=PARENT:
        raise ValueError("Unexpected movement parent")
    before=core.verify_ir(body.decode())
    after=core.verify_ir(candidate.decode())
    item={**row,"score":before["score"],"best":after["score"]}
    payload=json.loads(read(row["proof"]))
    branch=row["kind"] in ("case","adjacent")
    prices=payload["prices"] if branch else payload
    spec=prices["relay_paths"]
    motion=spec["motion"]
    if spec["scope"]!="sums" or spec["owners"] or prices["input_trees"]!={"first":0,"count":512}:
        raise ValueError("Unexpected search domain")
    slots=motion["slots"]
    layout={"slots":slots,"products":motion["products"],"carry":motion["carry"]}
    item["domain"]=sha256(encoded(layout)).hexdigest()
    if branch:
        if not motion["carry"]:
            raise ValueError("Not a paired schedule")
        bound=branch_check(body,payload)
        values=payload["conditions"]
        ranks=check_trace(body,candidate,slots,values)
        item.update(conditions=values,weight=payload["weight"],ranks=ranks,
            delta={k:after["read_costs"][k]-v for k,v in before["read_costs"].items()})
    else:
        if row["child"]!=row["parent"]:
            raise ValueError("Missing moved witness")
        bound=relayproof.check(body,prices)
        with TemporaryDirectory() as tmp:
            src,dest=Path(tmp)/"center.json",Path(tmp)/"scan.json"
            src.write_bytes(read(row["center"]))
            subprocess.run([BIN,PARENT,"--kind",row["kind"],"--limit","52","--per-output","2",
                "--deltas",",".join(map(str,row["deltas"])),"--jobs","1","--prices",src,
                "--out",dest],check=True,capture_output=True)
            data=json.loads(dest.read_bytes())
        if (any(data[k]!=v for k,v in layout.items()) or data["sha"]!=PARENT or
                data["center"]!=row["center"] or data["bound"]!=before["score"]*data["unit"] or
                sha256(encoded(data["detail"])).hexdigest()!=row["digest"]):
            raise ValueError("Movement scan changed")
        if data["selected"]!=[r[:-1] for r in data["detail"] if r[-1]]:
            raise ValueError("Movement selection mismatch")
        item.update(tested=len(data["detail"]),positive=sum(r[4]>0 for r in data["detail"]),
            selected=len(data["selected"]),ranks=[r[3] for r in data["selected"]])
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"prices.json"
        path.write_bytes(encoded(prices))
        cmd=[BIN.with_name("relay-bound")]
        if branch:
            cmd.extend(["--branch",",".join(map(str,payload["conditions"])),"--charge",str(payload["weight"])])
        native=json.loads(subprocess.run([*cmd,path],check=True,capture_output=True).stdout)
        if native["sha"]!=PARENT or native["conditional"]!=branch or Fraction(native["bound"],native["unit"])!=bound:
            raise ValueError("Native motion bound differs from the independent checker")
    if bound>after["score"]:
        raise ValueError("Bound exceeds its feasible witness")
    item.update(lower=str(bound),ceiling=math.ceil(bound))
    return item


def summarize(rows):
    scans=rows[:3]
    cases=rows[3:7]
    if [r["kind"] for r in scans]!=["sum","mul","carry"] or any(
        r["parent"]!=PARENT or r["child"]!=PARENT or r["selected"]!=52 or
        r["tested"]<r["positive"] or r["positive"]<r["selected"] for r in scans):
        raise ValueError("Invalid selection summary")
    if len(cases)!=4 or {tuple(r["conditions"]) for r in cases}!=set(product((-150,150),(-2201,2201))):
        raise ValueError("Binary cases do not cover the paired schedule")
    for row in cases:
        if (row["kind"]!="case" or row["ranks"]!=[69,877] or row["parent"]!=PARENT or
            row["domain"]!=scans[2]["domain"] or row["best"]!=row["ceiling"] or
            sum(row["delta"].values())!=row["best"]-row["score"]):
            raise ValueError("Inconsistent branch summary")
    if any(math.ceil(Fraction(r["lower"]))!=r["ceiling"] for r in rows):
        raise ValueError("Mismatched exact and integer bounds")
    if any(r["ceiling"]!=r["score"] for r in scans[:2]) or min(r["best"] for r in cases)!=scans[2]["score"]:
        raise ValueError("Study does not establish optimality")
    if len(rows)>7:
        alt=rows[7]
        same=next(x for x in cases if x["conditions"]==[150,2201])
        def layout(case):
            spec=json.loads(read(case["proof"]))["prices"]["relay_paths"]["motion"]
            return {k:spec[k] for k in ("slots","products","carry")}
        offer=layout(same)
        if [x for x in offer["slots"] if x[1] in (150,151)]!=[[153,150],[153,151]]:
            raise ValueError("Missing later slot")
        for slot in offer["slots"]:
            if slot[1] in (150,151):
                slot[0]=152
        if (len(rows)!=8 or alt["kind"]!="adjacent" or alt["conditions"]!=same["conditions"]
            or alt["ranks"]!=same["ranks"] or alt["parent"]!=same["parent"]
            or alt["best"]!=alt["ceiling"] or alt["best"]!=alt["score"] or layout(alt)!=offer
            or sum(alt["delta"].values())!=alt["best"]-alt["score"]):
            raise ValueError("The adjacent position test is not matched")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--file",type=Path,help="Check a downloaded conditional witness")
    parser.add_argument("--program",type=Path,help="Original IR for --file")
    args=parser.parse_args()
    A.check_scorer()
    if args.file:
        payload=json.loads(args.file.read_bytes())
        body=args.program.read_bytes() if args.program else A.fetch(PARENT)
        print(payload["conditions"],branch_check(body,payload))
        return
    file=HERE/"cases.json"
    records=capture() if args.capture else json.loads(file.read_bytes())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results=[]
        for item in pool.map(audit,records):
            print(item["kind"],item.get("conditions",[]),item["lower"],item["best"],flush=True)
            results.append(item)
    summarize(results)
    if args.capture:
        temp=file.with_suffix(".tmp")
        temp.write_text(json.dumps(results,sort_keys=True,indent=2)+"\n")
        temp.replace(file)
    elif results!=records:
        raise ValueError("Movement evidence differs from frozen values")


if __name__=="__main__":
    main()
