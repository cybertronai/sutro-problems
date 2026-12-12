"""Verify the frozen execution-time studies independently of the optimizer.

The forward Rust DP prices complete reductions. A reverse pass written
against the original interpreter fills pending uses. Compare both exact
values, and also the earlier interval bound where available.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core
from . import archive as A
from .timing import match,labels
from .verify import certificate

FOLDER = A.HERE/"packing"/"clock"
BIN=A.HERE/"packing"/"target"/"release"
CASES=(
    ("focus-sum-61601","Ranked additions","sum"),
    ("focus-mul-61601","Ranked products","mul"),
    ("focus-carry-61601","Ranked pairs","carry"),
    ("one-61601dp","One addition crossing one copy",None),
    ("61604local","Local addition times",None),
    ("61604localdp","Full reductions on the same slots",None),
    ("61613aC","Adjacent addition times",None),
    ("61613bC","Wider addition times",None),
    ("prod12D","Earlier multiplications",None),
    ("prodSeedA","Recovered server program",None),
)


def encoded(value):
    return (json.dumps(value,separators=(",",":"),sort_keys=True)+"\n").encode()


def store(data):
    raw=encoded(data)
    key=sha256(raw).hexdigest()
    (FOLDER/(key+".json.gz")).write_bytes(gzip.compress(raw,mtime=0))
    return key


def read(key):
    raw=gzip.decompress((FOLDER/(key+".json.gz")).read_bytes())
    if sha256(raw).hexdigest()!=key:
        raise ValueError("Execution time proof checksum mismatch")
    return raw


def capture():
    FOLDER.mkdir(parents=True,exist_ok=True)
    records=[]
    for tag,title,kind in CASES:
        case=json.loads((A.WORK/f"rent-sum-{tag}.log").read_bytes())
        key=case["sha"]
        if not case["all"] or not case["reduction_edges"] or case["sites"]:
            raise ValueError("Expected a complete pricing run without extra copy sites")
        proof=json.loads((A.WORK/f"carriers/sum-{tag}"/(key[:16]+".timed.json")).read_bytes())
        child=(case["assignment"] or {}).get("sha",key)
        if child!=key and case["assignment"].get("timing"):
            raise ValueError("This audit uses only endpoints without shifted operations")
        row=dict(parent=key,child=child,proof=store(proof),title=title,name=tag)
        if kind:
            center=json.loads((A.WORK/"certs"/(key[:16]+".trees.json")).read_bytes())
            scan=json.loads((A.WORK/f"scan-{kind}-61601.json").read_bytes())
            row.update(kind=kind,center=store(center),digest=sha256(encoded(scan["detail"])).hexdigest())
        records.append(row)
    return records


def reverse_domain(key,body,slots):
    """One moved sum at operation t, now after copy t+1, can be
    implemented by adding an earlier copy and removing the original.
    The slot may instead go unused. The larger domain allows both copies.
    """
    from .tight_study import FOLDER as exact
    if len(slots)!=1:
        raise ValueError("Expected a single private time")
    after,t=slots[0]
    ops=labels(core.parse_ir(body.decode()))
    if after!=t+1 or ops[t-1][0]!="add" or ops[t][0]!="copy":
        raise ValueError("Unexpected crossing")
    addition=ops[t-1][1]
    raw=ops[t][1]
    cases=json.loads((exact/"cases.json").read_bytes())
    for item in cases:
        if item["parent"]!=key or "lrat" not in item or "pruned" not in item:
            continue
        p=item["proof"]
        blob=gzip.decompress((exact/(p+".json.gz")).read_bytes())
        if sha256(blob).hexdigest()!=p:
            raise ValueError("Bad price proof reference")
        cert=json.loads(blob)
        tree=cert["input_trees"]
        if (cert["ir_sha256"]==key and cert.get("regrouping")
            and tree["count"]==512 and tree["sites"]==[[t-1,raw]]
            and item["minimum"]==item["score"]==item["best"]):
            return dict(sum=t,output=addition,raw=raw,proof=p,minimum=item["minimum"])
    raise ValueError("Rerun the exact slot audit before checking this arithmetic crossing")


def audit(item):
    key=item["parent"]
    body=A.fetch(key)
    child=A.fetch(item["child"])
    score=core.verify_ir(body.decode())["score"]
    best=core.verify_ir(child.decode())["score"]
    original=read(item["proof"])
    proof=json.loads(original)
    spec=proof["addition_timing"]
    slots=spec["slots"]
    result={**item,"score":score,"best":best,"sites":len(slots),
        "products":spec.get("products",False),"carry":spec.get("carry",False),
        "trees":"input_trees" in proof,"whole":spec.get("whole_dots",False)}
    if item["child"]!=key:
        if not result["trees"]:
            raise ValueError("This endpoint needs alternate input trees")
        match(body,child,[])
    with TemporaryDirectory() as temp:
        path=Path(temp)/"prices.timed.json"
        path.write_bytes(original)
        checked=certificate(body,path)
        native=json.loads(subprocess.check_output([BIN/"clock-bound",path]))
        if native["sha"]!=key or native["score"]!=score or native["slots"]!=len(slots):
            raise ValueError("Rust used different pricing inputs")
        whole=Fraction(native["bound"],native["unit"])
        reverse=checked
        if not result["whole"]:
            copy=json.loads(original)
            copy["addition_timing"].update(whole_dots=True,balance=[],incidence=[],pairs=[])
            path.write_bytes(encoded(copy))
            reverse=certificate(body,path)
        if not (checked<=whole==reverse<=best<=score):
            raise ValueError(f"{item['name']} has inconsistent bounds {checked} {whole} {reverse} {best}")
        result.update(interval=str(checked),lower=str(whole),ceiling=math.ceil(whole),
            states=native["states"],transitions=native["transitions"],depth=native["depth"])
        if "kind" in item:
            center=Path(temp)/"center.json"
            center.write_bytes(read(item["center"]))
            dest=Path(temp)/"scan.json"
            subprocess.run([BIN/"timing-scan",key,"--kind",item["kind"],"--out",dest,
                "--limit","52","--per-output","2","--prices",center],check=True,capture_output=True)
            data=json.loads(dest.read_bytes())
            if (data["slots"]!=slots or data["sha"]!=key or sha256(encoded(data["detail"])).hexdigest()!=item["digest"]):
                raise ValueError("The timing probe changed")
            positive=sum(r[4]>0 for r in data["detail"])
            if positive!=data["positive"] or len(data["detail"])!=data["trials"]:
                raise ValueError("Timing proposal counts do not match")
            # Product ranks are cumulative and 1-based on multiplications.
            counts=Counter(r[3] for r in data["selected"])
            result.update(tested=data["trials"],positive=positive,selected=len(data["selected"]),
                top=data["selected"][0][3],ranks=sorted(counts.elements()))
    print(item["name"],score,checked,whole,best,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    A.check_scorer()
    summary=FOLDER/"cases.json"
    cases=capture() if args.capture else json.loads(summary.read_bytes())
    if [(r["name"],r["title"],r.get("kind")) for r in cases]!=list(CASES):
        raise ValueError("Unexpected study cases")
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=list(pool.map(audit,cases))
    for item in rows:
        if item["name"]=="one-61601dp":
            slots=json.loads(read(item["proof"]))["addition_timing"]["slots"]
            key=item["parent"]
            item["crossing"]=reverse_domain(key,A.fetch(key),slots)
            if item["crossing"]["minimum"]!=item["best"]:
                raise ValueError("Mismatch between equivalent timing and copy choices")
    left,right=[next(r for r in rows if r["name"]==name) for name in ("61604local","61604localdp")]
    if (left["parent"]!=right["parent"] or
        json.loads(read(left["proof"]))["addition_timing"]["slots"]!=json.loads(read(right["proof"]))["addition_timing"]["slots"]):
        raise ValueError("Different execution-time domains in matched reprice")
    if args.capture:
        summary.write_text(json.dumps(rows,indent=2)+"\n")
    elif rows!=cases:
        raise ValueError("Execution time receipts changed")

if __name__=="__main__":
    main()
