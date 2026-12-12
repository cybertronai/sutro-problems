"""Verify the frozen copy-slot bounds and SAT proofs.

The only solver used in this audit is the Rust executable for encoding,
LRAT checking and replaying known placements. The ordinary bound checker
also recomputes each rational value independently of the Rust encoder.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import math
from fractions import Fraction
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core
from . import archive as A
from .timing import match
from .verify import certificate

FOLDER = A.HERE/"orders"/"proofs"
TIGHT = A.HERE/"orders"/"target"/"release"/"tight"

# Each row fixes the target, prices, optional inference file stem,
# allowed excess in integer price ticks and a feasible endpoint.
# For the refutations a missing endpoint denotes the parent itself.
CASES = [
    (61609, "guided-both-61610", "61609", 0, None),
    (61612, "guided-far-61613", "61612", 0, None),
    (61623, "guided-copies-61624", "61623", 0, None),
    (61610, None, None, 0, "d301dc60"),
    (61616, "guided-left-61617", None, 0, "eb805feb"),
    (61603, "guided-both-61604", "61603", 0, None),
    (61605, "guided-both-61607", "61605", 30, "1b7f595a"),
    (61630, "guided-copies-61638", "61630-a", 210, "4c8d1424"),
    (61630, "guided-copies-61632", "61630-b", 12, "a7acf55a"),
    (61629, "guided-copies-61637", "61629", 30, "c7797a4a"),
    (61616, "guided-both-61617", None, 3, "f2771640"),
    (61601, "guided-both-61602", "61601", 168, None),
    (61600, "guided-reverse-61601", "61600", 0, None),
    (62000, "sites-only-62036", "62000", 0, "5a8504a1"),
]


def save(payload,suffix):
    digest=sha256(payload).hexdigest()
    data=gzip.compress(payload,mtime=0) if suffix==".json.gz" else payload
    (FOLDER/(digest+suffix)).write_bytes(data)
    return digest


def capture():
    FOLDER.mkdir(exist_ok=True,parents=True)
    records=[]
    for goal,tag,stem,slack,address in CASES:
        if tag:
            path,=(A.WORK/"carriers"/tag).glob("*.certificate.json")
        else:
            path,=(A.WORK/"certs").glob(address+"*.trees.json")
        cert=json.loads(path.read_bytes())
        cert["regrouping"]=True
        proof=save((json.dumps(cert,sort_keys=True,separators=(",",":"))+"\n").encode(),".json.gz")
        row=dict(parent=cert["ir_sha256"],goal=goal,proof=proof,slack=slack)
        with A.connect(True) as db:
            row["child"]=A.identify(db,address) if address else row["parent"]
        if stem is None:
            row["witness"]=row["child"]
        else:
            for folder,key in (("lrat0","lrat"),("lrat","pruned")):
                row[key]=save((A.WORK/folder/f"{stem}.lrat.gz").read_bytes(),".lrat.gz")
        records.append(row)
    return records


def path_for(digest,suffix):
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in "abcdef0123456789" for c in digest):
        raise ValueError("Invalid digest")
    path=FOLDER/(digest+suffix)
    raw=path.read_bytes()
    if suffix==".json.gz":
        raw=gzip.decompress(raw)
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path,raw


def audit(item):
    result={k:item[k] for k in ("parent","goal","proof","witness","lrat","pruned","child","slack") if k in item}
    key,goal=item["parent"],item["goal"]
    before=A.fetch(key)
    old=core.verify_ir(before.decode())["score"]
    _,raw=path_for(item["proof"],".json.gz")
    cert=json.loads(raw)
    tree=cert["input_trees"]
    sites=tree.get("sites",[])
    if tree["count"]!=512 or tree["first"]!=0 or cert["regrouping"] is not True:
        raise ValueError("Incorrect tree scope")
    after=A.fetch(item["child"])
    achieved=core.verify_ir(after.decode())["score"]
    _,used,deleted=match(before,after,sites)
    result.update(score=old,sites=len(sites),best=achieved,used=used,removed=deleted)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"certificate.json"
        path.write_bytes(raw)
        bound=certificate(before,path)
        result["bound"]=str(bound)
        def run(*extra):
            cmd=[str(TIGHT),key,str(path),"--slack",str(item["slack"]),*extra]
            out=subprocess.run(cmd,check=True,capture_output=True)
            data=json.loads(out.stdout)
            if (Fraction(data["cost"],data["unit"])!=bound or data["slack"]!=item["slack"]
                or data["cost"]+data["slack"]!=goal*data["unit"] or data["score"]!=old or data["sha"]!=key
                or data["sites"]!=len(sites) or data["propagation"]["failure"] is not None):
                raise ValueError("Rust and independent price check disagree")
            return data
        if w:=item.get("witness"):
            if w!=item["child"] or achieved!=goal or math.ceil(bound)!=goal:
                raise ValueError("Wrong witness cost")
            d=run("--witness",w,"--pin","100","--conflicts","12000")
            if d["feasible"] is not True or d["winner"]!={"sha":w,"score":goal}:
                raise ValueError("Witness not recovered")
            result["minimum"]=goal
        else:
            if not goal<achieved<=old:
                raise ValueError("Refutation incompatible with endpoint")
            for mode,limit in (("lrat",0),("pruned",80)):
                proof,_=path_for(item[mode],".lrat.gz")
                d=run("--rounds",str(limit),"--check",str(proof))
                if (d["feasible"] is not False or d["propagation"]["limit"]!=limit
                    or limit==0 and d["propagation"]["removed"]!=0):
                    raise ValueError("No direct refutation")
                checked=d["checked"]
                detail=checked.pop("core")
                gaps=Counter()
                terms=Counter()
                text=before.splitlines()
                for kind,owner,gap,n in detail:
                    gaps[gap]+=n
                    if kind=="read":
                        terms[(owner,gap)]+=n
                if sum(gaps.values())>checked["sources"]:
                    raise ValueError("Source clause mapping overcounts")
                checked["reads"]=[[k,g,sum(r.startswith(b"mul ") for r in text[1:g+1]),n] for (k,g),n in sorted(terms.items())]
                checked.update(variables=d["variables"],clauses=d["clauses"]+1,states=d["states"],penalties=d["penalties"],
                    transitions=d["transitions"],terms=d["terms"],removed=d["propagation"]["removed"])
                result[mode+"_check"]=checked
            result["minimum"]=goal+1
    print(key[:16],old,goal,"witness" if "witness" in item else "refuted",len(sites),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    A.check_scorer()
    summary=FOLDER/"cases.json"
    cases=capture() if args.capture else json.loads(summary.read_bytes())
    if [(r["goal"],r["slack"]) for r in cases]!=[(r[0],r[3]) for r in CASES]:
        raise ValueError("Incomplete bound audit")
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=list(pool.map(audit,cases))
    if args.capture:
        summary.write_text(json.dumps(rows,indent=2)+"\n")
    elif rows!=cases:
        raise ValueError("Saved checking statistics changed")

if __name__=="__main__":
    main()
