"""Paired timing ablation. The five parents are related archived records.

For each input separately, the control chooses the same number of slots
as the price heuristic. The control is uniform over the distinct candidate
positions surviving the common price-vector deduplication and spacing rule.
Replay slot choice with the native Rust probe. The untrusted solver estimates
are omitted. Exact price bounds and achieved scores are checked separately.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core
from . import archive as A
from .timing import match
from .verify import certificate

FOLDER = A.HERE/"packing"/"pairs"
ROOTS = [61638,61637,61632,61629,61628]
PROBE = A.HERE/"packing/target/release/probe"
ARGS = ["--mode","copies","--span","72","--budget","4","--policy","balanced","--jobs","1"]


def pack(data):
    payload=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    digest=sha256(payload).hexdigest()
    (FOLDER/(digest+".json.gz")).write_bytes(gzip.compress(payload,mtime=0))
    return digest


def read(digest):
    payload=gzip.decompress((FOLDER/(digest+".json.gz")).read_bytes())
    if sha256(payload).hexdigest()!=digest:
        raise ValueError("Bad price table hash")
    return payload


def capture():
    FOLDER.mkdir(exist_ok=True,parents=True)
    records=[]
    for i,score in enumerate(ROOTS):
        for arm in ("copies","unif"):
            tag=f"{arm}-{score}"
            log=json.loads((A.WORK/f"rent-guided-{tag}.log").read_bytes())
            key=log["sha"]
            probe=json.loads((A.WORK/f"probe-{tag}.json").read_bytes())
            center=json.loads((A.WORK/"certs"/(key[:16]+".trees.json")).read_bytes())
            proof=json.loads((A.WORK/"carriers"/("guided-"+tag)/(key[:16]+".certificate.json")).read_bytes())
            if (not log["all"] or not proof["allows_sums"] or log["score"]!=score or
                probe["sites"]!=proof["input_trees"]["sites"] or probe["sha"]!=key):
                raise ValueError("Inconsistent timing assignment")
            proof["regrouping"]=True
            seed=69211+i if arm=="unif" else None
            if probe.get("control")!=seed:
                raise ValueError("Incorrect random control")
            records.append(dict(parent=key,child=(log["assignment"] or {}).get("sha",key),
              center=pack(center),proof=pack(proof),seed=seed,
              elapsed=log["seconds"],capped=any(t.get("status")=="ReachedTimeLimit" for t in log.get("repair",[]))))
    return records


def verify_case(item):
    key=item["parent"]
    before=A.fetch(key)
    after=A.fetch(item["child"])
    old,new=(core.verify_ir(b.decode())["score"] for b in (before,after))
    payload=read(item["proof"])
    proof=json.loads(payload)
    tree=proof["input_trees"]
    sites=tree["sites"]
    if tree["count"]!=512 or proof["regrouping"] is not True:
        raise ValueError("Incorrect timing scope")
    _,used,deleted=match(before,after,sites)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"certificate.json"
        path.write_bytes(payload)
        bound=certificate(before,path)
        if not math.ceil(bound)<=new<=old:
            raise ValueError("Invalid tree bound")
        ref=Path(tmp)/"reference.json"
        ref.write_bytes(read(item["center"]))
        out=Path(tmp)/"choice.json"
        cmd=[str(PROBE),key,"--center",str(ref),"--out",str(out),*ARGS]
        if item["seed"] is not None:
            cmd+=["--control",str(item["seed"])]
        subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
        probe=json.loads(out.read_bytes())
        if probe["sites"]!=sites or probe["sha"]!=key:
            raise ValueError("Rust site selection changed")
    result={k:item[k] for k in ("parent","child","center","proof","seed","elapsed","capped")}
    result.update(score=old,best=new,lower=str(bound),ceiling=math.ceil(bound),
                  tested=probe["trials"],sites=len(sites),used=used,removed=deleted)
    return result


def compare(rows):
    if len(rows)!=2*len(ROOTS):
        raise ValueError("Incomplete paired study")
    for score,a,b in zip(ROOTS,rows[::2],rows[1::2]):
        if not (a["score"]==b["score"]==score and a["parent"]==b["parent"]
            and a["center"]==b["center"] and a["seed"] is None and b["seed"] is not None):
            raise ValueError("Unmatched timing runs")
        left,right=[json.loads(read(r["proof"]))["input_trees"]["sites"] for r in (a,b)]
        if Counter(k for _,k in left)!=Counter(k for _,k in right):
            raise ValueError("Slot counts differ between matched inputs")
        print(score,len(left),a["best"],b["best"],"integer bounds",a["ceiling"],b["ceiling"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    A.check_scorer()
    summary=FOLDER/"cases.json"
    cases=capture() if args.capture else json.loads(summary.read_bytes())
    with ProcessPoolExecutor(args.jobs) as pool:
        result=list(pool.map(verify_case,cases))
    compare(result)
    if args.capture:
        summary.write_text(json.dumps(result,indent=2)+"\n")
    elif result!=cases:
        raise ValueError("Paired study results changed")


if __name__=="__main__":
    main()
