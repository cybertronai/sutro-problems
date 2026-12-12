"""Audit moving a partial sum between storage tiers in a fixed schedule."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from matmul.submissions.search_64431 import core
from . import archive as A,relayproof
from .timing import labels, match_events
from .verify import certificate

FOLDER=A.HERE/"packing"/"transfers"
CASES=(
    ("partial-61601","Four selected outputs"),
    ("sums-61601","Every output"),
    ("raw-61601","Inputs only"),
    ("all-61601","Inputs and outputs"),
    ("template-61597","Two transferred sums"),
    ("self-61596","Later schedule at 61,596"),
    ("old-61602","Prior record at 61,602"),
    ("old-61603","Prior record at 61,603"),
    ("old-61604","Prior record at 61,604"),
    ("fresh-61688","Independent design"),
    ("seed-sums","Server program · sums"),
    ("fork-hot16-62036","Server program · two copies"),
    ("fork-hot16-61596","Two copies at 61,596"),
    ("paths-61597","Single input paths at 61,597"),
    ("paths-62036","Server program · moving inputs"),
    ("paths-61596","Moving inputs at 61,596"),
    ("shorter-61596","2,489 copies at 61,596"),
    ("fork-hot64-61596","Two copies on 64 inputs"),
    ("fork-hot128-61596","Two copies on 128 inputs"),
    ("fork-wide-61597","Two copies on all 512 inputs"),
    ("self-61594","Sum transfers at 61,594"),
    ("self-61593","Sum transfers at 61,593"),
    ("self-61589","Sum transfers at 61,589"),
    ("self-61587","Sum transfers at 61,587"),
    ("self-61581","Sum transfers at 61,581"),
    ("self-61580","Sum transfers at 61,580"),
    ("self-61578","Sum transfers at 61,578"),
    ("self-61577","Sum transfers at 61,577"),
    ("self-61576","Sum transfers at 61,576"),
    ("fork-hot16-61576","Two copies on 16 inputs at 61,576"),
    ("sites-62036","Server program · 1,255 new sites"),
    ("sites-61576","2,058 new sites at 61,576"),
    ("sites-fork-61576","New sites and two copies at 61,576"),
    ("sites-broad-62036","Server program · 2,063 new sites"),
    ("sites-union-62036","Server program · 2,421 combined sites"),
    ("sites-union-61576","61,576 · 2,640 combined sites"),
    ("self-61575","Sum transfers at 61,575"),
    ("fork-hot16-61575","Two copies on 16 inputs at 61,575"),
    ("self-61574","Sum transfers at 61,574"),
    ("fork-hot16-61574","Two copies on 16 inputs at 61,574"),
    ("sites-fork-61574","Copy slots and two copies at 61,574"),
    ("self-61573","Sum transfers at 61,573"),
    ("fork-hot16-61573","Two copies on 16 inputs at 61,573"),
    ("sites-fork-61573","Copy slots and two copies at 61,573"),
    ("self-61572","Sum transfers at 61,572"),
    ("fork-hot16-61572","Two copies on 16 inputs at 61,572"),
    ("sites-fork-61572","Copy slots and two copies at 61,572"),
    ("any-fanout","Arbitrary input copies at 61,572"),
    ("self-61568","Sum transfers at 61,568"),
    ("self-61567","Sum transfers at 61,567"),
    ("self-61566","Sum transfers at 61,566"),
    ("self-61565","Sum transfers at 61,565"),
    ("fast-61565","Arbitrary input copies at 61,565"),
    ("hot-61660","All input copies on independent 61,660"),
    ("hot-61642","Independent schedule after the 61,642 repair"),
    ("hot-61641","Reprice the independent 61,641 order"),
    ("hot-61637","Reprice the independent 61,637 order"),
    ("tietree-order","Second 61,565 arithmetic order"),
)

# Independent of the solve, reproduce candidate selection with the exact
# initial price vector and compare all operations in the contracted trace.
SITE_RUNS={
    "sites-62036":("seed-sums","--mode copies --span 72 --budget 4 --spacing 3 --policy balanced"),
    "sites-union-62036":("seed-sums","--mode copies --span 72 --budget 4 --spacing 3 --policy balanced | --mode both --span 320 --budget 8 --spacing 4 --policy balanced"),
    "sites-union-61576":("fork-hot16-61576","--mode both --span 120 --budget 6 --spacing 3 --policy balanced | --mode full --budget 16 --spacing 3 --policy balanced"),
    "sites-broad-62036":("seed-sums","--mode both --span 320 --budget 8 --spacing 4 --policy balanced"),
    "sites-61576":("fork-hot16-61576","--mode both --span 120 --budget 6 --spacing 3 --policy balanced"),
    "sites-fork-61574":("fork-hot16-61574","--mode both --span 120 --budget 6 --spacing 3 --policy balanced"),
    "sites-fork-61572":("fork-hot16-61572","--mode both --span 120 --budget 6 --spacing 3 --policy balanced"),
    "sites-fork-61573":("fork-hot16-61573","--mode both --span 120 --budget 6 --spacing 3 --policy balanced"),
    "sites-fork-61576":("fork-hot16-61576","--mode both --span 120 --budget 6 --spacing 3 --policy balanced"),
}


def capture(cases=CASES):
    FOLDER.mkdir(parents=True,exist_ok=True)
    records=[]
    for tag,title in cases:
        case=json.loads((A.WORK/f"relay-{tag}.log").read_bytes())
        key=case["sha"]
        if not case["all"] or not case["trees"] or not case["reduction_edges"] or case["blocks"]:
            raise ValueError("Incomplete transfer experiment")
        file=A.WORK/f"carriers/relay-{tag}"/(key[:16]+".relay.json")
        # The first full-width solve used a floating price vector. Retain
        # its checked integer rescaling for exact reproduction.
        raw=(A.WORK/"many/final-fanout.json" if tag=="any-fanout" else file).read_bytes()
        digest=sha256(raw).hexdigest()
        (FOLDER/(digest+".json.gz")).write_bytes(gzip.compress(raw,mtime=0))
        child=(case["assignment"] or {}).get("sha",key)
        if child!=key:
            checked=(file.parent/(key[:16]+".winner.ir")).read_bytes()
            if sha256(checked).hexdigest()!=child:
                raise ValueError("Transfer output digest disagrees")
        extras={}
        if tag in SITE_RUNS:
            origin,args=SITE_RUNS[tag]
            center=(A.WORK/f"carriers/relay-{origin}"/file.name).read_bytes()
            ref=sha256(center).hexdigest()
            (FOLDER/(ref+".json.gz")).write_bytes(gzip.compress(center,mtime=0))
            extras=dict(center=ref,args=args.split())
        records.append(dict(**extras,name=tag,title=title,proof=digest,parent=key,child=child,
            columns=case["relay_columns"],seconds=round(case["seconds"],4),rounds=len(case["rounds"])))
    return records


def moves(p):
    """Report one-based instruction and product counts, zero-based indices."""
    tags=[(v,0) for v in p.inputs]
    transfers=[]
    rank=0
    for t,op in enumerate(p.ops,1):
        a,b=tags[op.src[0]]
        if op.code=="mul":
            x,y=sorted(tags[v][0] for v in op.src)
            a,b=16*(x//16)+y%16,1<<(x%16)
            rank+=1
        elif op.code=="add":
            c,d=tags[op.src[1]]
            if a!=c or b&d or not b or not d:
                raise ValueError("Invalid sum")
            b|=d
        elif b:
            transfers.append(dict(output=a,terms=b.bit_count(),rank=rank,step=t,
                source=core.cost(p.assignment[op.src[0]]),dest=core.cost(p.assignment[op.dest])))
        tags.append((a,b))
    return transfers


def free_inputs(program,spec):
    """Recognize mobile trees in the actual witness.

    For a selected label check peak simultaneous copies after each
    instruction. Any input exceeding its cap must instead be covered by
    the fixed-slot tree test. This suffices even if an optimal witness
    can be interpreted in more than one way.
    """
    live=core.lifetimes(program)
    origin=list(program.inputs)
    count=[1]*512
    peak=count.copy()
    for t,op in enumerate(program.ops,1):
        for v in op.src:
            r=origin[v]
            if r is not None and live[v][1]==t:
                count[r]-=1
        if op.code=="copy":
            r=origin[op.src[0]]
            origin.append(r)
            count[r]+=1
            peak[r]=max(peak[r],count[r])
        else:
            origin.append(None)
    if any(count):
        raise ValueError("An input was never consumed")
    return {r for r in range(512) if (spec.get("input_paths") and peak[r]<=1)
            or (r in spec.get("fork_inputs",[]) and (spec.get("unlimited") or peak[r]<=2))}


def audit(row):
    body=A.fetch(row["parent"])
    candidate=A.fetch(row["child"])
    before,after=(core.verify_ir(b.decode()) for b in (body,candidate))
    proof=gzip.decompress((FOLDER/(row["proof"]+".json.gz")).read_bytes())
    if sha256(proof).hexdigest()!=row["proof"]:
        raise ValueError("Transfer certificate digest mismatch")
    data=json.loads(proof)
    spec=data["relay_paths"]
    if data["input_trees"]!={"first":0,"count":512}:
        raise ValueError("Unexpected input tree scope")
    p,q=(core.parse_ir(b.decode()) for b in (body,candidate))
    old,moved=moves(p),moves(q)
    if any((spec["owners"] and m["output"]+512 not in spec["owners"]) or
           spec["scope"]=="raw" for m in moved):
        raise ValueError("Winner moved an ineligible sum")
    # Inspect the actual maximum simultaneous carrier count first.
    # All other inputs must admit a fixed-site interpretation.
    source,child=(relayproof.flatten(ir)[0] for ir in (p,q))
    flexible=free_inputs(child,spec)
    base=labels(source)
    trial=[event for event in labels(child) if not (event[0]=="copy" and event[1] in flexible)]
    sites=spec.get("sites",[])
    # The earliest compatible match suffices because every intervening
    # input copy is optional. Only multiplication and addition are mandatory.
    _,used,removed=match_events(base,trial,sites)
    extras={}
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"certificate.json"
        path.write_bytes(proof)
        native=json.loads(subprocess.check_output([A.HERE/"packing/target/release/relay-bound","--jobs","1",path]))
        if bool(native.get("unlimited"))!=bool(spec.get("unlimited")):
            raise ValueError("Mismatch in allowed input copies")
        if spec.get("unlimited"):
            from .input_effects import compare
            effects=compare(p,q)
            if effects["beyond_two"] and not sites:
                # The two-carrier model may also keep any original slots.
                # Test that disjunction against the child as a whole.
                narrow=free_inputs(child,dict(spec,unlimited=False))
                trial=[e for e in labels(child) if not (e[0]=="copy" and e[1] in narrow)]
                try:
                    match_events(base,trial,[])
                except ValueError:
                    pass
                else:
                    raise ValueError("Inconsistent two-carrier classification")
            extras.update(unlimited=True,inputs=effects,old_moves=old)
        if bool(sites)!=("center" in row) or native.get("sites",0)!=len(sites):
            raise ValueError("Missing or unexpected optional input sites")
        if sites:
            center=gzip.decompress((FOLDER/(row["center"]+".json.gz")).read_bytes())
            if sha256(center).hexdigest()!=row["center"]:
                raise ValueError("Bad placement center")
            original=Path(tmp)/"center.json"
            original.write_bytes(center)
            out=Path(tmp)/"screen.json"
            selected=[]
            sizes=[]
            tested=0
            for batch in " ".join(row["args"]).split(" | "):
                subprocess.run([A.HERE/"packing/target/release/probe",row["parent"],"--jobs","1","--center",original,
                     "--out",out,*batch.split()],check=True,stdout=subprocess.DEVNULL)
                scan=json.loads(out.read_bytes())
                if (scan["sha"]!=row["parent"] or scan["selected"]!=len(scan["sites"])
                    or scan["inputs"]!=len({x[1] for x in scan["sites"]})):
                    raise ValueError("Inconsistent Rust screening output")
                selected.extend(scan["sites"])
                sizes.append(len(scan["sites"]))
                tested+=scan["trials"]
            if len(sizes)>1:
                selected=[list(x) for x in sorted(set(map(tuple,selected)))]
                extras["batches"]=sizes
            if selected!=sites:
                raise ValueError("Rust screening results changed")
            extras.update(sites=len(sites),tested=tested,selected_inputs=len({x[1] for x in sites}))
            if not flexible:
                extras.update(used=used,removed=removed)
        lower=certificate(body,path)
        if native["sha"]!=row["parent"] or native["score"]!=before["score"] or Fraction(native["bound"],native["unit"])!=lower:
            raise ValueError(f'Native and independent prices disagree in {row["name"]}')
    if not lower<=after["score"]<=before["score"]:
        raise ValueError("Invalid transfer lower bound")
    charges={k:after["read_costs"][k]-v for k,v in before["read_costs"].items()}
    if sum(charges.values())!=after["score"]-before["score"]:
        raise ValueError("Inconsistent cost changes")
    return row|extras|dict(score=before["score"],best=after["score"],lower=str(lower),
        ceiling=math.ceil(lower),scope=spec["scope"],owners=spec["owners"],
        counts=[len(old),len(moved)],moves=moved,delta=charges,
        copy_change=after["operations"]["copy"]-before["operations"]["copy"],
        forks=len(spec.get("fork_inputs",[])),input_paths=spec.get("input_paths",False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--jobs",type=int,default=1)
    args=parser.parse_args()
    file=FOLDER/"cases.json"
    records=capture() if args.capture else json.loads(file.read_bytes())
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results=[]
        for item in pool.map(audit,records):
            print(item["name"],item["score"],item["lower"],item["best"],item["counts"],flush=True)
            results.append(item)
    if args.capture:
        temp=file.with_suffix(".tmp")
        temp.write_text(json.dumps(results,sort_keys=True,indent=2)+"\n")
        temp.replace(file)
    elif results!=records:
        raise ValueError("Results diverged from frozen transfer study")

if __name__=="__main__":
    main()
