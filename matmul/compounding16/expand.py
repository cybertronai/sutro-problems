"""One complete trial per call to expand, with independent verification and a receipt."""
from argparse import ArgumentParser
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from . import archive as A
from .windows import search as W
from matmul.submissions.search_64431 import core


def expand(parent, lane, note, width, budget, seed, neutral=0, extra=0, scratch=3,
           jitter=0, stride=1, offset=0, jobs=1, intervals=None, exe=None, policy=None):
    start=time.monotonic()
    body=A.fetch(parent).decode()
    p=core.parse_ir(body)
    if intervals is None:
        intervals=[(i,i+width) for i in range(512+offset,len(p.assignment)-width+1,stride)]
    rng=random.Random(seed)
    rng.shuffle(intervals)
    cfg=dict(budget=budget,seed=seed,extra=extra,scratch=scratch,jitter=jitter,width=width,
             neutral=neutral,stride=stride,offset=offset)
    if policy is not None:
        cfg["policy"]=policy
    candidates,stats=W.search(body,intervals,cfg,jobs,exe or A.WORK/'synthesis')
    chosen=W.select(candidates,rng,neutral)
    emitted,accepted=W.assemble_compatible(p,chosen) if chosen else (body,[])
    used={id(x) for x in accepted}
    conflicts=[dict(lo=q.lo,hi=q.hi,saved=q.saved) for q in chosen if id(q) not in used]
    chosen=accepted
    desc=note+f' Use {width} instructions and {budget:,} states per window. Keep {len(chosen):,} changes.'
    if conflicts:
        desc+=f' Skipped {len(conflicts)} edits that conflicted over storage.'
    receipt=A.submit(emitted,parent,lane,desc,time.monotonic()-start)
    summary=dict(receipt=receipt,elapsed=time.monotonic()-start,settings=cfg,stats=stats,conflicts=conflicts,
                 pack=[[x.lo,x.hi,x.saved] for x in chosen])
    out=A.WORK/'expand'
    out.mkdir(exist_ok=True,parents=True)
    (out/(str(receipt["seq"])+".json")).write_text(json.dumps(summary,indent=2)+"\n")
    print(lane,receipt['seq'],parent[:12],width,receipt['score'],(receipt['sha'] or '-')[:14],round(summary['elapsed'],2),flush=True)
    if receipt['error']:
        raise RuntimeError(receipt['error'])
    return receipt['sha']


def compare():
    parents=[("7+9","6b7f846d4ad919ae"),("alternate 8+8","1308e0e4dd8b6fb7"),("original 8+8",A.SEED_ID)]
    A.brief("panels","active","Compare 7+9 and two 8+8 panel layouts under the same sequence of window searches.",A.SEED_ID)
    def one(spec):
        name,parent=spec
        for width,budget in [(13,6500),(19,12000),(23,22000),(26,34000),(29,48000)]:
            parent=expand(parent,"panels",f"Test the {name} panel layout.",width,budget,397+width)
        return parent
    with ThreadPoolExecutor(len(parents)) as pool:
        results=list(pool.map(one,parents))
    scores=[core.verify_ir(A.fetch(key).decode())["score"] for key in results]
    A.brief("panels","complete","Matched passes reached "+", ".join(f"{n:,} on {name}" for (name,_),n in zip(parents,scores))+".",results[scores.index(min(scores))])

if __name__=="__main__":
    compare()
