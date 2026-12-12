"""Generate alternative parents with cheap local changes, then join compatible descendants."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import time_ns
from . import archive as A
from .expand import expand
from .stitch import run


def batch(key,seed,jobs,iterations,spec):
    with A.connect(True) as db:
        parent=A.identify(db,key)
    w=A.WORK/'stitch'/spec
    w.mkdir(exist_ok=True,parents=True)
    for it in range(iterations):
        round_seed=seed+1000*it
        A.brief("stitch","active",f"Create {jobs} variants with equal-cost rewrites. Search each separately and join their compatible sections. Round {it+1} of {iterations}.",parent)
        def one(j):
            v=round_seed+j*47
            lo=[10,13,16,19,12,17][j%6]
            a=expand(parent,"stitch","Rearrange non-overlapping sections at equal or lower cost.",lo,4500,v,800,jitter=j%2)
            b=expand(a,"stitch","Resynthesize the new order to find cheaper input reuse.",17+(j%3),9000,v+1,60,scratch=4)
            c=expand(b,"stitch","Revisit larger regions of the new schedule.",22+(j%4),16500,v+2,0,scratch=3)
            return [a,b,c]
        with ThreadPoolExecutor(jobs) as ex:
            arms=list(ex.map(one,range(jobs)))
        keys=list(dict.fromkeys([parent]+[x for arm in arms for x in arm]))
        rec=run(keys,round_seed)
        (w/f"{time_ns()}.json").write_text(json.dumps(rec,indent=2)+"\n")
        if rec.get('receipt'):
            parent=rec['receipt']['sha']
        else:
            parent=keys[rec['parts'][0][0]]
    A.brief("stitch","complete",f"Completed {iterations} rounds of parallel variants. Best recombination cost in the final round was {rec['after']:,}.",parent)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("spec")
    p.add_argument("--seed",type=int,default=919)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--iterations",type=int,default=3)
    batch(**vars(p.parse_args()))
