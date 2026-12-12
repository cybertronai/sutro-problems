"""Explore overlapping neighborhoods through temporarily costlier programs.

Small regions are first changed at equal or slightly higher cost. Each child
then searches shifted windows to repair the damage. At the end of one round,
compare ALL compatible sections to the unmodified parent with a shortest path.
"""
from argparse import ArgumentParser
import json
import random
from concurrent.futures import ThreadPoolExecutor
from time import time_ns
from . import archive as A
from .expand import expand
from .stitch import run


def round_trip(job):
    key,idx,seed,tag,fast=job
    exe=A.WORK/("adaptive" if fast else "perturb")
    rng=random.Random(seed)
    mode=idx%4
    first=[13,16,19,21][mode]
    extra=[1,0,1,2][mode]
    n=[220,525,110,60][mode]
    a=expand(key,"stitch","Explore changes that cost up to "+str(extra)+" more per section.",first,
             5500,seed,n,extra,jitter=2,stride=rng.randint(3,6),offset=idx,exe=exe,
             policy="0,1,150,1,8,12,1000"+(",0,0,0,0,0,0,0,6" if fast else ""))
    parents=[a]
    for j in range(3):
        length=([20,22,25,24],[28,32,31,34],[39,42,37,44])[j][seed%4]
        budget=[7500,24000,53000][j]
        stride=[8,13,16][j]
        policy=f"0,1,{[25,40,65][j]},1,{[11,14,17][j]},0,{rng.choice([0,200,600])}"
        if fast:policy+=f",0,0,0,0,0,0,{[4,6,8][j]},6"
        parents.append(expand(parents[-1],"stitch","Repair the altered sections with overlapping windows.",length,
                      budget,seed+7*j+5,extra=-1,stride=stride,offset=rng.randrange(stride),
                      exe=exe,policy=policy))
    return parents


def batch(key,seed,jobs,iterations,spec,follow,fast=False):
    with A.connect(True) as db:parent=A.identify(db,key)
    w=A.WORK/'stitch'/spec
    w.mkdir(exist_ok=True,parents=True)
    for it in range(iterations):
        recfile=w/f'round-{it:03}.json'
        if recfile.exists():
            parent=json.loads(recfile.read_text())['next']
            continue
        extra=[]
        if follow:
            with A.connect(True) as db:
                extra=[row[0] for row in db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 6')]
                parent=extra[0]
        s=seed+997*it
        A.brief("stitch","active",f"Allow temporary losses, repair overlapping regions and take compatible sections from {jobs} branches. Round {it+1} of {iterations}.",parent)
        with ThreadPoolExecutor(jobs) as ex:arms=list(ex.map(round_trip,[(parent,j,s+j*71,spec,fast) for j in range(jobs)]))
        keys=list(dict.fromkeys([parent]+extra+[x for arm in arms for x in arm]))
        rec=run(keys,s)
        if rec.get('receipt'):parent=rec['receipt']['sha']
        else:parent=keys[rec['parts'][0][0]]
        rec.update(next=parent,arms=arms)
        recfile.write_text(json.dumps(rec,indent=2)+"\n")
    A.brief("stitch","complete",f"Completed {iterations} rounds of uphill moves, shifted repairs and recombination.",parent)

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("key")
    p.add_argument("spec")
    p.add_argument("--seed",type=int,default=10397)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--iterations",type=int,default=5)
    p.add_argument("--follow",action="store_true")
    p.add_argument("--fast",action="store_true")
    batch(**vars(p.parse_args()))
