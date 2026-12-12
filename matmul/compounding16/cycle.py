"""Interleave free-slot routing, global assignment and arithmetic edits."""
from __future__ import annotations

import argparse
from pathlib import Path
import random

from . import archive as A
from .pricefit import fit
from .expand import expand
from .relay import sweep


def run(key,tag,rounds,seed,jobs,follow,source):
    lane='fresh' if not follow else 'cycle'
    rng=random.Random(seed)
    for it in range(rounds):
        if it and follow:
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief(lane,"active",f"Alternate input routing, global placement and arithmetic edits. Round {it+1} of {rounds}.",key)
        for k in range(2):
            key=sweep(key,rng.randrange(1<<28),4,4,1 if k==0 else -1,1.0)['sha']
        receipt=fit(key,source,tag+'-'+str(it),.45,.00005,35.,False,True,False)
        if receipt and receipt['sha']:key=receipt['sha']
        for width,stride,budget in [(18,1,7000),(27,3,30000),(32+it%7,6,85000)]:
            key=expand(key,lane,'Resynthesize after routing and global assignment.',width,budget,rng.randrange(1<<24),
                  extra=-1,stride=stride,offset=rng.randrange(stride),jobs=jobs,exe=A.WORK/'perturb',
                  policy='0,1,40,1,15,0,500')
        print('cycle',it+1,key,flush=True)
    with A.connect(True) as db:score=db.execute('SELECT score FROM programs WHERE sha=?',(key,)).fetchone()[0]
    A.brief(lane,'complete',f"Completed {rounds} rounds of routing, placement and arithmetic. Final cost {score:,}.",key)
    return key

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('tag')
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--seed',type=int,default=31679)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--follow',action='store_true')
    p.add_argument('--source')
    run(**vars(p.parse_args()))
