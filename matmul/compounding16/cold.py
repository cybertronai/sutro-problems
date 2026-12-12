"""Reinvest the search budget in an independently generated root."""
from argparse import ArgumentParser,Namespace
from pathlib import Path
from time import perf_counter
from . import archive as A
from .copies import pack
from .copies.project import project
from .expand import expand

def tree(key,prices,w,mode,seed,seconds):
    start=perf_counter()
    parent=w/(key[:16]+'.ir')
    parent.write_bytes(A.fetch(key))
    out=w/('s'+str(seed))
    projected=out.with_suffix('.init')
    project(prices.with_suffix('.ir'),parent,prices,projected)
    rep=pack.run(Namespace(parent=parent,rents=projected,output=out,
           modes=mode,width=7,tol=0.1,slack=2,limit=9,seed=seed,seconds=seconds,
           submit=False,warm='cold',penalty=.00005,steps=6))
    if "verified" not in rep:return key,prices
    body=out.with_suffix(".ir").read_bytes()
    receipt=A.submit(body,key,'fresh',f"Refit copies on a new design. Modes {mode} with seed {seed}.",perf_counter()-start)
    print(receipt,flush=True)
    if receipt['error']:raise ValueError(receipt)
    return receipt['sha'],out.with_suffix('.rents')

def run(key,prices,tag,jobs,seconds,seed,steps):
    w=A.WORK/'cold'/tag
    w.mkdir(exist_ok=True,parents=True)
    with A.connect(True) as db:key=A.identify(db,key)
    for i,stage in enumerate(steps.split(',')):
        if stage.isdigit():
            width=int(stage)
            stride=max(1,(width-17)//3)
            budget=max(11000,int(29000*(width/23)**3))
            A.brief("fresh","active",f"Reorder regions of {stage} operations on a separately generated program.",key)
            key=expand(key,'fresh','Resynthesize the independent design.',width,budget,seed+i,extra=-1,
               stride=stride,offset=(seed+i)%stride,jobs=jobs,exe=A.WORK/'wide_search',policy='0,1,55,1')
        else:
            A.brief("fresh","active","Rebuild input copies and storage on an independent design.",key)
            key,prices=tree(key,prices,w,stage,seed+i,seconds)
    with A.connect(True) as db:score=db.execute('SELECT score FROM programs WHERE sha=?',(key,)).fetchone()[0]
    A.brief("fresh","complete",f"Independent design now costs {score:,} after reassignment, changes to input storage and arithmetic reordering.",key)
    return key

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument('key')
    p.add_argument('prices',type=Path)
    p.add_argument('tag')
    p.add_argument('--steps',default="ma,16,19,23,dm,25,30,um,17,28,33,39,ma")
    p.add_argument('--seed',type=int,default=5629)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--seconds',type=int,default=85)
    run(**vars(p.parse_args()))
