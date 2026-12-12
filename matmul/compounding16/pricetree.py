"""Generate time-flexible input trees at storage prices and pack jointly."""
from __future__ import annotations

import argparse
import ctypes
from ctypes import c_int,c_void_p
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
from matmul.constructive16.panel_search.donors import Library, Plan, UNIT
from . import archive as A
from .copies.menus import load_rent,menu
from .copies.project import project
from .copies.pack import Pack

SCALE=240


@lru_cache(maxsize=1)
def native():
    fn=ctypes.CDLL(str(A.WORK/'pricetree.so')).price_tree
    fn.restype=c_int
    fn.argtypes=[c_int]*4+[c_void_p]*6
    return fn


def price(c,raw,rent,events,look=1):
    need=np.array(c.requests[raw],np.int32)//UNIT
    assert len(need)==16 and (np.diff(need)>0).all()
    ticks=np.union1d(events[(events>=1)&(events<=need[-1])],need).astype(np.int32)
    pay=np.zeros((len(ticks),32),np.int32)
    pay[:,:c.K+1]=rent[ticks]
    transfers=np.empty((96,3),np.int32)
    edges=np.empty(16,np.int32)
    stats=np.empty(2,np.int64)
    n=native()(c.K,len(ticks),SCALE,look,need.ctypes.data,ticks.ctypes.data,pay.ctypes.data,transfers.ctypes.data,edges.ctypes.data,stats.ctypes.data)
    if n<1:raise RuntimeError('No plan for input '+str(raw))
    order=sorted(range(n),key=lambda j:transfers[j,0])
    inverse={j:i for i,j in enumerate(order)}
    births=(0,)+tuple((int(transfers[j,0])-1)*UNIT+1+96*raw+i for i,j in enumerate(order[1:]))
    parent=tuple(inverse[int(transfers[j,1])] for j in order[1:])
    tiers=tuple(int(transfers[j,2]) for j in order)
    x=Plan(births,parent,tuple(inverse[int(j)] for j in edges),tiers)
    cells=x.intervals(c.requests[raw])
    assert len(cells)==n
    total=cost(cells,rent)
    if total>stats[0]:raise ValueError((total,stats.tolist(),cells))
    return x, int(stats[0]),int(stats[1])


def cost(cells,rent):
    return sum(int(z*w*SCALE+rent[(b+UNIT-1)//UNIT,z]-rent[(a+UNIT-1)//UNIT,z]) for a,b,z,w in cells)


def integer_rents(prefix):
    table=np.rint(prefix*SCALE)
    if table.max()>30000000 or table.min()<0 or np.any(np.diff(table,axis=0)<0):
        raise ValueError('Malformed or excessive rents')
    rent=table.astype(np.int32)
    events=np.flatnonzero(np.any(np.diff(rent,axis=0)>0,axis=1))
    return rent,events


def offer(c,choices,prices,look,count=512):
    start=perf_counter()
    rent,events=integer_rents(prices)
    delta=0
    visited=0
    distinct=0
    better=0
    for raw in range(count):
        q,fee,size=price(c,raw,rent,events,look)
        actual=cost(c.cells[raw],rent)
        diff=(fee-actual)/SCALE
        delta+=min(0,diff)
        better+=int(diff<0)
        visited+=size
        if not any((o[2].births,o[2].parent,o[2].edges)==(q.births,q.parent,q.edges) for o in choices[raw]):
            choices[raw].append((diff,'priced',q))
            distinct+=1
    stats=dict(look=look,events=len(events),states=visited,distinct=distinct,negative=better,delta=round(delta,4),seconds=round(perf_counter()-start,3))
    print('generated',stats,flush=True)
    return stats


def initial(key,folder,source=None):
    c=Library(A.fetch(key).decode())
    with A.connect(True) as db:
        source=A.identify(db,source or key)
    path=A.WORK/'certs'/(source[:16]+'.rents')
    if source==A.SEED_ID:path=A.SEED.with_suffix('.rents')
    if not path.exists():raise ValueError(f'No storage prices for {source}')
    if source!=key:
        a,b=folder/'origin.ir',folder/'target.ir'
        a.write_bytes(A.fetch(source))
        b.write_bytes(A.fetch(key))
        project(a,b,path,folder/'transferred.rents')
        path=folder/'transferred.rents'
    return c,load_rent(c,path)


def run(key,tag,source=None,look=1,rounds=1,width=4,tol=.15,limit=60.,noise=.04,seed=22099,additions=False,modes='z',count=512,dry=False):
    start=perf_counter()
    with A.connect(True) as db:key=A.identify(db,key)
    folder=A.WORK/'pricetree'/tag
    folder.mkdir(exist_ok=True,parents=True)
    c,prices=initial(key,folder,source)
    options=list(menu(c,prices,seed,4,modes,1))
    rng=np.random.default_rng(seed)
    report=dict(parent=key,source=source,rounds=rounds,look=look,width=width,tol=tol,seed=seed,noise=noise,limit=limit,count=count,modes=modes,additions=additions,generation=[])
    if not dry:A.brief('pricetree','active','Price input trees at every storage price change, then solve for compatible lifetimes across all 512 inputs.',key)
    for it in range(rounds):
        if it:
            delta=np.diff(prices,axis=0,prepend=0)
            rent=np.cumsum(delta*np.maximum(0,1+noise*rng.normal(size=delta.shape)),axis=0)
        else:rent=prices
        report['generation'].append(offer(c,options,rent,look,count))
    if dry:return report
    deadline=perf_counter()+limit
    m=Pack(c,options,prices,tol,width,seed,reroute=additions)
    m.cut(m.seed_points)
    m.initialize(.00005,'cold')
    x=m.optimize(deadline)
    receipt=None
    msg='The placement time limit expired before a complete assignment.'
    if x is not None:
        report['lp']=float(m.cost@x)
        y=m.rounded(x,deadline)
        if y is not None:
            body,score,tags=m.realize(y)
            report['tags']=tags
            msg=f'Price copies at storage changes. Search {rounds} price tables, keep {tags.get("priced",0)} new input trees and {tags.get("sum",0)} new reductions. Seed {seed}.'
            receipt=A.submit(body,key,'pricetree',msg,perf_counter()-start)
            print(receipt,flush=True)
            assert receipt['score']==score
            msg+=f' Verified cost {score:,}.'
            m.emit_prices(y,folder/'final.rents')
    report.update(receipt=receipt,elapsed=perf_counter()-start,history=m.hist)
    (folder/'trial.json').write_text(json.dumps(report,indent=2)+'\n')
    A.brief("pricetree","complete",msg,receipt['sha'] if receipt else key)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key')
    p.add_argument('tag')
    p.add_argument('--source')
    p.add_argument('--look',type=int,default=1)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--width',type=int,default=4)
    p.add_argument('--tol',type=float,default=.15)
    p.add_argument('--limit',type=float,default=60.)
    p.add_argument('--noise',type=float,default=.04)
    p.add_argument('--seed',type=int,default=22099)
    p.add_argument('--additions',action='store_true')
    p.add_argument('--modes',default='z')
    p.add_argument('--count',type=int,default=512)
    p.add_argument('--dry',action='store_true')
    run(**vars(p.parse_args()))
