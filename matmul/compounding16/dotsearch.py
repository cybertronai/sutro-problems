"""Reschedule a dot product's complete reduction against unoccupied slots."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import c_int,c_void_p,c_uint
from functools import lru_cache
import json
from random import Random
from time import perf_counter

import numpy as np
from matmul.constructive16.panel_search.donors import Library,UNIT
from matmul.constructive16.tree_pricing.dots import Dot,OutputSpace
from matmul.submissions.search_64431 import core
from . import archive as A
from .relay import book


@lru_cache(maxsize=1)
def native():
    fn=ctypes.CDLL(str(A.WORK/'dotsearch.so')).dot_search
    fn.restype=c_int
    fn.argtypes=[c_int]*6+[c_void_p]*3+[c_uint,c_void_p,c_void_p]
    return fn


def capture_space(room,times,exit_time):
    """Minimum capacity until and including the next event before new writes."""
    space=np.empty((len(times),2,room.shape[1]),np.int16)
    space[:,0]=room[times]
    space[:,1]=np.minimum.reduceat(room[:exit_time],times,axis=0)
    np.minimum(space[:-1,1],space[1:,0],out=space[:-1,1])
    return space


def reclaim(room,plan,exit_time,step=-1):
    """Reserve each gap's peak use, allowing a last reader to reuse its source."""
    live=Counter()
    peak=Counter()
    previous=plan.births[0]//UNIT
    def apply(stop):
        for z,n in peak.items():
            room[previous,z]+=step*n
        if stop>previous+1:
            for z,n in live.items():
                if n:room[previous+1:stop,z]+=step*n
    for i in sorted(range(31),key=plan.births.__getitem__):
        t=plan.births[i]//UNIT
        if t!=previous:
            apply(t)
            previous=t
            peak=live.copy()
        if i>=16:
            for j in plan.children[i-16]:
                k=plan.tiers[j]
                assert live[k]>0
                live[k]-=1
        z=plan.tiers[i]
        live[z]+=1
        peak[z]=max(peak[z],live[z])
    assert sum(live.values())==1
    apply(exit_time)


def prepare(room,original,exit_time,span):
    products=[t//UNIT for t in original.births[:16]]
    # Firing just before an incumbent addition, just before a product or
    # immediately after a product always has a position in the search.
    epochs=set(products)
    for t in original.births[16:]:
        if t//UNIT>products[0]:
            epochs.add(t//UNIT-1)
    epochs.update(t-1 for t in products[1:])
    if span:
        for t in products:
            epochs.update(range(max(products[0],t-span),min(exit_time,t+span+1)))
    times=np.array(sorted(epochs),np.int32)
    assert times[0]==products[0] and times[-1]<exit_time
    load=np.isin(times,products).astype(np.int32)
    space=capture_space(room,times,exit_time)
    return times,load,space


def solve(room,original,g,exit_time,limit,maximum,breadth,choices,span,seed,*,prepared=None,blocked=()):
    products=[t//UNIT for t in original.births[:16]]
    times,load,space=prepared if prepared is not None else prepare(room,original,exit_time,span)
    if blocked:
        space=space.copy()
        for t,z,*reserved in blocked:
            i=int(np.searchsorted(times,t,'right'))-1
            if i<0:continue
            cap=int(room[t,z])-(reserved[0] if reserved else 1)
            assert cap>=0
            space[i,1,z]=min(space[i,1,z],cap)
            if times[i]==t:
                space[i,0,z]=min(space[i,0,z],cap)
                if i:space[i-1,1,z]=min(space[i-1,1,z],cap)
    result=np.empty((31,4),np.int32)
    stats=np.empty(3,np.int64)
    fee=native()(room.shape[1]-1,len(times),limit,maximum,breadth,choices,times.ctypes.data,load.ctypes.data,
                space.ctypes.data,seed,result.ctypes.data,stats.ctypes.data)
    if fee<0:raise ValueError('Reduction failed')
    data=dict(zip(('states','generated','pruned'),stats.tolist()))
    if not fee:return None,data
    tiers=[0]*31
    pending=[[] for _ in range(room.shape[1])]
    births=list(original.births[:16])
    children=[]
    ix=0
    for u,a,b,z in result.tolist():
        if not a:
            assert not b and times[u]==products[ix]
            dest=ix
            ix+=1
        else:
            dest=len(births)
            children.append((pending[a].pop(),pending[b].pop()))
            births.append(int(times[u])*UNIT+50000+g*16+len(children))
        tiers[dest]=z
        pending[z].append(dest)
    q=Dot(tuple(births),tuple(children),tuple(tiers))
    assert ix==16 and len(births)==31 and sum(tiers)==fee
    q.intervals(exit_time*UNIT)
    return q,data


def sweep(key,seed=93,maximum=4,breadth=12,choices=3,span=1,neutral=0.,count=256):
    clock=perf_counter()
    c=Library(A.fetch(key).decode())
    d=OutputSpace(c)
    end=len(c.p.ops)+1
    assert all(len(q.tiers)==31 and len(q.children)==15 for q in d.plans)
    rng=Random(seed)
    order=list(range(256))
    rng.shuffle(order)
    stats=Counter()
    changes={}
    room=np.ascontiguousarray(d.free,dtype=np.int16)
    before=core.assignment_score(c.p)
    gains=[]
    for g in order[:count]:
        base=d.plans[g]
        cells=base.intervals(end*UNIT)
        book(room,cells,1)
        tied=rng.random()<neutral
        q,data=solve(room,base,g,end,sum(base.tiers)-int(not tied),maximum,breadth,choices,span,rng.randrange(1<<32))
        stats.update(data)
        if q is None:
            book(room,cells,-1)
            stats['misses']+=1
            continue
        reclaim(room,q,end)
        gain=sum(base.tiers)-sum(q.tiers)
        stats['gains' if gain else 'ties']+=1
        stats['gain']+=gain
        changes[g]=q
        if gain:
            gains.append([g,gain])
            print('gain',g,gain,flush=True)
    if room[:,1:].min()<0:raise ValueError('Capacity overload')
    body=d.build(changes,{}) if changes else c.body
    assert before-stats['gain']==core.assignment_score(core.parse_ir(body))
    note=f"Rebuild all 15 additions for each selected dot, charging each new result for its later read. Improved {stats['gains']} outputs and tied on {stats['ties']}. Seed {seed}."
    rec=A.submit(body,key,'reductions',note,perf_counter()-clock)
    report=dict(receipt=rec,before=before,seed=seed,maximum=maximum,breadth=breadth,choices=choices,span=span,
        neutral=neutral,count=count,elapsed=perf_counter()-clock,stats=dict(stats),gains=gains)
    folder=A.WORK/'reductions'
    folder.mkdir(exist_ok=True,parents=True)
    (folder/(str(rec['seq'])+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(rec['status'],rec['score'],(rec.get('sha') or '')[:16],dict(stats),round(report['elapsed'],3),flush=True)
    if rec['error']:raise ValueError(rec)
    return rec


def run(key,rounds,follow,seed,**opts):
    for i in range(rounds):
        if not key or (i>0 and follow):
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief("reductions","active",f"Rebuild complete addition trees and place the final outputs. Pass {i+1} of {rounds}.",key)
        receipt=sweep(key,seed+231*i,**opts)
        key=receipt['sha']
    A.brief("reductions","complete",f"Completed {rounds} passes over reduction trees. Final cost {receipt['score']:,}.",key)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--seed',type=int,default=2378)
    p.add_argument('--maximum',type=int,default=4)
    p.add_argument('--breadth',type=int,default=12)
    p.add_argument('--choices',type=int,default=3)
    p.add_argument('--span',type=int,default=1)
    p.add_argument('--neutral',type=float,default=0.)
    p.add_argument('--count',type=int,default=256)
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
