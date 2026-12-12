"""Reallocate input replicas with a time-expanded search on free storage."""
from __future__ import annotations

import argparse
import ctypes
import json
from collections import Counter
from ctypes import c_int, c_uint, c_void_p
from random import Random
from time import perf_counter
from functools import lru_cache

import numpy as np

from matmul.submissions.search_64431 import core
from matmul.constructive16.panel_search.donors import Library, Plan, UNIT
from . import archive as A

@lru_cache(maxsize=1)
def native():
    fn=ctypes.CDLL(str(A.WORK/'relay.so')).relay_prices
    fn.restype=c_int
    fn.argtypes=[c_int,c_int,c_void_p,c_void_p,c_int,c_int,c_int,c_int,c_uint,c_void_p,c_void_p,c_void_p]
    return fn


@lru_cache(maxsize=1)
def fast_functions():
    library=ctypes.CDLL(str(A.WORK/'relay.so'))
    ends=library.relay_ends
    ends.argtypes=[c_int,c_int,c_void_p,c_void_p]
    ends.restype=c_int
    fn=library.relay_replan
    fn.argtypes=[*native().argtypes,c_int,c_int,c_void_p,c_int,c_void_p]
    fn.restype=c_int
    return ends,fn


class Availability:
    """Precompute the expiry of a free slot at each tier, then overlay changes."""
    def __init__(self,room):
        self.base=np.empty((len(room)+1,room.shape[1]),np.int32)
        self.refresh(room)
        self.release([])

    def refresh(self,room):
        assert room.flags['C_CONTIGUOUS'] and room.dtype==np.int16
        assert room.shape==self.base[:-1].shape
        status=fast_functions()[0](room.shape[1]-1,len(room),room.ctypes.data,self.base.ctypes.data)
        if status:raise ValueError('Unsupported room table')

    def release(self,ranges):
        self.freed=np.array(ranges,dtype=np.int32).reshape(-1,3)


def solve(room,req,raw,limit,live=2,add=2,pref=0,seed=1,*,availability=None,blocked=()):
    assert room.flags['C_CONTIGUOUS'] and room.dtype==np.int16
    demands=np.array(req,dtype=np.int32)//UNIT-1
    assert 1<=len(demands)<=16 and 0<=demands[0] and demands[-1]<len(room)
    assert np.all(np.diff(demands)>0)
    out=np.empty((96,3),np.int32)
    edges=np.empty(len(demands),np.int32)
    stats=np.zeros(4,np.int64)
    args=(demands.ctypes.data,limit,live,add,pref,seed,out.ctypes.data,edges.ctypes.data,stats.ctypes.data)
    if availability is None:
        if blocked:raise ValueError("An overlay requires the base availability table")
        n=native()(room.shape[1]-1,len(req),room.ctypes.data,*args)
    else:
        assert availability.base[:-1].shape==room.shape
        forbidden=np.array(list(blocked),dtype=np.int32).reshape(-1,2)
        freed=availability.freed
        n=fast_functions()[1](room.shape[1]-1,len(req),availability.base.ctypes.data,*args,
                   len(room),len(freed),freed.ctypes.data,len(forbidden),forbidden.ctypes.data)
    if n<0:raise ValueError(f'Native search failed for input {raw}')
    info=dict(zip(('cost','visits','probes','width'),stats.tolist()))
    if n==0:return None,info
    assert out[0,0]==-1 and out[0,1]==-1
    # Reserve private, ordered transfer times in each free gap.
    births=(0,)+tuple(int(t)*UNIT+1+raw*96+i for i,t in enumerate(out[1:n,0]))
    plan=Plan(births,tuple(out[1:n,1].tolist()),tuple(edges.tolist()),tuple(out[:n,2].tolist()))
    cells=plan.intervals(req)
    assert sum(z*w for a,b,z,w in cells)==info['cost']
    assert len(cells)==len(births)
    return plan,info


def book(room,cells,step):
    for a,b,z,w in cells:
        room[a//UNIT:(b+UNIT-1)//UNIT,z]+=step


def sweep(key,seed,live,add,pref,neutral,count=512):
    start=perf_counter()
    rng=Random(seed)
    c=Library(A.fetch(key).decode())
    room=np.ascontiguousarray(c.free,dtype=np.int16)
    owners=list(range(512))
    rng.shuffle(owners)
    changes={}
    stats=Counter()
    for raw in owners[:count]:
        book(room,c.cells[raw],1)
        plan,r=solve(room,c.requests[raw],raw,c.cost[raw],live,add,pref,rng.randrange(2**32))
        stats.update({k:r[k] for k in ('visits','probes')})
        stats['width']=max(stats['width'],r['width'])
        if plan is not None and (r['cost']<c.cost[raw] or rng.random()<neutral):
            cells=plan.intervals(c.requests[raw])
            gain=c.cost[raw]-r['cost']
            changes[raw]=plan
            stats['gain']+=gain
            stats['left' if raw<256 else 'right']+=gain
            stats['cheaper' if gain else 'neutral']+=1
        else:
            cells=c.cells[raw]
            stats['no_plan']+=int(plan is None)
        book(room,cells,-1)
    if room[:,1:].min()<0:raise ValueError("Overcommitted slots")
    body=c.build(changes) if changes else c.body
    before=core.assignment_score(c.p)
    assert before-stats['gain']==core.assignment_score(core.parse_ir(body))
    note=f"Move input replicas through free storage slots at reads and slot expirations. Retain up to {live} prices. Reduce cost for {stats['cheaper']} inputs and tie on {stats['neutral']}. Seed {seed}."
    rec=A.submit(body,key,'relay',note,perf_counter()-start)
    summary=dict(receipt=rec,seed=seed,live=live,add=add,pref=pref,neutral=neutral,count=count,
        stats=dict(stats),before=before,elapsed=perf_counter()-start)
    w=A.WORK/'relay'
    w.mkdir(exist_ok=True,parents=True)
    (w/f"{rec['seq']}.json").write_text(json.dumps(summary,indent=2)+'\n')
    print(rec['status'],rec['score'],(rec.get('sha') or '')[:16],dict(stats),round(summary['elapsed'],3),flush=True)
    if rec['error']:raise ValueError(rec)
    return rec

def run(key,rounds,seed,live,add,pref,neutral,count,follow):
    for i in range(rounds):
        if not key or (i>0 and follow):
            with A.connect(True) as db:key=db.execute('SELECT sha FROM programs ORDER BY score,seq DESC LIMIT 1').fetchone()[0]
        A.brief("relay","active",f"Search for routes through available memory for each of {count} inputs. Pass {i+1} of {rounds}.",key)
        receipt=sweep(key,seed+231*i,live,add,pref if pref!=2 else (1 if i%2==0 else -1),neutral,count)
        key=receipt['sha']
    A.brief("relay","complete",f"Completed {rounds} passes through available slots. The final result costs {receipt['score']:,}.",key)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--key')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--seed',type=int,default=14031)
    p.add_argument('--live',type=int,default=4)
    p.add_argument('--add',type=int,default=4)
    p.add_argument('--pref',type=int,default=0,choices=[-1,0,1,2])
    p.add_argument('--neutral',type=float,default=1.0)
    p.add_argument('--count',type=int,default=512)
    p.add_argument('--follow',action='store_true')
    run(**vars(p.parse_args()))
