"""Combine traces even if the matching live values have different storage costs.

The relaxed edge score guides proposals only. Every surviving join receives a
fresh physical allocation and exact replay. The evidence records the operation
ranges so the SSA graph can be reconstructed without an LP solver.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from time import perf_counter,time_ns

from . import archive as A
from .stitch import Trace,MASK,fp,assemble,shortest
from matmul.submissions.search_64431 import core


class Loose(Trace):
    def index(self,protect=0,credit=1):
        self.protect=protect
        n=len(self.p.ops)
        changes=[0]*(n+2)
        potential=[0]*(n+2)
        for v,(l,r,_) in self.lives.items():
            z=self.z[v]
            tag=self.tags[v]
            lock=tag<512 or z<=abs(protect)
            if protect<0 and tag>=512 and (tag-512)&65535!=65535:lock=True
            h=fp(tag,z if lock else 0)
            changes[l]+=h
            changes[r]-=h
            # Reserve one future read for each resident value. This counts
            # the terminal output charge at birth for completed entries.
            if credit==2 and tag<512:continue
            if credit==3 and (tag<512 or (tag-512)&65535!=65535):continue
            potential[l]+=z
            potential[r]-=z
        state=reserve=0
        self.keys=[]
        charge=[]
        for i,d in enumerate(changes[:-1]):
            state=(state+d)&MASK
            reserve+=potential[i]
            self.keys.append(state)
            charge.append(reserve if credit and i else 0)
        if not hasattr(self,'physical'):
            self.physical=self.pre
        self.pre=[a+b for a,b in zip(self.physical,charge,strict=True)]
        return self

    def alive(self,i):
        m={}
        for x,(l,r,_) in self.lives.items():
            if l<=i<r:
                m.setdefault(self.tags[x],[]).append(x)
        for values in m.values():
            values.sort(key=lambda x:(self.z[x],x))
        return m

def feasible(prog,fees):
    import numpy as np
    lives=core.lifetimes(prog)
    start,stop,w=np.asarray(list(lives.values())).T
    order=np.argsort((stop-start+1)/(w+0.25),kind='stable')
    tier=np.asarray([fees[i] for i in range(len(fees))])
    K=max(32,int(tier.max())+1)
    free=np.repeat((np.arange(2*K+1)[::2]-1).astype(np.int16)[:,None],len(prog.ops)+1,axis=1)
    diff=np.zeros((K+1,free.shape[1]+1),np.int16)
    np.add.at(diff,(tier,start),1)
    np.add.at(diff,(tier,stop),-1)
    remaining=free-np.cumsum(diff[:,:-1],axis=1)
    congested=np.flatnonzero(remaining.min(1)<0)
    # Keep every conflict-free tier intact. Evacuate only intervals that
    # would collide at the new joins, then allow the LP to recolor them.
    moves=[]
    for z in congested:
        if not z:continue
        for i in order[tier[order]==z]:
            a,b=start[i],stop[i]
            if np.min(free[z,a:b])>0:
                free[z,a:b]-=1
            else:
                moves.append(i)
        remaining[z]=free[z]
    for i in moves:
        a,b=start[i],stop[i]
        options=np.flatnonzero(remaining[:,a:b].min(1)>0)
        if not len(options):raise ValueError("Exceeded repair capacity")
        z=options[0]
        remaining[z,a:b]-=1
        tier[i]=z
    prog.assignment=core.color_tiers(prog,tier)
    return len(moves)

def propose(traces,source,options,dossier):
    from .pricefit import transfer,Master
    parent=source
    prices=json.loads((A.WORK/'certs'/(parent[:16]+'.certificate.json')).read_bytes())
    original=core.parse_ir(A.fetch(parent).decode())
    best=min(tr.score for tr in traces)
    previous=set()
    for iteration,(protect,credit,toll,seed) in enumerate(options):
        now=perf_counter()
        rng=random.Random(seed)
        for t in traces:t.index(protect,credit)
        estimate,parts,stats=shortest(traces,rng,toll=toll)
        print('proposal',protect,credit,toll,'estimate',estimate,'actual best',best,'parts',len(parts),'states',stats['states'],flush=True)
        if len(parts)<2 or len(parts)>60 or tuple(parts) in previous:continue
        previous.add(tuple(parts))
        prog,fees=assemble(traces,parts)
        steps=feasible(prog,fees)
        pre=core.assignment_score(prog)
        k=max(28,max(core.cost(a) for a in prog.assignment.values())+1)
        rent=transfer(original,prog,prices['capacity_prices'],k)
        m=Master(prog,k)
        x=m.solve(rent,.2,.00005,18,False)
        body=next(m.round(x,24),None)
        if body is None:body=core.emit(prog)
        count=Counter()
        for idx,l,r in parts:count[idx]+=r-l
        key=traces[count.most_common(1)[0][0]].key
        rec=A.submit(body,key,'splice',f"Join {len(parts)} sections from {len(count)} programs with matching values. Reassign storage to resolve {steps} conflicts.",perf_counter()-now)
        print('score',pre,rec,flush=True)
        if rec['error']:raise ValueError(rec)
        stats.update(donors=[t.key for t in traces],source=source,seed=seed,parts=parts,before=best,
                     after=rec['score'],estimate=estimate,protect=protect,credit=credit,toll=toll,
                     receipt=rec,repair=steps,elapsed=perf_counter()-now)
        A.sections(stats)
        (dossier/(str(time_ns())+'.json')).write_text(json.dumps(stats,indent=2)+'\n')

def batch(source,n,spec,seed,rounds):
    rng=random.Random(seed)
    folder=A.WORK/'splice'/spec
    folder.mkdir(exist_ok=True,parents=True)
    with A.connect(True) as db:source=A.identify(db,source)
    for it in range(rounds):
        with A.connect(True) as db:
            pool=[r[0] for r in db.execute("SELECT sha FROM programs ORDER BY score,seq DESC LIMIT ?",(n*5,))]
            first=[r[0] for r in db.execute("SELECT sha FROM programs WHERE lane IN ('windows','copies','stitch','schedule','controls') GROUP BY lane HAVING min(score) ORDER BY score")]
        keys=list(dict.fromkeys(first+pool[:6]+rng.sample(pool,min(n,len(pool)))))
        A.brief("splice","active",f"Match live values across {len(keys)} schedules, relaxing tier assignments. Round {it+1} of {rounds}.",keys[0])
        traces=[Loose(k) for k in keys]
        options=[(p,c,t,rng.randrange(100000000)) for p,c,t in [(0,2,2),(3,1,1),(6,2,0),(0,2,1),(4,1,0),(-1,3,0),(10,1,0)]]
        propose(traces,source,options,folder)
    A.brief("splice","complete",f"Tested {rounds} groups of programs across seven rules for sharing intermediate values.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('spec')
    p.add_argument('--n',type=int,default=28)
    p.add_argument('--seed',type=int,default=2267)
    p.add_argument('--rounds',type=int,default=2)
    batch(**vars(p.parse_args()))
