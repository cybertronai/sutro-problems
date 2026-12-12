"""Recombine schedules via equal multisets of live polynomials and memory tiers.

Hashes only propose edges. Each chosen edge is checked by explicit matching before
recoloring. Symbolic replay is still required on the complete, emitted program.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from functools import lru_cache
from time import perf_counter

from matmul.submissions.search_64431 import core
from . import archive as A

MASK=(1<<128)-1
@lru_cache(maxsize=400000)
def fp(tag, tier):
    # A commutative multiset hash. Never used as a correctness test.
    from hashlib import blake2b
    return int.from_bytes(blake2b((tag*1024+tier).to_bytes(8,'little'),digest_size=16).digest(),'little')


class Trace:
    def __init__(self,key,body=None):
        self.key=key
        self.p=p=core.parse_ir((body if body is not None else A.fetch(key)).decode())
        self.z=z=[core.cost(addr) for addr in p.assignment.values()]
        self.tags=tags=list(range(512))
        self.lives=lives=core.lifetimes(p)
        n=len(p.ops)
        changes=[0]*(n+2)
        self.pre=[0]
        self.endfee=sum(z[i] for i in p.outputs)
        for op in p.ops:
            self.pre.append(self.pre[-1]+sum(z[x] for x in op.src))
            a=tags[op.src[0]]
            if op.code=='copy':
                val=a
            elif op.code=='mul':
                left,right=sorted([a,tags[op.src[1]]])
                if not (left<256<=right<512 and left%16==(right-256)//16):
                    raise ValueError('Nonclassical multiplication')
                val=512+(((left//16)*16+right%16)<<16)+(1<<(left%16))
            else:
                b=tags[op.src[1]]
                if (op.code!='add' or min(a,b)<512 or (a-512)>>16 != (b-512)>>16
                        or (a-512)&(b-512)&65535):
                    raise ValueError('Expected disjoint partial sums')
                val=512+((a-512)|(b-512))
            tags.append(val)
        for i,(l,r,w) in lives.items():
            value=fp(tags[i],z[i])
            changes[l]+=value
            changes[r]-=value
        self.keys=[]
        state=0
        for d in changes[:-1]:
            state=(state+d)&MASK
            self.keys.append(state)
        self.score=self.pre[-1]+self.endfee
        assert self.score==core.assignment_score(p) and len(self.pre)==len(self.keys)

    def alive(self,i):
        m=defaultdict(list)
        for x,(l,r,w) in self.lives.items():
            if l<=i<r:
                m[self.tags[x],self.z[x]].append(x)
        return m


def shortest(traces,rng,limit=25,toll=0):
    """Sweep positive-weight paths. Any prefix or suffix can be taken from any donor."""
    d={}
    visits=0
    best=float('inf')
    chosen=None
    order=list(range(len(traces)))
    for it in range(limit):
        changed=0
        rng.shuffle(order)
        for k in order:
            tr=traces[k]
            offset=-tr.pre[0]
            left=0
            prev=None
            for i,(key,base) in enumerate(zip(tr.keys,tr.pre,strict=True)):
                val=base+offset
                old=d.get(key)
                if old is None or old[0]>val:
                    d[key]=(val,(k,left,i,prev))
                    changed+=1
                elif old[0]+toll<val:
                    offset=old[0]+toll-base
                    left=i
                    prev=old[1]
                visits+=1
            total=tr.score+offset+tr.pre[0]
            if total<best:
                best=total
                chosen=(k,left,len(tr.p.ops),prev)
        if not changed: break
    parts=[]
    while chosen is not None:
        k,l,r,chosen=chosen
        if l<r: parts.append((k,l,r))
    return best,list(reversed(parts)),dict(states=len(d),visits=visits,sweeps=it+1,converged=not changed)


def assemble(traces,blocks):
    current=None
    ops=[]
    bound={}
    fees={}
    pointer=0
    for k,l,r in blocks:
        tr=traces[k]
        if current is None:
            assert l==0
            bound={i:i for i in tr.p.inputs}
            fees={i:tr.z[i] for i in tr.p.inputs}
        else:
            outgoing=current.alive(pointer)
            incoming=tr.alive(l)
            if set(incoming)!=set(outgoing):
                raise ValueError('Unequal frontiers')
            bound={x:bound[y] for typ,xs in incoming.items()
                   for x,y in zip(xs,outgoing[typ],strict=True)}
        for op in tr.p.ops[l:r]:
            v=len(ops)+512
            ops.append(core.Op(v,op.code,tuple(bound[i] for i in op.src)))
            fees[v]=tr.z[op.dest]
            bound[op.dest]=v
        current=tr
        pointer=r
    assert pointer==len(current.p.ops)
    out=tuple(bound[v] for v in current.p.outputs)
    prog=core.Program(current.p.inputs,ops,out,{})
    return prog,fees

def materialize(traces,blocks):
    prog,fees=assemble(traces,blocks)
    prog.assignment=core.color_tiers(prog,fees)
    return core.emit(prog)


def run(keys,seed=66):
    now=perf_counter()
    traces=[Trace(key) for key in keys]
    score,parts,stats=shortest(traces,random.Random(seed))
    best=min(tr.score for tr in traces)
    stats.update(donors=keys,seed=seed,parts=parts,before=best,after=score)
    print('stitch',len(keys),'parents',stats['states'],'states',best,score,len(parts),'sections',flush=True)
    if len(parts)>1:
        body=materialize(traces,parts)
        assert core.verify_ir(body)['score']==score
        donor_set={k for k,l,r in parts}
        # Use the donor contributing the most operations as the primary parent.
        k=max(donor_set,key=lambda t:sum(r-l for i,l,r in parts if i==t))
        stats['receipt']=A.submit(body,keys[k],'stitch',
             f'Join {len(parts)} sections from {len(donor_set)} programs with matching live values and tiers.',
             seconds=perf_counter()-now)
        A.sections(stats)
    stats['seconds']=perf_counter()-now
    return stats


def batch(tag,n,lanes,depth,repeat,seed):
    import time
    w=A.WORK/'stitch'/tag
    w.mkdir(exist_ok=True,parents=True)
    rng=random.Random(seed)
    for it in range(repeat):
        with A.connect(True) as db:
            args=lanes.split(",")
            marks=','.join(['?']*len(args))
            pool=[r[0] for r in db.execute(f"""SELECT sha FROM programs WHERE lane IN ({marks}) AND depth>=?
                         ORDER BY score,seq DESC LIMIT ?""",(*args,depth,n*3))]
        keys=(pool[:n] if it==0 else rng.sample(pool,min(len(pool),n)))
        if not keys: break
        A.brief("stitch","active",f"Look for compatible handoffs between {len(keys)} schedules. Check every live value at a chosen handoff.",keys[0])
        rec=run(keys,rng.randrange(10000000))
        (w/f"{time.time_ns()}.json").write_text(json.dumps(rec,indent=2)+"\n")
    A.brief("stitch","complete",f"Evaluated {repeat} pools of archived schedules for exact handoffs. Retained all verified combinations.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--n",type=int,default=20)
    p.add_argument("--lanes",default="windows,panels,stitch")
    p.add_argument("--depth",type=int,default=1)
    p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--seed",type=int,default=319)
    batch(**vars(p.parse_args()))
