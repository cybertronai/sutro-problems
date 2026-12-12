"""Generate independent roots for the 16×16 search without reading a source IR.

Each band traverses its columns in alternating directions. Each column traverses
its rows in alternating directions. Pair order is continuous across columns so
the product at a turn can share a row input with its predecessor.
"""
from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass
from time import perf_counter

from matmul.submissions.search_64431 import core
from . import archive as A

def chunks(sizes):
    out=[]
    lo=0
    for s in sizes:
        if s<1:raise ValueError("Block sizes must be positive")
        out.append(list(range(lo,lo+s)))
        lo+=s
    if lo!=16:raise ValueError("Block sizes must sum to 16")
    return out


@dataclass(frozen=True)
class Layout:
    panels:tuple=(8,8)
    rows:tuple=(5,5,6)
    inner:tuple=(2,)*8
    order:str="snake"
    combine:str="pair"
    relay:str="end"
    rotate:int=0
    transpose:bool=False
    def visits(self):
        rev_k=rev_i=flip=False
        for pi,cols in enumerate(chunks(self.panels)):
            blocks=chunks(self.rows)
            if pi%2:blocks.reverse()
            for bi,rows in enumerate(blocks):
                pairs=chunks(self.inner)
                if rev_k:pairs.reverse()
                for ki,group in enumerate(pairs):
                    js=cols if ki%2==0 else cols[::-1]
                    for ji,j in enumerate(js):
                        line=(rows[::-1] if rev_i else rows)[:]
                        if self.order=='turn' and len(line)>3 and ji%2==0:
                            line[1],line[-2]=line[-2],line[1]
                        if self.order=='cycle':
                            shift=(ji//2)%len(rows)
                            line=[rows[(rows.index(i)+shift)%len(rows)] for i in line]
                        for i in line:
                            ks=group if not flip else group[::-1]
                            if self.rotate:
                                ks=[(k+self.rotate*(pi*len(blocks)+bi))%16 for k in ks]
                            yield (i,j,ks)
                            flip=not flip
                        rev_i=not rev_i
                rev_k=not rev_k

    def arithmetic(self):
        acc={}
        ops=[]
        def emit(code,a,b):
            out=len(ops)+512
            ops.append(core.Op(out,code,(a,b)))
            return out
        for i,j,group in self.visits():
            loc=16*i+j
            part=acc.get(loc) if self.combine=="serial" else None
            for k in group:
                term=emit("mul",16*i+k,256+16*k+j)
                part=term if part is None else emit('add',part,term)
            if self.combine=="pair" and loc in acc:
                part=emit("add",acc[loc],part)
            acc[loc]=part
        return core.Program(tuple(range(512)),ops,tuple(acc[i] for i in range(256)),{})

    def construct(self):
        p=self.arithmetic()
        # Cluster near-term demands. Main storage is an inexpensive copy with
        # shorter lifetime than the source. A copy for a later group can come
        # from a just-produced low-tier value instead of the original input.
        requests=[[] for _ in range(512)]
        for t,op in enumerate(p.ops):
            if op.code=="mul":
                for v in op.src: requests[v].append(t)
        before={}
        suppliers={}
        next_id=512+len(p.ops)
        def new(t,parent):
            nonlocal next_id
            value=next_id
            next_id+=1
            before.setdefault(t,[]).append((value,parent))
            return value
        for v,rs in enumerate(requests):
            assert len(rs)==16
            is_a=v<256
            threshold=72 if is_a else 35
            groups=[[rs[0]]]
            for t in rs[1:]:
                if t-groups[-1][-1]>threshold:groups.append([])
                groups[-1].append(t)
            old=v
            for g,demand in enumerate(groups):
                a,b=demand[0],demand[-1]
                rest=len(groups)-1-g
                if len(demand)==1:
                    suppliers[v,a]=old
                    continue
                warm=old if a<11 and g==0 else new(a,old)
                hot=new(a,warm) if is_a and warm!=old and len(demand)>3 else warm
                for t in demand:
                    suppliers[v,t]=warm if t==a else hot
                if rest==0 or self.relay=="none":continue
                if self.relay=="all" or (is_a and a>2800) or (not is_a and (g>0 or a>3900 or a<900)):
                    if self.relay=="start":old=new(a,warm)
                    else:
                        tail=hot
                        if is_a:
                            tail=new(b,hot)
                            suppliers[v,b]=tail
                        old=new(b,tail)
        ops=[]
        lut={i:i for i in p.inputs}
        def put(value,code,src):
            dest=len(ops)+512
            ops.append(core.Op(dest,code,tuple(lut[x] for x in src)))
            lut[value]=dest
        for t,op in enumerate(p.ops):
            for dest,source in before.get(t,()):
                put(dest,"copy",(source,))
            put(op.dest,op.code,[suppliers.get((x,t),x) for x in op.src])
        if self.transpose:
            def trans(x):
                if x>=512:return x
                t=(x%16)*16+(x%256)//16
                return t+(256 if x<256 else 0)
            ops=[core.Op(o.dest,o.code,tuple(map(trans,o.src))) for o in ops]
        return core.Program(p.inputs,ops,tuple(lut[p.outputs[i%16*16+i//16 if self.transpose else i]] for i in range(256)),{})


def greedy(p):
    """Cheap feasible start. Pack the hottest reads first."""
    import numpy as np
    lives=core.lifetimes(p)
    start,stop,w=np.asarray(list(lives.values())).T
    if min(w)<=0:raise ValueError('Unused value')
    best=None
    for a,b in [(0,1.15),(1,1.3),(0,1.9),(2,1.45),(3,1.75)]:
        order=np.argsort((stop-start+a)/w**b,kind='stable')
        z=np.empty(len(lives),int)
        K=40
        avail=np.repeat((2*np.arange(1,K+1)-1).astype(np.int16)[:,None],len(p.ops)+1,axis=1)
        for i in order:
            l,r=int(start[i]),int(stop[i])
            sub=avail[:,l:r]
            k=int(np.argmax(np.min(sub,axis=1)>0))
            sub[k]-=1
            z[i]=k+1
        assert np.min(avail)>=0
        total=int(z@w)
        if best is None or total<best[0]:best=(total,z)
    q=p.clone()
    q.assignment=core.color_tiers(q,best[1])
    return core.emit(q)


def root(layout):
    t0=perf_counter()
    p=layout.construct()
    ir=greedy(p)
    s="+".join(map(str,layout.panels))
    rows="/".join(map(str,layout.rows))
    result=A.submit(ir,None,'fresh',f'Generate {s} panels with {rows} rows. Use {layout.order} order, {layout.combine} sums and {layout.relay} relays.',perf_counter()-t0,kind='design')
    print(result,flush=True)
    if result['error']:raise ValueError(result)
    return result['sha']


def sizes(arg):
    return tuple(map(int,arg.split(',')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panels',type=sizes,default=(8,8))
    p.add_argument('--rows',type=sizes,default=(5,5,6))
    p.add_argument('--inner',type=sizes,default=(2,)*8)
    p.add_argument('--order',choices=['snake','turn','cycle'],default='snake')
    p.add_argument('--combine',choices=['pair','serial'],default='pair')
    p.add_argument('--relay',choices=['end','none','all','start'],default='end')
    p.add_argument('--rotate',type=int,default=0)
    p.add_argument('--transpose',action='store_true')
    root(Layout(**vars(p.parse_args())))
