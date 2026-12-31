"""Layout, template multipliers and binary schedule archive for OrbitStack."""
from pathlib import Path
import json, hashlib
import numpy as np
from network import *

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Run:
    def __init__(self,n=10000,t=10000):
        self.n,self.t=n,t
        self.core=g=Program()
        self.order,self.rates=schedule(n)
        # 125 examples of 82 words per storage tile, successive tiles in a 10-column rectangle.
        self.first_store=len(g.tiles)
        rows=np.arange(n,dtype=np.int32)//125
        self.storage=np.repeat(120+rows%10+250*(2+rows//10),82)
        self.first_port=self.first_store+len(self.storage)
        self.tile=np.concatenate([np.array(g.tiles,dtype=np.int32),self.storage,np.arange(250,dtype=np.int32)])
        self.names=['init','forward','backward','step','argmax','clean']+['warp'+str(i)for i in range(1,WARP_COUNT+1)]
        freq=np.bincount(self.order[:,1],minlength=WARP_COUNT+1)
        self.freq=np.asarray([1,n*EPOCHS+t,n*EPOCHS,len(self.rates),t,t+freq[0],*freq[1:]],dtype=np.int64)
    def save(self,path):
        g=self.core
        with Path(path).open('wb') as f:
            def write(a):
                np.asarray(a,dtype='<i4').tofile(f)
            write([0x4f524201,self.n,self.t,EPOCHS,BATCH,WARP_COUNT,CENTER,self.first_store,self.first_port,
                   g.raw[0],g.pred,len(g.acc),len(CPU)])
            write(self.tile)
            write(g.acc)
            write([(p,g.rate[p],g.scale[p])for p in CPU])
            write(self.rates)
            write(self.order)
            for name in self.names:
                x=g.fragments[name]
                write([len(x)])
                write(x)
    def operations(self):
        """Rows are op, processor, destination, a, b, c. Grouped counts only, see trace.cpp for chronological replay."""
        for name,m in zip(self.names,self.freq):
            if m:yield self.core.fragments[name],int(m)
        g=self.core
        rows=[]
        for p in CPU:
            # Literal value irrelevant to access counting.
            rows.append([SET,p,g.rate[p],0,0,0])
            rows.append([DIV,p,g.rate[p],g.rate[p],g.scale[p],0])
        yield np.asarray(rows,np.int32),len(self.rates)
        def rows(op,p,d,a):
            x=np.zeros((len(d),6),np.int32);x[:,0]=op;x[:,1]=p;x[:,2]=d;x[:,3]=a
            return x
        for lo in range(0,self.n*82,100000):
            k=np.arange(lo,min(lo+100000,self.n*82),dtype=np.int32)
            port=k%250;slot=self.first_port+port
            dest=self.first_store+np.where(k<81*self.n,k//81*82+k%81,(k-81*self.n)*82+81)
            yield rows(RECV,port,slot,0),1
            yield rows(COPY,port,dest,slot),1
            yield rows(COPY,CENTER,g.raw[0]+k%82,self.first_store+k),EPOCHS
        for lo in range(0,self.t*81,100000):
            k=np.arange(lo,min(lo+100000,self.t*81),dtype=np.int32)
            port=(self.n*82+k)%250;slot=self.first_port+port
            yield rows(RECV,port,slot,0),1
            yield rows(COPY,port,g.raw[0]+k%81,slot),1
        k=np.arange(self.t,dtype=np.int32)
        port=k%250;slot=self.first_port+port
        yield rows(COPY,CENTER,slot,g.pred),1
        yield rows(SEND,port,slot*0,slot),1

def count(run,placement):
    tile=run.tile
    used=np.zeros(len(tile),np.int64)
    byop=np.zeros(len(OPS),np.int64)
    arity=np.asarray(ARITY,dtype=np.int8)
    nr=nw=rr=rw=mesh=tape=cycles=0
    for rows,n in run.operations():
        op,p,d,a,b,c=rows.T
        assert op.min()>=0 and op.max()<=SEND and p.min()>=0 and p.max()<31250
        byop+=np.bincount(op,minlength=len(OPS))*n
        for pos,k in enumerate((d,a,b,c)):
            mask=(op!=SEND)if not pos else arity[op]>=pos
            addr=k[mask]
            if not len(addr):continue
            assert addr.min()>=0 and addr.max()<len(tile)
            np.add.at(used,addr,n)
            P=p[mask];Q=tile[addr]
            L=np.abs(P//250-Q//250)+np.abs(P%250-Q%250)
            total=int(L.sum())*n
            rem=int(np.count_nonzero(L))*n
            if pos:
                nr+=len(addr)*n;rr+=rem;cycles+=len(addr)*n+2*total
            else:
                nw+=len(addr)*n;rw+=rem;cycles+=len(addr)*n+total+rem
            mesh+=256*total
        for kind,x in [(RECV,d),(SEND,a)]:
            active=op==kind
            P=p[active]
            assert np.array_equal(P,tile[x[active]])
            tape+=int((64+128*(P//250)).sum())*n
            cycles+=int((P//250+1).sum())*n
    # Rank all legal cells by exact model distance. Higher-traffic addresses get the shorter wires.
    legal=np.array(sorted((abs(i-64)+abs(j-63),i,j)for i in range(128)for j in range(128)
                          if not(32<=i<96 and 32<=j<96)),dtype=np.int32)
    assert len(legal)==12288 and legal[0,0]==32
    order=np.lexsort((np.arange(len(tile)),-used,tile))
    starts=np.r_[True,tile[order][1:]!=tile[order][:-1]]
    r=np.arange(len(tile))
    rank=r-np.maximum.accumulate(np.where(starts,r,0))
    assert rank.max()<12288
    dist=np.empty((len(tile),3),np.int32)
    dist[order]=legal[rank]
    np.column_stack([tile,dist[:,1:],used]).astype('<i8').tofile(placement)
    local=int(np.maximum(50,dist[:,0]*2)@used)
    assert byop[RECV]==82*run.n+81*run.t and byop[SEND]==run.t
    assert int(used.sum())==nr+nw==int(byop@arity)+int(byop.sum())-int(byop[SEND])
    return dict(instructions=int(byop.sum()),op_counts={q:int(v)for q,v in zip(OPS,byop)},
              reads=nr,writes=nw,remote_reads=rr,remote_writes=rw,
              active_issuers=250+sum(p>=250 for p in CPU),
              tiles_with_scratch=len(set(tile)),peak_reserved_words=int(rank.max()+1),
              reserved_words=len(tile),used_words=int(np.count_nonzero(used)),
              local_hops=local,mesh_hops=mesh,tape_hops=tape,total_fJ=local+mesh+tape,
              cycles=cycles,energy_mJ=(local+mesh+tape)/1e12,elapsed_ms=cycles/1e6)
if __name__=='__main__':
    import sys,time
    d=Path(sys.argv[1]);d.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    run=Run(*map(int,sys.argv[2:]))
    run.save(d/'program.bin')
    s=count(run,d/'layout.bin')
    s['seconds']=time.monotonic()-t
    print(json.dumps(s))
