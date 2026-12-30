"""Chronological v4 static generator for a committee of two-layer convolutional models."""
from setup_model import *
from types import SimpleNamespace
import math
import numpy as np

SET,COPY,ADD,SUB,MUL,DIV,GT,EQ,SELECT,RECV,SEND=range(11)
OPS=['set','copy','add','sub','mul','div','cmp.gt','cmp.eq','select','recv','send']
ARITY=[0,1,2,2,2,2,2,2,3,0,1]

CENTER=124
V=C*STRIDE*STRIDE
def banks(p):
    return (p-1,p+1,p+250,p+249,p+251,p+500)
CPU=[u for v in VIEWS for u in (v.site,*banks(v.site))]
RES=1<<23
MOM=.9
assert len(CPU)==len(set(CPU))
def fixed(x):
    a=int(round(float(x)*RES))
    if not -(1<<24)<a<(1<<24):
        raise ValueError('expected |set| < 2^24')
    return a

def schedule(count):
    if count%BATCH:raise ValueError('count must contain full batches')
    rng=np.random.Generator(np.random.PCG64(SEED))
    order=[];mode=[];rates=[]
    for epoch in range(EPOCHS):
        order.append(rng.permutation(count))
        if epoch<EPOCHS*.8:
            mode.append(rng.integers(1,1+WARP_COUNT,count))
        else:
            mode.append(np.zeros(count,dtype=np.int32))
        rate=RATE*min(1,(1-epoch/EPOCHS)*2.5)*min(1,(epoch+1)/3)
        for _ in range(count//BATCH):
            k=len(rates)+1
            rates.append(fixed(rate*math.sqrt(1-.995**k)/(1-MOM**k)))
    return (np.stack([np.concatenate(order),np.concatenate(mode)],axis=1).astype('<i4'),
            np.array(rates,dtype='<i4'))

def warps(view):
    rng=np.random.Generator(np.random.PCG64(view.seed+201))
    SHEAR,SHIFT=view.shear,view.shift
    for _ in range(WARP_COUNT):
        a,b,c,d,e,f=rng.uniform(-1,1,6)*np.array([SHEAR,SHEAR,SHIFT,SHEAR,SHEAR,SHIFT])
        table=[]
        for i in np.arange(14)-6.5:
            for j in np.arange(14)-6.5:
                x=min(13,max(0,6.5+i+a*i+b*j+c))
                y=min(13,max(0,6.5+j+d*j+e*i+f))
                x0=min(12,int(x));y0=min(12,int(y))
                h=x-x0;w=y-y0
                at=x0*14+y0
                t=[round(z*65536) for z in ((1-h)*(1-w),(1-h)*w,h*(1-w))]
                t.append(65536-sum(t))
                # Keep all interpolation coefficients nonnegative after rounding.
                if t[-1]<0:
                    t[int(np.argmax(t))]+=t[-1]
                    t[-1]=0
                table.append([(at+offset,k) for offset,k in zip((0,1,14,15),t) if k])
        yield table


def pooling(D,width):
    x=np.arange(D)[:,None]
    g=np.maximum(0.,1-np.abs(x-np.linspace(0,D-1,STRIDE))/width)
    return g/g.sum(0)

class Program:
    def __init__(self):
        self.tiles=[]
        self.op=[]
        self.p=CENTER
        self.rng=np.random.Generator(np.random.PCG64(SEED))
        self.fragments={}
        self.acc=[]
        self.learn=[]
        self.tmp={}
        self.const={}
        self.rate={}
        self.raw=self.reserve(CENTER,197)
        self.pixels=self.reserve(CENTER,28,28)
        self.pred=self.reserve(CENTER,1)[0]
        self.scale={}
        for p in CPU:
            self.p=p
            self.tmp[p]=self.reserve(p,8)
            self.rate[p]=self.reserve(p,1)[0]
            self.scale[p]=self.reserve(p,1)[0]
            self.emit(SET,self.scale[p],RES)
            for i in (0,1,BATCH):
                a=self.reserve(p,1)[0]
                self.const[p,i]=a
                self.emit(SET,a,i)
            for value in (.9,.1,.0025):
                a=self.reserve(p,1)[0]
                self.const[p,value]=a
                self.literal(a,value)
            a=self.reserve(p,1)[0]
            self.const[p,'eps']=a
            self.emit(SET,a,1000000)
            self.emit(DIV,a,self.k(1),a)

        self.views=[]
        for v in VIEWS:
            self.views.append(self.init_view(v))
        self.p=CENTER
        self.out=self.reserve(CENTER,10)
        self.finish('init')
        for a in self.views:
            self.p=a.site
            for i,loc in enumerate(a.input.flat):self.emit(SUB,loc,self.raw[i],self.k(.1))
        self.finish('clean')
        for k,tables in enumerate(zip(*(warps(v) for v in VIEWS)),1):
            for a,table in zip(self.views,tables):
                self.p=a.site
                self.interpolate(a.input,table)
            self.finish('warp'+str(k))
        for a in self.views:self.forward(a)
        self.finish('forward')
        for a in self.views:self.backward(a)
        self.finish('backward')
        self.step()
        self.finish('step')
        self.p=CENTER
        for j,d in enumerate(self.out):
            self.emit(COPY,d,self.views[0].out[j])
            for a in self.views[1:]:self.emit(ADD,d,d,a.out[j])
        self.argmax()
        self.finish('argmax')
        # Consume every 2 x 2 source block using three additions and a division.
        x=self.pixels
        r,u=self.tmp[CENTER][:2]
        for i in range(0,28,2):
            for j in range(0,28,2):
                self.emit(ADD,r,x[i,j],x[i,j+1])
                self.emit(ADD,u,x[i+1,j],x[i+1,j+1])
                self.emit(ADD,r,r,u)
                self.emit(DIV,self.raw[7*i+j//2],r,self.k(4))
        self.finish('half')

    def init_view(self,v):
        p=self.p=v.site
        self.rng=np.random.Generator(np.random.PCG64(v.seed))
        a=SimpleNamespace(site=p,s=v.first,t=v.second)
        a.m=m=15-a.s
        a.d=d=m+1-a.t
        for i in (*range(2,10),64,65536):
            loc=self.reserve(p,1)[0]
            self.const[p,i]=loc;self.emit(SET,loc,i)
        a.input=self.reserve(p,14,14)
        a.q=pooling(d,v.width)
        a.pool=self.reserve(p,d,STRIDE)
        for loc,u in zip(a.pool.flat,a.q.flat):self.literal(loc,u)
        a.Y=self.reserve(p,m,m,C1)
        a.sy=self.reserve(p+499,m,m,C1)
        a.dy=self.reserve(p,m,m,C1)
        a.X=self.reserve(p,C,d,d)
        a.dX=self.reserve(p+499,C,d,d)
        a.r=self.reserve(p,C,STRIDE,STRIDE)
        a.dr=self.reserve(p,C,STRIDE,STRIDE)
        a.P=self.reserve(p,STRIDE,d)
        a.z=self.reserve(p,H)
        a.slope=self.reserve(p,H)
        a.dz=self.reserve(p,H)
        a.out=self.reserve(p,10)
        a.err=self.reserve(p,10)
        a.wa,a.da=self.param(p,a.s*a.s,C1,weight=.7)
        a.ba,a.dba=self.param(p,1,C1,weight=0.)
        a.wb,a.dbw=self.param(p,a.t*a.t*C1,C,state=p+499)
        a.bb,a.dbb=self.param(p,1,C,weight=0.)
        a.scratch=self.reserve(p,max(a.s*a.s,a.t*a.t*C1)+1)
        a.units=[]
        for i,bank in enumerate(banks(p)):
            lo=H*i//len(banks(p))
            u=H*(i+1)//len(banks(p))-lo
            W,dW=self.param(bank,V,u)
            b,db=self.param(bank,1,u,weight=0.)
            a.units.append((bank,lo,W,dW,b,db,self.reserve(bank,V),self.reserve(bank,V),self.reserve(bank,u)))
        a.w,a.dw=self.param(p,H,10)
        a.b,a.db=self.param(p,1,10,weight=0.)
        return a
    def reserve(self,p,*shape):
        s=len(self.tiles);t=math.prod(shape)
        self.tiles.extend([p]*t)
        return np.arange(s,s+t,dtype=np.int32).reshape(shape)
    def emit(self,op,d,a=0,b=0,c=0):
        self.op.append((op,self.p,d,a,b,c))
    def k(self,x):
        return self.const[self.p,x]
    def literal(self,d,x):
        self.emit(SET,d,fixed(x))
        self.emit(DIV,d,d,self.scale[self.p])
    def finish(self,name):
        self.fragments[name]=np.asarray(self.op,dtype='<i4')
        self.op=[]
    def param(self,p,i,j,weight=1.,state=None):
        self.p=p
        s=p if state is None else state
        W=self.reserve(p,i,j);M=self.reserve(s,i,j);R=self.reserve(s,i,j);A=self.reserve(s,i,j)
        values=self.rng.normal(size=(i,j))*math.sqrt(2/i)*weight if weight else np.zeros((i,j))
        for w,m,r,a,v in zip(W.flat,M.flat,R.flat,A.flat,values.flat):
            self.literal(w,v)
            self.emit(SET,m,0)
            self.literal(r,.001)
            self.emit(SET,a,0)
            self.acc.append(a)
            self.learn.append((p,w,m,r,a))
        return W,A
    def mac(self,acc,x,y):
        u=self.tmp[self.p][0]
        self.emit(MUL,u,x,y)
        self.emit(ADD,acc,acc,u)
    def activate(self,z,a,s):
        w=self.tmp[self.p][1]
        self.emit(GT,w,z,self.k(0))
        self.emit(SELECT,s,w,self.k(1),self.k(LEAK))
        self.emit(MUL,a,z,s)
    def interpolate(self,input,table):
        w=self.tmp[self.p][1]
        for d,row in zip(input.flat,table):
            self.emit(SET,d,0)
            for idx,k in row:
                self.emit(SET,w,k)
                self.mac(d,w,self.raw[idx])
            self.emit(DIV,d,d,self.k(65536))
            self.emit(SUB,d,d,self.k(.1))

    def forward(self,node):
        self.p=node.site
        Q=node.s
        S=node.t
        D=node.d
        q=node.q
        for ch in range(C1):
            for i in range(node.m):
                for j in range(node.m):
                    dest=node.Y[i,j,ch]
                    self.emit(COPY,dest,node.ba[0,ch])
                    for u in range(Q):
                        for v in range(Q):
                            self.mac(dest,node.input[i+u,j+v],node.wa[u*Q+v,ch])
                    self.activate(dest,dest,node.sy[i,j,ch])
        for ch in range(C):
            for i in range(D):
                for j in range(D):
                    dest=node.X[ch,i,j]
                    self.emit(COPY,dest,node.bb[0,ch])
                    for u in range(S):
                        for v in range(S):
                            for r in range(C1):
                                self.mac(dest,node.Y[i+u,j+v,r],node.wb[(u*S+v)*C1+r,ch])
                    self.activate(dest,dest,node.dX[ch,i,j])
            for a in range(STRIDE):
                for j in range(D):
                    self.emit(SET,node.P[a,j],0)
                    for i in range(D):
                        if q[i,a]:
                            self.mac(node.P[a,j],node.X[ch,i,j],node.pool[i,a])
            for a in range(STRIDE):
                for b in range(STRIDE):
                    dest=node.r[ch,a,b]
                    self.emit(SET,dest,0)
                    for j in range(D):
                        if q[j,b]:
                            self.mac(dest,node.P[a,j],node.pool[j,b])
        for p,lo,W,dW,b,db,f,df,h in node.units:
            self.p=p
            for loc,src in zip(f,node.r.flat):
                self.emit(COPY,loc,src)
            for j,dest in enumerate(h):
                self.emit(COPY,dest,b[0,j])
                for i,x in enumerate(f):self.mac(dest,x,W[i,j])
                self.activate(dest,node.z[lo+j],node.slope[lo+j])
        self.p=node.site
        for j,dest in enumerate(node.out):
            self.emit(COPY,dest,node.b[0,j])
            for i,x in enumerate(node.z):self.mac(dest,x,node.w[i,j])
    def argmax(self):
        self.p=CENTER
        _,z,m,*_=self.tmp[self.p]
        self.emit(SET,self.pred,0)
        self.emit(COPY,m,self.out[0])
        for j in range(1,10):
            self.emit(GT,z,self.out[j],m)
            self.emit(SELECT,self.pred,z,self.k(j),self.pred)
            self.emit(SELECT,m,z,self.out[j],m)
    def backward(self,node):
        self.p=node.site
        _,z,m,total,*_=self.tmp[self.p]
        self.emit(COPY,m,node.out[0])
        for h in node.out[1:]:
            self.emit(GT,z,h,m)
            self.emit(SELECT,m,z,h,m)
        self.emit(SET,total,0)
        for dest,h in zip(node.err,node.out):
            self.emit(SUB,dest,h,m)
            self.emit(DIV,dest,dest,self.k(64))
            self.emit(ADD,dest,dest,self.k(1))
            self.emit(GT,z,dest,self.k(0))
            self.emit(SELECT,dest,z,dest,self.k(0))
            for _ in range(6):
                self.emit(MUL,dest,dest,dest)
            self.emit(ADD,total,total,dest)
        for j,dest in enumerate(node.err):
            self.emit(EQ,z,self.raw[196],self.k(j))
            self.emit(DIV,dest,dest,total)
            self.emit(SUB,dest,z,dest)
            self.emit(ADD,node.db[0,j],node.db[0,j],dest)
        for i,u in enumerate(node.z):
            h=node.dz[i]
            self.emit(SET,h,0)
            for j,err in enumerate(node.err):
                self.mac(node.dw[i,j],u,err)
                self.mac(h,node.w[i,j],err)
            self.emit(MUL,h,h,node.slope[i])
        for dest in node.dr.flat:self.emit(SET,dest,0)
        for p,lo,W,dW,b,db,f,df,h in node.units:
            self.p=p
            for j,x in enumerate(h):
                self.emit(COPY,x,node.dz[lo+j])
                self.emit(ADD,db[0,j],db[0,j],x)
            for i,dest in enumerate(df):
                self.emit(SET,dest,0)
                for j,x in enumerate(h):
                    self.mac(dW[i,j],f[i],x)
                    self.mac(dest,W[i,j],x)
            self.p=node.site
            for dest,x in zip(node.dr.flat,df):
                self.emit(ADD,dest,dest,x)

        q=node.q
        D=node.d
        S=node.t
        single=node.scratch[:S*S*C1+1]
        for loc in node.dy.flat:self.emit(SET,loc,0)
        for ch in range(C):
            for a in range(STRIDE):
                for j in range(D):
                    dest=node.P[a,j]
                    self.emit(SET,dest,0)
                    for b in range(STRIDE):
                        if q[j,b]:self.mac(dest,node.dr[ch,a,b],node.pool[j,b])
            for dest in single:self.emit(SET,dest,0)
            for i in range(D):
                for j in range(D):
                    dest=node.X[ch,i,j]
                    self.emit(SET,dest,0)
                    for a in range(STRIDE):
                        if q[i,a]:self.mac(dest,node.P[a,j],node.pool[i,a])
                    self.emit(MUL,dest,dest,node.dX[ch,i,j])
                    self.emit(ADD,single[-1],single[-1],dest)

                    for u in range(S):
                        for v in range(S):
                            for r in range(C1):
                                b=(u*S+v)*C1+r
                                self.mac(single[b],dest,node.Y[i+u,j+v,r])
                                self.mac(node.dy[i+u,j+v,r],dest,node.wb[b,ch])
            for dest,x in zip([*node.dbw[:,ch],node.dbb[0,ch]],single):
                self.emit(ADD,dest,dest,x)
        Q=node.s
        single=node.scratch[:Q*Q+1]
        for ch in range(C1):
            for dest in single:self.emit(SET,dest,0)
            for i in range(node.m):
                for j in range(node.m):
                    dest=node.dy[i,j,ch]
                    self.emit(MUL,dest,dest,node.sy[i,j,ch])
                    self.emit(ADD,single[-1],single[-1],dest)
                    for u in range(Q):
                        for v in range(Q):
                            self.mac(single[u*Q+v],dest,node.input[i+u,j+v])
            for dest,x in zip([*node.da[:,ch],node.dba[0,ch]],single):
                self.emit(ADD,dest,dest,x)
    def step(self):
        for p,w,m,v,g in self.learn:
            self.p=p
            a,b=self.tmp[p][:2]
            self.emit(DIV,g,g,self.k(BATCH))
            self.emit(MUL,m,m,self.k(.9))
            self.emit(MUL,a,g,self.k(.1))
            self.emit(ADD,m,m,a)
            self.emit(MUL,a,g,g)
            self.emit(DIV,a,a,v)
            self.emit(SUB,a,a,v)
            self.emit(MUL,a,a,self.k(.0025))
            self.emit(ADD,v,v,a)
            self.emit(ADD,b,v,self.k('eps'))
            self.emit(MUL,a,m,self.rate[p])
            self.emit(DIV,a,a,b)
            self.emit(ADD,w,w,a)
            self.emit(SET,g,0)
