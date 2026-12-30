"""Static v4 generator for OrbitNet, a compact single-convolution learner.
A program is a collection of straight-line fragments plus a fixed schedule.
All address choices are fixed by shapes, seeds and image positions.
"""
import math
import numpy as np

SET,COPY,ADD,SUB,MUL,DIV,GT,EQ,SELECT,RECV,SEND=range(11)
OPS=['set','copy','add','sub','mul','div','cmp.gt','cmp.eq','select','recv','send']
ARITY=[0,1,2,2,2,2,2,2,3,0,1]
CENTER=124
BANKS=[123,125,374]
CPU=[CENTER]+BANKS
SEED=44
C=16
S=4
H=24
STRIDE=4
D=10-S
V=C*STRIDE*STRIDE
EPOCHS=24
BATCH=50
RATE=.011
RES=1<<23
WARP_COUNT=192
MOM=.9
SHEAR=.125
SHIFT=.28

def fixed(x):
    a=int(round(float(x)*RES))
    if not -(1<<24)<a<(1<<24):
        raise ValueError('expected |set| < 2^24')
    return a

def schedule(count):
    if count%BATCH:raise ValueError('count must contain full batches')
    rng=np.random.Generator(np.random.PCG64(44001))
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

def warps():
    rng=np.random.Generator(np.random.PCG64(44002))
    for _ in range(WARP_COUNT):
        a,b,c,d,e,f=rng.uniform(-1,1,6)*np.array([SHEAR,SHEAR,SHIFT,SHEAR,SHEAR,SHIFT])
        table=[]
        for i in range(-4,5):
            for j in range(-4,5):
                x=min(8,max(0,4+i+a*i+b*j+c))
                y=min(8,max(0,4+j+d*j+e*i+f))
                x0=min(7,int(x));y0=min(7,int(y))
                h=x-x0;w=y-y0
                at=x0*9+y0
                t=[round(z*65536) for z in ((1-h)*(1-w),(1-h)*w,h*(1-w))]
                t.append(65536-sum(t))
                # Keep all interpolation coefficients nonnegative after rounding.
                if t[-1]<0:
                    t[int(np.argmax(t))]+=t[-1]
                    t[-1]=0
                table.append([(at+offset,k) for offset,k in zip((0,1,9,10),t) if k])
        yield table

def pooling():
    x=np.arange(D)[:,None]
    g=np.maximum(0.,1-np.abs(x-np.linspace(0,D-1,STRIDE))*.5)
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
        self.raw=self.reserve(CENTER,82)
        self.input=self.reserve(CENTER,9,9)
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
            for value in (.08,.9,.1,.0025):
                a=self.reserve(p,1)[0]
                self.const[p,value]=a
                self.literal(a,value)
            a=self.reserve(p,1)[0]
            self.const[p,'eps']=a
            self.emit(SET,a,1000000)
            self.emit(DIV,a,self.k(1),a)
        self.p=CENTER
        for i in (*range(2,10),64,65536):
            a=self.reserve(CENTER,1)[0]
            self.const[CENTER,i]=a
            self.emit(SET,a,i)
        self.pool=self.reserve(CENTER,D,STRIDE)
        for loc,v in zip(self.pool.flat,pooling().flat):
            self.literal(loc,v)
        self.X=self.reserve(CENTER,C,D,D)
        self.dX=self.reserve(CENTER,C,D,D)
        self.r=self.reserve(CENTER,C,STRIDE,STRIDE)
        self.dr=self.reserve(CENTER,C,STRIDE,STRIDE)
        self.P=self.reserve(CENTER,STRIDE,D)
        self.z=self.reserve(CENTER,H)
        self.slope=self.reserve(CENTER,H)
        self.dz=self.reserve(CENTER,H)
        self.out=self.reserve(CENTER,10)
        self.err=self.reserve(CENTER,10)
        self.ws,self.ds=self.param(CENTER,S*S,C,weight=.7)
        self.bs,self.dbs=self.param(CENTER,1,C,weight=0.)
        self.units=[]
        for i,p in enumerate(BANKS):
            u=H//len(BANKS)
            lo=i*u
            W,dW=self.param(p,V,u)
            b,db=self.param(p,1,u,weight=0.)
            self.units.append((p,lo,W,dW,b,db,self.reserve(p,V),self.reserve(p,V),self.reserve(p,u)))
        self.w,self.dw=self.param(CENTER,H,10)
        self.b,self.db=self.param(CENTER,1,10,weight=0.)
        self.finish('init')
        self.p=CENTER
        for i,a in enumerate(self.input.flat):self.emit(SUB,a,self.raw[i],self.k(.1))
        self.finish('clean')
        for i,w in enumerate(warps(),1):
            self.interpolate(w)
            self.finish('warp'+str(i))
        self.forward()
        self.finish('forward')
        self.backward()
        self.finish('backward')
        self.step()
        self.finish('step')
        self.argmax()
        self.finish('argmax')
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
    def param(self,p,i,j,weight=1.):
        self.p=p
        W=self.reserve(p,i,j);M=self.reserve(p,i,j);R=self.reserve(p,i,j);A=self.reserve(p,i,j)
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
        self.emit(SELECT,s,w,self.k(1),self.k(.08))
        self.emit(MUL,a,z,s)
    def interpolate(self,table):
        w=self.tmp[self.p][1]
        for d,row in zip(self.input.flat,table):
            self.emit(SET,d,0)
            for idx,k in row:
                self.emit(SET,w,k)
                self.mac(d,w,self.raw[idx])
            self.emit(DIV,d,d,self.k(65536))
            self.emit(SUB,d,d,self.k(.1))
    def forward(self):
        self.p=CENTER
        q=pooling()
        for ch in range(C):
            for i in range(D):
                for j in range(D):
                    dest=self.X[ch,i,j]
                    self.emit(COPY,dest,self.bs[0,ch])
                    for u in range(S):
                        for v in range(S):
                            self.mac(dest,self.input[i+u,j+v],self.ws[u*S+v,ch])
                    self.activate(dest,dest,self.dX[ch,i,j])
            for a in range(STRIDE):
                for j in range(D):
                    self.emit(SET,self.P[a,j],0)
                    for i in range(D):
                        if q[i,a]:
                            self.mac(self.P[a,j],self.X[ch,i,j],self.pool[i,a])
            for a in range(STRIDE):
                for b in range(STRIDE):
                    dest=self.r[ch,a,b]
                    self.emit(SET,dest,0)
                    for j in range(D):
                        if q[j,b]:
                            self.mac(dest,self.P[a,j],self.pool[j,b])
        for p,lo,W,dW,b,db,f,df,h in self.units:
            self.p=p
            for loc,src in zip(f,self.r.flat):
                self.emit(COPY,loc,src)
            for j,dest in enumerate(h):
                self.emit(COPY,dest,b[0,j])
                for i,x in enumerate(f):self.mac(dest,x,W[i,j])
                self.activate(dest,self.z[lo+j],self.slope[lo+j])
        self.p=CENTER
        for j,dest in enumerate(self.out):
            self.emit(COPY,dest,self.b[0,j])
            for i,x in enumerate(self.z):self.mac(dest,x,self.w[i,j])
    def argmax(self):
        self.p=CENTER
        _,z,m,*_=self.tmp[self.p]
        self.emit(SET,self.pred,0)
        self.emit(COPY,m,self.out[0])
        for j in range(1,10):
            self.emit(GT,z,self.out[j],m)
            self.emit(SELECT,self.pred,z,self.k(j),self.pred)
            self.emit(SELECT,m,z,self.out[j],m)
    def backward(self):
        self.p=CENTER
        _,z,m,total,*_=self.tmp[self.p]
        self.emit(COPY,m,self.out[0])
        for h in self.out[1:]:
            self.emit(GT,z,h,m)
            self.emit(SELECT,m,z,h,m)
        self.emit(SET,total,0)
        for dest,h in zip(self.err,self.out):
            self.emit(SUB,dest,h,m)
            self.emit(DIV,dest,dest,self.k(64))
            self.emit(ADD,dest,dest,self.k(1))
            self.emit(GT,z,dest,self.k(0))
            self.emit(SELECT,dest,z,dest,self.k(0))
            for _ in range(6):
                self.emit(MUL,dest,dest,dest)
            self.emit(ADD,total,total,dest)
        for j,dest in enumerate(self.err):
            self.emit(EQ,z,self.raw[81],self.k(j))
            self.emit(DIV,dest,dest,total)
            self.emit(SUB,dest,z,dest)
            self.emit(ADD,self.db[0,j],self.db[0,j],dest)
        for i,u in enumerate(self.z):
            h=self.dz[i]
            self.emit(SET,h,0)
            for j,err in enumerate(self.err):
                self.mac(self.dw[i,j],u,err)
                self.mac(h,self.w[i,j],err)
            self.emit(MUL,h,h,self.slope[i])
        for dest in self.dr.flat:self.emit(SET,dest,0)
        for p,lo,W,dW,b,db,f,df,h in self.units:
            self.p=p
            for j,x in enumerate(h):
                self.emit(COPY,x,self.dz[lo+j])
                self.emit(ADD,db[0,j],db[0,j],x)
            for i,dest in enumerate(df):
                self.emit(SET,dest,0)
                for j,x in enumerate(h):
                    self.mac(dW[i,j],f[i],x)
                    self.mac(dest,W[i,j],x)
            self.p=CENTER
            for dest,x in zip(self.dr.flat,df):
                self.emit(ADD,dest,dest,x)
        q=pooling()
        single=self.reserve(CENTER,S*S+1)
        for ch in range(C):
            for a in range(STRIDE):
                for j in range(D):
                    dest=self.P[a,j]
                    self.emit(SET,dest,0)
                    for b in range(STRIDE):
                        if q[j,b]:self.mac(dest,self.dr[ch,a,b],self.pool[j,b])
            for dest in single:self.emit(SET,dest,0)
            for i in range(D):
                for j in range(D):
                    dest=self.X[ch,i,j]
                    self.emit(SET,dest,0)
                    for a in range(STRIDE):
                        if q[i,a]:self.mac(dest,self.P[a,j],self.pool[i,a])
                    self.emit(MUL,dest,dest,self.dX[ch,i,j])
                    self.emit(ADD,single[-1],single[-1],dest)
                    for u in range(S):
                        for v in range(S):
                            self.mac(single[u*S+v],dest,self.input[i+u,j+v])
            for dest,x in zip([*self.ds[:,ch],self.dbs[0,ch]],single):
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
