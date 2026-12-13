"""D5. Denoising Ladder from Rasmus et al., SethTS, #129/#135/#139/#143
@spartanhaden and #140 @sjbaebae. Kernel ridge, RFM, FITC and geometry
from @islamborghini, @sigkillme0, Vincent & Bengio, @Mizar-107 #152/#153.
Tangent jitter @likelytobelaura. See README for lineage and modifications.
"""
import math
import torch as t
import torch.nn.functional as F
import triton,triton.language as a
C=a.constexpr
CACHE={}
def eye(n):
  return t.eye(n,device='cuda')
def chol(m):
  return t.linalg.cholesky_ex(m)[0]
def power(m):
  z=m.norm()
  b=eye(60);v=m/z
  for _ in range(10):
    h=1.5*eye(60)-.5*b@v
    b=h@b;v=v@h
  return (v+v.T)*(.5*z.sqrt())
@triton.jit
def rb(Z,N,R,M:C):
  i=a.program_id(0)*64+a.arange(0,64)
  j=a.program_id(1)*64+a.arange(0,64)
  k=a.arange(0,64)
  x=a.load(Z+i[:,None]*64+k,i[:,None]<M,0.)
  y=a.load(Z+j[:,None]*64+k,j[:,None]<M,0.)
  r=a.dot(x,a.trans(y))*.04+a.load(N+i,i<M,0.)[:,None]+a.load(N+j,j<M,0.)[None,:]
  a.store(R+i[:,None]*M+j,a.exp(r)+.1*(i[:,None]==j),(i[:,None]<M)&(j[None,:]<M))
def metric(m):
  return chol(.02*eye(60)+58.8*m/m.trace())

# Two RFM fits. The last PCG matrix also supplies gradient moments.
def teach(x,y,q,sets=(3072,10000),steps=(8,10),reg=.6,sz=1024,anc=192):
  z=t.cat((x,q))
  z=z*z.square().mean(1,True).clamp_min(1e-6).pow(-reg/2)
  V=eye(60)
  tgt=F.pad(F.one_hot(y,10).float(),(0,6))
  for step,(n,it) in enumerate(zip(sets,steps)):
    h=z[:n]@V
    ph=F.pad(h.half(),(0,4))
    b=-.02*ph.float().square().sum(1)
    R=t.empty(n,n,device=h.device,dtype=t.float16)
    rb[(triton.cdiv(n,64),)*2](ph,b,R,n)
    c=h[:anc]
    l=-.02*h.square().sum(1)
    K=t.addmm(l[:anc],h,c.T,alpha=.04).add_(l[:,None]).exp_()
    H=K[:anc]+.0001*eye(anc)
    inv=(.1+(1-K.max(1).values.square()/1.0001).clamp_min(0)).reciprocal()
    U=K*inv[:,None]
    P=t.linalg.solve_triangular(chol(H+K.T@U),U.T,upper=False)
    def pre(r):
      return t.addmm(r*inv[:,None],P.T,P@r,alpha=-1)
    r=tgt[:n].clone()
    d=pre(r);s=(r*d).sum(0).clamp_min(1e-20)
    w=t.zeros_like(r)
    for i in range(it):
      v=t.mm(R,d.half(),out_dtype=t.float32)
      j=s/(v*d).sum(0).clamp_min(1e-20)
      w+=d*j
      r-=v*j
      a=pre(r)
      u=(r*a).sum(0).clamp_min(1e-20)
      d=a+d*(u/s)
      s=u
    w=w[:,:10]
    if step==len(sets)-1:
      k=z[10000:]@V
      scores=flash(k,h,w)
    v=t.cat((w,(w[:,:,None]*h[:,None,:]).flatten(1)),1)
    a=t.mm(R[:sz],v.half(),out_dtype=t.float32)
    j=(a[:,10:].view(-1,10,60)-a[:,:10,None]*h[:sz,None]).reshape(-1,60)@V.T
    G=power(j.T@j)
    W=metric(G)
    if step<len(sets)-1:V=metric(G@power(G))
  return scores,z@W

def flash(x,h,w):
  q=x*.2
  k=h*.2
  n=k.square().sum(1,True)*-.5
  Q=F.pad(q,(0,4)).half()
  Q[:,60]=1.
  K=F.pad(t.cat([k,n],1),(0,3)).half()
  V=F.pad(w,(0,54)).half()
  v,r=t.ops.aten._scaled_dot_product_flash_attention(Q[None,None],K[None,None],V[None,None],scale=1.)[:2]
  return v[0,0,:,:10].float()*(r[0,0]-.5*q.square().sum(1))[:,None].exp()
def table(y,valid):
  keys=t.where(valid.bool(),y,10).int()
  order=keys.argsort()
  ct=F.one_hot(keys.long(),11).sum(0)[:10]
  j=t.arange(2176,device=y.device)
  ix=(ct.cumsum(0)-ct)[:,None]+j
  return t.where(j<ct[:,None],order[ix.clamp_max(19999)],20000)

# Use the nearest eight within the label bucket, in pairs.
def fast_tan(z,y):
  order=y.argsort()
  cnt=F.one_hot(y,10).sum(0)
  j=t.arange(1536,device='cuda')
  pos=(cnt.cumsum(0)-cnt)[:,None]+j
  ix=order[pos.clamp_max(9999)]
  v=z[ix].half()
  d=t.bmm(v,v.mT)-v.square().sum(2)[:,None,:]*.5
  valid=j<cnt[:,None]
  d.masked_fill_(~valid[:,None,:],-1e4)
  d.diagonal(dim1=1,dim2=2).fill_(-1e4)
  j=d.topk(8,2).indices
  near=ix.gather(1,j.flatten(1)).view(10,-1,8)
  rank=t.empty_like(y)
  rank[order]=t.arange(10000,device=y.device)
  own=rank-(cnt.cumsum(0)-cnt)[y]
  nb=near[y,own.clamp_max(1535)]
  h=z[nb]
  return .5*(h[:,::2]-.5*h[:,1::2]-.5*z[:,None]).mT
@triton.jit
def enc(X,P,R,A,H,D,Z,G,Buf,I,E, L:C,U:C,N:C,B:C,M:C,REV:C):
  # Channel-major. Independent normalization per block of B samples.
  i=a.program_id(0)
  k=i//N
  c=i%N
  j=k*B+a.arange(0,B)
  z=c*(L+U)+j
  lat=c*U+(j-L)
  b=a.load(P+c)
  if M:gamma=a.load(P+c+N)
  if not REV:
    x=a.load(X+z).to(a.float32)
    x=x-a.sum(x,0)/B
    r=a.rsqrt(a.sum(x*x,0)/B+1e-6)
    a.store(R+i,r)
    v=x*r
    a.store(D+z,v)
    h=v+a.load(E)*a.load(Buf+((a.load(I)+z)&4194303)).to(a.float32)
    a.store(H+lat,h,j>=L)
    y=h+b
    if M:y*=gamma
    else:y=a.maximum(y,0.)
    a.store(A+z,y)
  else:
    y=a.load(A+z).to(a.float32)
    g=a.load(X+z).to(a.float32)
    if M:
      a.store(G+(k*2+1)*N+c,a.sum(g*y/gamma,0))
      g*=gamma
    else:g=a.where(y>0,g,0.)
    a.store(G+(k*(1+M))*N+c,a.sum(g,0))
    g+=a.load(H+lat,j>=L,0.).to(a.float32)
    v=a.load(D+z).to(a.float32)
    gx=a.load(R+i)*(g-a.sum(g,0)/B-v*(a.sum(g*v,0)/B))
    a.store(Z+z,gx)
@triton.jit
def dec(X,L,P,Y,H,Z,R,D,V,N:C,U:C,B:C,K:C,REV:C):
  i=a.program_id(0)
  c=i%N
  k=i//N
  j=c*U+k*B+a.arange(0,B)
  l=a.load(L+j).to(a.float32)
  if not REV:
    x=a.load(X+j).to(a.float32)
    x=x-a.sum(x,0)/B
    r=a.rsqrt(a.sum(x*x,0)/B+1e-6)
    a.store(R+i,r)
    v=x*r
    a.store(Z+j,v)
  else:
    v=a.load(Z+j).to(a.float32)
  p=()
  for m in a.static_range(K):
    p=p+(a.load(P+m*N+c),)
  w=v*l
  x1=v*p[0]+l*p[2]+w*p[4]+p[6]
  x2=v*p[1]+l*p[3]+w*p[5]+p[7]
  j1=a.where(x1>0,1.,.1)
  j2=a.where(x2>0,1.,.1)
  y1=x1*j1
  y2=x2*j2
  if K==17:
    x3=y1*p[8]+y2*p[10]+p[12]
    x4=y1*p[9]+y2*p[11]+p[13]
    j3=a.where(x3>0,1.,.1)
    j4=a.where(x4>0,1.,.1)
    y3=x3*j3
    y4=x4*j4
  if not REV:
    if K==17:val=y3*p[14]+y4*p[15]+p[16]
    else:val=(y1-y2)*(1./1.1)
    a.store(Y+j,val)
  else:
    g=a.load(Y+j).to(a.float32)
    dp=D+k*N*K+c
    if K==17:
      h3=g*j3*p[14]
      h4=g*j4*p[15]
      h1=(h3*p[8]+h4*p[9])*j1
      h2=(h3*p[10]+h4*p[11])*j2
      tail=(y1*h3,y1*h4,y2*h3,y2*h4,h3,h4,g*y3,g*y4,g)
    else:
      h1=g*(1./1.1)*j1
      h2=g*(-1./1.1)*j2
      tail=()
    h=h1*p[4]+h2*p[5]
    a.store(H+j,h1*p[2]+h2*p[3]+h*v)
    gg=h1*p[0]+h2*p[1]+h*l
    a.store(V+j,(gg-a.sum(gg,0)/B-v*(a.sum(gg*v,0)/B))*a.load(R+i))
    grad=(h1*v,h2*v,h1*l,h2*l,h1*w,h2*w,h1,h2)+tail
    for m in a.static_range(K):
      a.store(dp+m*N,a.sum(grad[m],0))
@triton.jit
def io(I,P,T,X,Z,S,H,G,D,Ctr,L:C,U:C,REV:C,TW:C,TG:C,B:C=32):
  j=a.program_id(0)*B+a.arange(0,B)
  v=a.arange(0,16)
  label=a.load(I+j)
  b=v[None,:]*(L+U)+j[:,None]
  x=(j-L)[:,None]+v[None,:]*U
  y=a.load(T+label[:,None]*10+v[None,:],v[None,:]<10,0.).to(a.float32)
  if not REV:
    w=a.load(P+b).to(a.float32)
    w=a.where(v[None,:]<10,w,-1e6)
    m=a.max(w,1)
    f=a.exp(w-m[:,None])
    u=a.sum(f,1)
    p=f/u[:,None]
    loss=a.log(u)+m-a.sum(w*y,1)
    stamp=(a.load(Ctr).to(a.int64)*L+j+1)<<32
    key=stamp | loss.to(a.uint32,bitcast=True).to(a.int64)
    a.atomic_max(S+label,key,j<L,sem="relaxed")
    a.store(H+x,a.where(label[:,None]<10000,y,p+TG*a.load(X)*(y-p)),(j>=L)[:,None])
    a.store(Z+b,p)
  else:
    p=a.load(Z+b)
    dh=a.load(D+x,(j>=L)[:,None],0.).to(a.float32)
    g=a.where(j<L,1./L,a.where((label<10000)|(a.load(X)>0),TW/U,0.))
    a.store(G+b,(p-y)*g[:,None]+p*(dh-a.sum(dh*p,1)[:,None]))
@triton.jit
def prep(X,T,I,J,N,R,Y,W,U:C,L:C,TJ:C,S:C,B:C=32):
  j=a.program_id(0)*B+a.arange(0,B)
  v=a.arange(0,64)
  z=a.load(I+j)
  o=z[:,None]*64+v[None,:]
  x=a.load(X+o)
  if a.program_id(0)<L//B:
    for k in a.static_range(4):
      x+=TJ*a.load(J+j*4+k)[:,None]*a.load(T+o*4+k)
  else:
    a.store(W+v[None,:]*U+(j-L)[:,None],x)
  b=v[None,:]*(L+U)+j[:,None]
  a.store(Y+b,x+S*a.load(N+((a.load(R)+b)&4194303)).to(a.float32)*(v[None,:]<60))
@triton.jit
def adam(P,W,M,V,G,S,O:C,F:C,WD:C,A:C,B2:C,NAG:C,B:C=256):
  i=B*a.program_id(0)+a.arange(0,B)
  ok=i<F
  g=a.load(G+i,ok,0.).to(a.float32)
  m=A*a.load(M+i,ok,0.)+(1.-A)*g
  v=B2*a.load(V+i,ok,0.)+(1.-B2)*g*g
  lr=a.load(S)
  d=m+NAG*((1.-A)*(g-m))
  w=a.load(P+i,ok,0.)*(1.-lr*a.where(i<O,WD,0.))-lr*(d*a.load(S+4))/(a.sqrt(v*a.load(S+5))+1.e-8)
  a.store(P+i,w,ok)
  a.store(W+i,w,ok)
  a.store(M+i,m,ok)
  a.store(V+i,v,ok)

def sample(n,b,s,gen):
  x=t.rand((math.ceil(n*b/s),s),device='cuda',generator=gen).argsort(1).flatten()[:n*b]
  return x.view(n,b)
def capture(fn):
  side=t.cuda.Stream()
  side.wait_stream(t.cuda.current_stream())
  with t.cuda.stream(side):
    fn()
  t.cuda.current_stream().wait_stream(side)
  g=t.cuda.CUDAGraph()
  with t.cuda.graph(g):
    out=fn()
  return g,out
def gemm(a,b):
  return t.mm(a.half(),b.half(),out_dtype=t.float32)
def denom(v):
  return v/(v[:,0]-v[:,1]).abs().median().clamp_min(1e-8)

# One regularized Gram factor serves both nested neighbourhoods.
# The leading triangular solve on m rows is the prefix of the full solve.
def geom(z,y,ix,cls,k=48,reg=0.085):
  n=10000
  V=(z-z[:n].mean(0))
  V=F.normalize(V,dim=-1)
  h=V.half()
  # Class buckets contain up to 2,176 rows. Out-of-range buckets are padded.
  ix0=table(y[0],y[1])
  q=h[n+ix]
  bank=F.pad(h,(0,0,0,1))[ix0]
  score=(q@bank.flatten(0,1).T).view(len(ix),10,-1)
  score.masked_fill_((ix0==20000)[None],-3.)
  jj=score.gather(1,cls[:,:,None].expand(-1,-1,2176)).topk(k,2,sorted=True).indices
  rows=ix0[cls].gather(2,jj)
  rows=t.where(rows==20000,(ix+n)[:,None,None],rows)
  v=h[rows].view(-1,k,h.size(1))-q.repeat_interleave(3,0)[:,None]
  a=t.bmm(v,v.mT,out_dtype=t.float32)
  a.diagonal(dim1=1,dim2=2).add_(reg)
  l=t.linalg.cholesky_ex(a)[0]
  u=t.linalg.solve_triangular(l,t.ones_like(l[:,:,:1]),upper=False)
  sq=u.square()[:,:,0]
  def local(m):
    d=(sq[:,:m].sum(1).reciprocal()-reg/m).view(-1,3)
    return -denom(d.clamp_min(1e-8).log())
  return local(20), local(48)

# Each warp-sized group samples 32 rows from a rotating window of 512.
# The low word holds the last loss. Timestamped atomic max breaks ties.
@triton.jit
def subset(S,V,J,B,I):
  r=a.program_id(0)
  j=a.arange(0,512)
  k=(j+r*313+a.load(J)*851)%10000
  p=a.load(S+k*2)
  b=a.load(B+1)
  c=a.cumsum(p,0)
  y=c*(b/a.maximum(a.sum(p,0),1.e-6))+(1.-b)*((j+1.)/512.)
  u=r*32+a.arange(0,32)
  z=a.load(V+u)
  h=a.minimum(511,a.sum((y[None,:]<z[:,None]).to(a.int32),1))
  a.store(I+u,(h+r*313+a.load(J)*851)%10000)
class Ladder:
  def __init__(self):
    self.shape=shape=(64,512,512,256,16)
    self.steps=steps=220
    self.bl=bl=1024
    self.bu=bu=2048
    self.bs=self.ds=512
    self.tj,self.tw,self.tf=.5,.5,.5
    self.noise=noise=.25
    self.rec,self.wd=1150,.74
    self.b1=b1=.865
    self.b2=b2=.999
    self.nag=.8
    lr,tail,warm,importance=.021,.5,.08,.5
    L,U,J,K=bl,bu,steps,shape
    def f(*s,dtype=t.float32):return t.empty(*s,device='cuda',dtype=dtype)
    self.Z=f(20000,64);self.T=f(20000,10);self.TT=f(10000,64,4)
    self.loss=f(10000,dtype=t.long);self.j=f(1,dtype=t.long)
    self.iy=f(J,U,dtype=t.long);self.grid=f(J,L);self.va=f(J,L,4)
    self.cp=f(J,len(K),dtype=t.int32);self.buf=f(4194304,dtype=t.bfloat16)
    c=t.arange(J,device='cuda',dtype=t.float32)/J
    self.sched=t.stack((lr*((1-c)/tail).clamp_max(1)*((c+.01)/(warm+.01)).clamp_max(1),importance*((.9-c)/.3).clamp(0,1)*(c>=.1),noise*(1-c).clamp_min(.2).sqrt(),(c<.5).float(),1/(1-b1**(J*c+1)),1/(1-b2**(J*c+1))),1)
    m=len(K)-1
    self.m=m
    self.sh=list(zip(K,K[1:]))+list(zip(K[1:],K))+[(v,) for v in K[1:-1]]+[(2,K[-1])]+[(17,n) for i,n in enumerate(K)]
    self.sizes=[math.prod(x) for x in self.sh]
    self.o=sum(self.sizes[:2*m])
    self.w,self.mu,self.nu,self.g=(f(sum(self.sizes)) for _ in range(4))
    self.hm=f(len(self.w),dtype=t.bfloat16)
    self.side=t.cuda.Stream()
    self.E,self.D,self.B,self.P=self.un(self.w)
  def un(self,v):
    m=self.m
    vs=[z.view(sh) for z,sh in zip(v.split(self.sizes),self.sh)]
    return vs[:m],vs[m:2*m],vs[2*m:3*m],vs[3*m:]
  def reset(self,ss):
    z,T,s,Tg=ss
    self.Z.copy_(F.pad(z,(0,4)));self.T.copy_(T)
    self.TT.copy_(F.pad(Tg,(0,0,0,4)))
    gen=t.Generator(device='cuda').manual_seed(11)
    self.w.zero_();self.mu.zero_();self.nu.zero_()
    for a,b in zip(self.E,self.D):
      a.normal_(std=a.shape[0]**-.5,generator=gen);b.copy_(a.T*math.sqrt(a.shape[0]/a.shape[1]))
    self.B[-1][1].fill_(1.)
    for p in self.P:
      p.copy_(t.tensor([.1,-.1,.9,-.9,0,0,0,0,1,0,0,1,0,0,1/1.01,-1/1.01,0],device='cuda')[:len(p),None])
    for i,p in enumerate(self.P):
      a=.45 if i==self.m else .1
      p[:4].copy_(t.tensor([a,-a,1-a,a-1],device="cuda")[:,None])
    self.hm.copy_(self.w);self.j.zero_();self.loss.fill_(1065353216)
    m=self.steps//2
    self.iy[:m].copy_(sample(m,self.bu,20000,gen))
    hi=(-s.topk(2).values.diff()[:,0]).topk(2000,largest=False).indices+10000
    rows=t.cat((t.arange(20000,device='cuda'),hi))
    self.iy[m:].copy_(rows[sample(self.steps-m,self.bu,len(rows),gen)])
    self.buf.normal_(generator=gen)
    self.cp.random_(4194304,generator=gen)
    self.grid.uniform_(generator=gen)
    self.va.normal_(generator=gen)
  def step(self):
    W=self.shape;L=self.bl;U=self.bu;R=L+U;B=self.bs;Q=self.ds
    def bf(*s):return self.hm.new_empty(*s)
    def fl(*s):return self.w.new_empty(*s)
    def get(v):return v.index_select(0,self.j)[0]
    sched=get(self.sched)
    b=sched[1];ofs=get(self.cp)
    state=self.loss.view(t.float32)[::2]
    ix=self.iy.new_empty(L)
    subset[(L//32,)](state,get(self.grid),self.j,sched,ix)
    idx=t.cat((ix,get(self.iy)))
    x=bf(64,R);targets=fl(64,U)
    prep[(R//32,)](self.Z,self.TT,idx,get(self.va),self.buf,ofs[0],x,targets,U,L,self.tj,self.noise)
    E,D,_,_=self.un(self.hm)
    de,dd,db,dp=self.un(self.g)
    H=[];Y=[x];norm=[];rm=[]
    for i,w in enumerate(E):
      n=W[i+1];h=bf(n,U);d=bf(n,R);a=bf(n,R);r=fl(R//B,n)
      enc[(r.numel(),)](w.T@x,self.B[i],r,a,h,d,d,r,self.buf,ofs[i+1],sched[2],L,U,n,B,int(i+1==self.m),False,num_warps=2)
      Y.append(a);x=a;H.append(h);rm.append(r);norm.append(d)
    p=fl(16,R);top=bf(16,U)
    io[(R//32,)](idx,x,self.T,sched[3],p,self.loss,top,p,p,self.j,L,U,False,self.tw,self.tf)
    bottom=Y[0][:,L:].contiguous()
    td=[None]*len(W);v=[None]*len(W);sd=[None]*len(W)
    for i in reversed(range(len(W))):
      n=W[i];v[i]=bf(n,U);sd[i]=fl(U//Q,n)
      h=H[i-1] if i else bottom
      td[i]=bf(n,U)
      dec[(sd[i].numel(),)](top,h,self.P[i],td[i],h,v[i],sd[i],h,h,n,U,Q,len(self.P[i]),False,num_warps=2)
      if i:top=D[i-1].T@td[i]
    g=t.add(td[0],targets,alpha=-1)*(2*self.rec/(60*U))
    g[60:].zero_()
    lat=[]
    main=t.cuda.current_stream()
    hold=[]
    # The weight gradient and the propagated gradient can run concurrently.
    # Keep the operands live until the streams rejoin at the optimizer.
    def prod(x,d,mat):
      self.side.wait_stream(main)
      hold.append((x,d))
      with t.cuda.stream(self.side):
        t.mm(x,d.T,out_dtype=t.float32,out=mat)
    for i,n in enumerate(W):
      h=H[i-1] if i else bottom
      dl=bf(n,U);dz=bf(n,U)
      grad=fl(U//Q,len(self.P[i]),n)
      dec[(sd[i].numel(),)](dz,h,self.P[i],g,dl,v[i],sd[i],grad,dz,n,U,Q,len(self.P[i]),True,num_warps=2)
      if i:lat.append(dl)
      if i<self.m:
        prod(td[i+1],dz,dd[i])
        g=D[i]@dz
      t.sum(grad,0,out=dp[i])
    g=bf(16,R)
    io[(R//32,)](idx,x,self.T,sched[3],p,self.loss,top,g,dz,self.j,L,U,True,self.tw,self.tf)
    for i in range(self.m-1,-1,-1):
      n=W[i+1];d=bf(n,R);grad=fl(R//B,*self.B[i].shape)
      enc[(rm[i].numel(),)](g,self.B[i],rm[i],Y[i+1],lat[i],norm[i],d,grad,self.buf,ofs[i+1],sched[2],L,U,n,B,int(i+1==self.m),True,num_warps=2)
      prod(Y[i],d,de[i])
      if i:g=E[i]@d
      t.sum(grad,0,out=db[i])
    main.wait_stream(self.side)
    adam[(triton.cdiv(len(self.w),256),)](self.w,self.hm,self.mu,self.nu,self.g,sched,self.o,len(self.w),self.wd,self.b1,self.b2,self.nag)
    self.j.add_(1)

  def cmb(self,v,l,p):
    h=lambda x:F.leaky_relu(x,.1)
    w=v*l
    a=h(v*p[0]+l*p[2]+w*p[4]+p[6])
    b=h(v*p[1]+l*p[3]+w*p[5]+p[7])
    return p[14]*h(a*p[8]+b*p[10]+p[12])+p[15]*h(a*p[9]+b*p[11]+p[13])+p[16]
  def read(self):
    n=10000
    def norm(x):
      v,m=t.var_mean(x[:n],dim=0,unbiased=False)
      return (x-m)*t.rsqrt(v+1e-6),m,t.rsqrt(v+1e-6)
    raw=[self.Z];h=self.Z
    for i,w in enumerate(self.E):
      r=norm(gemm(h,w))[0]
      raw.append(r)
      if i+1<self.m:h=(r+self.B[i]).relu()
      else:p=((r+self.B[-1][0])*self.B[-1][1])[:,:10].softmax(1)
    b=.8*p[n:]+.2*self.T[n:]
    ix=(-b.topk(2).values.diff()[:,0]).topk(640,largest=False).indices
    cls=b[ix].topk(3).indices
    u=t.cat((F.pad(p[:n],(0,6)),F.one_hot(cls.flatten(),16).float()))
    idx=(ix+n).repeat_interleave(3)
    for i in range(self.m,-1,-1):
      if i<self.m:u=gemm(u,self.D[i])
      v=norm(u)[0]
      u=self.cmb(v,t.cat((raw[i][:n],raw[i][idx])),self.P[i])
    dl=u[n:,:60].view(-1,3,60)
    x=self.Z[n+ix,None,:60]
    dot=denom((dl*x).sum(-1));res=denom((dl-x).square().sum(-1))
    recon=.5*(dot-res)
    def mix(v,alpha=.5):
      pred=b.clone();pred[ix]*=1-alpha
      pred[ix[:,None],cls]+=alpha*v.softmax(1)
      return pred
    prior=mix(recon)
    lab=t.cat((self.T[:n].argmax(1),prior.argmax(1)))
    ok=t.cat((t.ones(n,device='cuda'),-prior.topk(2).values.diff()[:,0]>.55))
    a,big=geom(raw[0],(lab,ok),ix,cls)
    h,deep=geom(raw[-2],(lab,ok),ix,cls)
    small=(a+h)*.5
    large=(big+deep)*.5
    prior_score=.5*(large+small)
    conf=(dl-dl.mean(1,True)).square().sum(-1).sqrt().mean(1,True)
    r=(conf/conf.median().clamp_min(1e-7)).clamp(.3,3.)
    return mix(recon+prior_score*r,.75).argmax(1)

# Replayable graphs and storage only. Every call replaces the release,
# refits the teacher and resets weights, moments, noise and row sampling.
def metric_d5(train_x,train_y,test_x):
  t.backends.cuda.matmul.allow_tf32=False
  t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
  args=train_x,train_y,test_x
  key=train_x.device
  if key not in CACHE:
    t.backends.cuda.preferred_linalg_library('cusolver')
    x,y,q=buffers=[u.clone() for u in args]
    def prepare():
      s,z=teach(x,y,q)
      z=z*(.6/z[:10000].std())
      labels=t.cat((F.one_hot(y,10),(s/.10).softmax(1)))
      return z,labels,s,fast_tan(z[:10000],y)
    pg,data=capture(prepare)
    model=Ladder()
    model.reset(data)
    def group():
      for i in range(5):model.step()
    train,_=capture(group)
    # Make one full fit before warming the readout.
    model.reset(data)
    for _ in range(model.steps//5):train.replay()
    read,out=capture(model.read)
    CACHE[key]=buffers,model,data,pg,train,read,out
  buffers,model,data,pg,train,read,out=CACHE[key]
  for u,v in zip(buffers,args):u.copy_(v)
  pg.replay()
  model.reset(data)
  for _ in range(model.steps//5):train.replay()
  read.replay()
  return out.clone()
