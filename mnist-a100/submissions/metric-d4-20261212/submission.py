"""D4 gradient metric and tangent students, derived from @spartanhaden #142.
#140 @sjbaebae split-K training, #138 Fisher hybrid, @sigkillme0 #125,
@islamborghini kernel PCG, @likelytobelaura tangent jitter, modded-nanogpt zero head,
Vincent & Bengio HKNN, @Mizar-107 #152/#153 Woodbury and tensor-core hull ideas.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import math
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
M,W,STEPS,BL,BU,LR,DECAY=2,128,130,1536,512,.028,.3
B1,B2,TW,TJ,CHUNK=.8,.88,.3,1.2,10
NT,DIN,DOUT,BF=4,64,16,torch.bfloat16
F32=torch.float32
KPC,NHARD,GAMMA,RIDGE,JIT,PSTEPS=16,3296,.02,.1,.0001,5
SHR,QT,QROWS,LDA_S,NS_ITERS=.7,.15,1024,3,4
STATE={}
def chol(a):
 return torch.linalg.cholesky_ex(a)[0] if a.ndim==3 or len(a)>64 else torch.linalg.cholesky_ex(torch.stack([a,a]))[0][0]
def eye(n, s=1.):
 return torch.eye(n, device="cuda") * s
def sqrtm(a):
 c = a.norm()
 n = len(a)
 x = torch.zeros(2 * n, 2 * n, device=a.device)
 x[:n, n:] = a / c
 x[n:, :n] = eye(n)
 for _ in range(NS_ITERS):
  x = x @ torch.addmm(eye(2 * n, 1.5), x, x, alpha=-0.5)
 return x[:n, n:] * c.sqrt()
def lda(raw, y1h, cnt):
 n, d = raw.shape
 A = (y1h.T @ raw).mul_((cnt * n).rsqrt()[:, None]).T
 C = 1 - 1 / n + 1e-3
 H = torch.addmm(eye(10), A.T, A, alpha=-1 / C)
 B = torch.addmm(eye(d, 1 / C), A, torch.cholesky_solve(A.T, chol(H)), alpha=LDA_S / C ** 2)
 return B.mul_(d / B.trace())
def qda_fisher(x, y1h, cnt, Bm):
 n, d = x.shape
 Nm = torch.cholesky_solve(eye(d),chol(torch.add(eye(d, 0.5), Bm, alpha=0.5)))
 xa = torch.cat([x, torch.ones_like(x[:, :1])], 1)
 S = (xa.T @ (y1h[:, :, None] * x[:, None, :]).view(n, 10 * d)).view(d + 1, 10, d)
 rc = 1.0 / cnt
 mu = S[d] * rc[:, None]
 sig = torch.baddbmm(S[:d].transpose(0, 1) * rc[:, None, None], mu[:, :, None], mu[:, None, :], beta=SHR, alpha=-SHR)
 L = chol(sig.add_(Nm, alpha=1 - SHR))
 Linv = torch.linalg.solve_triangular(L,eye(d).expand(10,d,d),upper=False)
 Pc = Linv.mT@Linv
 Dl = x[:QROWS][None] - mu[:, None]
 J = torch.bmm(Dl, Pc)
 lg = (Dl * J).sum(2).add_(L.diagonal(dim1=1, dim2=2).log().sum(1)[:, None], alpha=2.0).mul_(-0.5 * QT)
 p = torch.softmax(lg.T, 1)
 G = J.transpose(0, 1)
 K = torch.bmm(p[:, None, :], G).squeeze(1)
 diff = torch.bmm((y1h[:QROWS] - p)[:, None, :], G).squeeze(1)
 return torch.addmm((J * p.T[:, :, None]).view(-1, d).T @ J.view(-1, d), K.T, K, alpha=-1), diff
def natstep(B, E, Fi, V):
 K = Fi @ V
 L0 = E @ K
 N = B @ V
 L1 = N @ (V.T @ K)
 Ld = torch.addcmul(L0, (N * L0).sum() / (N * L1).sum(), L1, value=-1)
 Nn = torch.addcmul(V, (V.square().sum() / Ld.square().sum()).sqrt(), Ld, value=-.2)
 return Nn.mul_(((V * N).sum() / (Nn * (B @ Nn)).sum()).sqrt())
def features(xx, n, T):
 A = xx @ T
 Q = A.norm(dim=1, keepdim=True).clamp_min(1e-6)
 Pm = Q[:n].square().mean()
 lq = (Q / Pm.sqrt()).log()
 s = Pm.sqrt() * (1 + 0.25 * lq[:n].square().mean()).rsqrt()
 return torch.cat([A * (s / Q), lq * (0.5 * s)], 1)

# Trace-normalized metric with a small isotropic component.
def rep(U):
 return chol(torch.addcmul(eye(60,.02),U,58.8/U.trace()))
def embed(tx,ty,q):
 raw=torch.cat([tx,q])
 xx=raw*raw.square().mean(1,True).clamp_min(1e-8).pow(-.3)
 x=xx[:10000]
 hot=F.one_hot(ty,10).float()
 cnt=hot.sum(0).clamp_min(1)
 B=lda(tx,hot,cnt)
 G,dif=qda_fisher(x,hot,cnt,B)
 S=sqrtm(G)
 H=S@sqrtm(S)
 U=torch.addcmul(.196*B+.02*eye(60),H,47/H.trace())
 Fi=torch.cholesky_solve(eye(60),chol(G+eye(60)*(.1*G.trace()/60)))
 W=natstep(x.T@x,x[:QROWS].T@dif,Fi,chol(U))
 return xx,W,features(xx,10000,W)

# Keep difficult rows and one weighted centroid per remaining cell (#125, #142).
def compress(z, lab):
 n, d = z.shape
 m = 10 * KPC
 oh = F.one_hot(lab, 10).T.float()
 rank = (oh.cumsum(1) * oh).sum(0).long() - 1
 seed = torch.zeros(m + 1, dtype=torch.long, device=z.device)
 seed.scatter_(0, torch.where(rank < KPC, lab * KPC + rank, m), torch.arange(n, device=z.device))
 zh = z.half()
 zhl = torch.cat([zh, (z - zh.float()).half(), torch.ones_like(zh[:, :1])], 1)
 own = lab[:, None, None].expand(n, 1, KPC)
 ar = torch.arange(m, device=z.device)
 base = lab * KPC
 def scores(C):
  return torch.addmm(C.square().sum(1), zh, C.half().T, beta=-0.5, out_dtype=F32).view(n, 10, KPC)
 def centres(oh, C):
  s = torch.mm(oh.T, zhl, out_dtype=F32)
  cnt = s[:, 2 * d:]
  return torch.where(cnt > 0, (s[:, :d] + s[:, d:2 * d]) / cnt.clamp_min(1), C), cnt[:, 0]
 C = z[seed[:m]]
 a = scores(C).gather(1, own).squeeze(1).argmax(1).add_(base)
 C = centres((a[:, None] == ar).half(), C)[0]
 S = scores(C)
 jo, ja = S.gather(1, own).squeeze(1).max(1)
 oth = S.masked_fill(F.one_hot(lab, 10).bool()[:, :, None], float("-inf")).amax((1, 2))
 marg = (jo - oth) / (z.square().sum(1) - jo - oth).clamp_min(1e-6)
 hard = marg.argsort()[:NHARD]
 Q, cnt = centres((ja.add_(base)[:, None] == ar).half().index_fill_(0, hard, 0.0), C)
 w = torch.cat([torch.ones_like(hard, dtype=F32), cnt])
 return torch.cat([z[hard], Q]), torch.cat([lab[hard], ar // KPC]), w, C
def flash_scores(zq, zk, val):
 q, k = (zq * math.sqrt(2 * GAMMA)).half(), (zk * math.sqrt(2 * GAMMA)).half()
 qn = q.float().square().sum(1) * 0.5
 kn = k.float().square().sum(1, keepdim=True) * -0.5
 sv = val.abs().amax(0, keepdim=True)
 hd = -(-(q.shape[1] + 2) // 8) * 8
 q, k, v = (F.pad(t, (0, hd - t.shape[1]))[None, None] for t in (
  torch.cat([q, torch.ones_like(q[:, :2])], 1), torch.cat([k, kn.half(), (kn - kn.half().float()).half()], 1),
  (val * (256 / sv)).half()))
 o, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, scale=1.0)[:2]
 return o[0, 0, :, :10] * (lse[0, 0] - qn).exp_()[:, None] * (sv / 256)
def pcg_t(mvt, prect, t):
 D = t.new_empty(PSTEPS + 1, *t.shape)
 G = t.new_empty(PSTEPS + 1, len(t), 1)
 r = t.clone()
 z = prect(r)
 rho = torch.bmm(r[:, None, :], z[:, :, None])[:, 0]
 d = torch.div(z, rho, out=D[0])
 for k in range(PSTEPS):
  ap = mvt(d)
  g = torch.bmm(d[:, None, :], ap[:, :, None], out=G[k][:, :, None])[:, 0]
  r.addcdiv_(ap, g, value=-1)
  z = prect(r)
  rn = torch.bmm(r[:, None, :], z[:, :, None])[:, 0]
  d = torch.addcdiv(d, z, rn, out=D[k + 1])
  if k == PSTEPS - 1:
   torch.mul(g, rho / rn, out=G[PSTEPS])
  rho = rn
 return (D / G).sum(0)

# M = NHARD + 10*KPC is divisible by 64. Tile the symmetric weighted RBF
# into FP16 once. The same tiles feed PCG and the gradient estimate.
@triton.jit
def kernel(Z,N,R,M:tl.constexpr):
 i=64*tl.program_id(0)+tl.arange(0,64)
 j=64*tl.program_id(1)+tl.arange(0,64)
 k=tl.arange(0,64)
 a=tl.load(Z+i[:,None]*64+k)
 b=tl.load(Z+j[:,None]*64+k)
 g=tl.dot(a,tl.trans(b))*.04+tl.load(N+i)[:,None]+tl.load(N+j)[None,:]
 tl.store(R+i[:,None]*M+j,tl.exp(g)+.1*(i[:,None]==j))

def teacher(tx,y,q):
 torch.backends.cuda.matmul.allow_tf32=True
 try:
  xx,W,z=embed(tx,y,q)
 finally:
  torch.backends.cuda.matmul.allow_tf32=False
 pts,lab,w,C=compress(z[:10000],y)
 sw=w.sqrt()
 ph=F.pad(pts.half(),(0,3))
 cn=C.square().sum(1)
 D=torch.addmm(cn,C,C.T,alpha=-2)
 D.add_(cn[:,None]).mul_(-GAMMA).exp_()
 D.diagonal().add_(JIT)
 K=torch.addmm(cn,pts,C.T,alpha=-2)
 K.add_(pts.square().sum(1,True)).mul_(-GAMMA).exp_()
 inv=(RIDGE+w*(1-K.amax(1).square()/(1+JIT)).clamp_min_(0)).reciprocal()
 K.mul_(sw[:,None])
 DK=K*inv[:,None]
 P=torch.linalg.solve_triangular(chol(torch.addmm(D,K.T,DK)),DK.T,upper=False)
 nrm=.5*w.clamp_min(1e-30).log()-GAMMA*ph.float().square().sum(1)
 R=torch.empty((len(pts),len(pts)),dtype=torch.float16,device=y.device)
 kernel[(len(pts)//64,len(pts)//64)](ph,nrm,R,len(pts))
 def pre(a):return torch.addmm(a*inv,a@P.T,P,alpha=-1)
 t=(lab==torch.arange(10,device=y.device)[:,None])*sw
 a=pcg_t(lambda v:torch.mm(v.half(),R,out_dtype=F32),pre,t).mul_(sw).T
 pred=flash_scores(z[10000:],pts,a)
 # Rows at the front have unit weight. Cancel the column weight. The
 # added diagonal vanishes in the displacement moment (z_j - z_i).
 u=pts[:2048]
 k=R[:2048]
 a=a/sw.clamp_min(1)[:,None]
 b=torch.cat([a,(a[:,:,None]*pts[:,None,:60]).flatten(1)],1)
 j=torch.mm(k,b.half(),out_dtype=F32)
 g=(j[:,10:].view(-1,10,60)-j[:,:10,None]*u[:,None,:60]).reshape(-1,60)@W.T
 G=g.T@g
 V=rep(G)
 return (xx,W,G),pred,F.pad(F.normalize(xx@W)*7.746,(0,4)),F.pad(F.normalize(xx@V)*7.746,(0,4))

# Sort class rows, reserve a sentinel for padding.
def table(y,valid):
 keys=torch.where(valid.bool(),y,10).to(torch.int32)
 order=keys.argsort()
 ct=F.one_hot(keys.long(),11).sum(0)[:10]
 j=torch.arange(2176,device=y.device)
 ix=(ct.cumsum(0)-ct)[:,None]+j
 return torch.where(j<ct[:,None],order[ix.clamp_max(19999)],20000)
@triton.jit
def _nearest(S,I,O,B:tl.constexpr):
 r=tl.program_id(0)
 j=tl.arange(0,4096)
 i=tl.load(I+r)
 a=tl.load(S+r*B+j,j<B,-1000.).to(tl.float32)
 key=tl.where((j!=r%B)&(j<B),((a+64).to(tl.float16).to(tl.int16,bitcast=True).to(tl.int32)<<12)+j,0)
 key=tl.where(a==0,0,key)
 h=tl.max(tl.reshape(key,(256,16)),1)
 ix=tl.topk(h,8)&4095
 v=tl.load(I+(r//B)*B+ix)
 tl.store(O+i*8+tl.arange(0,8),tl.where(v<20000,v,i),i<20000)

def near(z,y):
 i=table(y,torch.ones_like(y))
 a=F.pad(z,(0,0,0,1))[i].half()
 s=torch.bmm(a,a.mT)
 out=torch.arange(20000,device=y.device)[:,None].expand(-1,8).clone()
 _nearest[(21760,)](s,i,out,2176,num_warps=4)
 return out
def tangents(z,nb):
 return (z[nb[:,::2]]-.45*z[nb[:,1::2]]-.55*z[:,None])*.5

# Affine local fit on low-margin queries. Last Cholesky pivot squared
# is 1/(1/k + d), where d is the centered, regularized local distance.
def fix(s,z,y,mul=1.35,top=512):
 val,cl=s.topk(3,1)
 margin=val[:,0]-val[:,1]
 ix=margin.topk(top,largest=False).indices
 cls=cl[ix]
 ok=torch.cat([torch.ones_like(y),margin>.19]).index_fill_(0,ix+10000,0)
 i=table(torch.cat([y,cl[:,0]]),ok)
 q=z[ix+10000]
 h=F.pad(z,(0,0,0,1))[i].half()
 dots=torch.mm(q.half(),h.flatten(0,1).T).view(len(q),10,-1)
 dots.masked_fill_((i==20000)[None],-1e3)
 j=dots.gather(1,cls[:,:,None].expand(-1,-1,2176)).topk(64,2,sorted=False).indices
 rows=i[cls].gather(2,j)
 rows=torch.where(rows==20000,(ix+10000)[:,None,None],rows)
 a=(z[rows].half()-q[:,None,None].half()).view(-1,64,64)
 a[:,:,63]=1
 g=torch.bmm(a.mT,a,out_dtype=F32)
 g.diagonal(dim1=1,dim2=2)[:,:63].add_(4)
 d=(chol(g)[:,63,63].square().reciprocal()-1/64).clamp_min_(1e-8).log().view(-1,3)
 return s.index_add(0,ix,torch.zeros_like(s[ix]).scatter_(1,cls,mul*(d.mean(1,True)-d)))

@triton.jit
def _bf(x):
 return x.to(tl.bfloat16).to(tl.float32)
@triton.jit(do_not_specialize=['z'])
def k_rows(Z, TT, U, N, TG, HW, H0, H1, H2, G1, G2, G3, n, nq, z, M: tl.constexpr, R: tl.constexpr,
  BL: tl.constexpr, W: tl.constexpr, TW: tl.constexpr, TJ: tl.constexpr, K: tl.constexpr = 64,
  E: tl.constexpr = 16):
 m = tl.program_id(1)
 o = m * R + tl.program_id(0) * 16 + tl.arange(0, 16)
 c, w, d = tl.arange(0, K), tl.arange(0, W), tl.arange(0, E)
 oc, ow, od = o[:, None] * W + c, o[:, None] * W + w, o[:, None] * E + d
 r = o % R
 lab = r < BL
 q = m * 4 + tl.where(lab, 0, 2)
 s = tl.where(lab, n, nq)
 a = (tl.load(U + q) * (n // 2)).to(tl.int32) * 2 + 1
 a = tl.where(a % 5 == 0, a + 2, a)
 i = (a * (z * tl.where(lab, BL, R - BL) + tl.where(lab, r, r - BL)) + (tl.load(U + q + 1) * s).to(tl.int32)) % s + tl.where(lab, 0, n)
 x = tl.load(Z + i[:, None] * K + c).to(tl.float32)
 for k in tl.range(4, loop_unroll_factor=1):
  x += TJ * tl.load(N + o * 4 + k)[:, None] * tl.load(TT + i[:, None] * 256 + k * K + c).to(tl.float32)
 h0 = x.to(tl.bfloat16)
 tl.store(H0 + o[:, None] * K + c, h0)
 W1 = HW + m * K * W + c[:, None] * W
 W2 = HW + M * K * W + m * W * W
 W3 = HW + M * (K + W) * W + m * W * E
 z1 = _bf(tl.dot(h0, tl.load(W1 + w)))
 r1 = 1 / tl.sqrt(tl.sum(z1 * z1, 1) / W + 1e-6)[:, None]
 a = tl.zeros_like(z1)
 for k in tl.range(W // K, loop_unroll_factor=1):
  h = (tl.maximum(_bf(tl.dot(h0, tl.load(W1 + k * K + c))) * r1, 0)-.3).to(tl.bfloat16)
  tl.store(H1 + oc + k * K, h)
  a = tl.dot(h, tl.load(W2 + (k * K + c)[:, None] * W + w), a)
 z2 = _bf(a)
 r2 = 1 / tl.sqrt(tl.sum(z2 * z2, 1) / W + 1e-6)[:, None]
 y = z2 * r2
 h = (tl.maximum(y, 0)-.3).to(tl.bfloat16)
 tl.store(H2 + ow, h)
 z = _bf(tl.dot(h, tl.load(W3 + w[:, None] * E + d)))
 z = tl.where(d < 10, z, -1e30)
 p = tl.exp(z - tl.max(z, 1)[:, None])
 g = (p / tl.sum(p, 1)[:, None] - tl.load(TG + i[:, None] * 10 + d, d < 10, 0)) * tl.where(lab, 1 / BL, TW / (R - BL))[:, None]

 g = g.to(tl.bfloat16)
 tl.store(G3 + od, g)
 g = tl.where(z2 > 0, _bf(tl.dot(g, tl.load(W3 + d[:, None] + w * E))), 0)
 tl.store(G2 + ow, (r2 * (g - y * tl.sum(g * y, 1)[:, None] / W)).to(tl.bfloat16))
 tl.debug_barrier()
 a = tl.zeros_like(z1)
 for k in tl.range(W // K, loop_unroll_factor=1):
  a = tl.dot(tl.load(G2 + oc + k * K), tl.trans(tl.load(W2 + w[:, None] * W + k * K + c)), a)
 z1 = _bf(tl.dot(h0, tl.load(W1 + w)))
 y = z1 * r1
 g = tl.where(z1 > 0, _bf(a), 0)
 tl.store(G1 + ow, (r1 * (g - y * tl.sum(g * y, 1)[:, None] / W)).to(tl.bfloat16))
@triton.jit
def partial_tile(A,B,P,O,LA:tl.constexpr,LB:tl.constexpr,N:tl.constexpr,R:tl.constexpr,S:tl.constexpr,K:tl.constexpr,BASE:tl.constexpr):
 i,j=tl.arange(0,K),tl.arange(0,N)
 acc=tl.zeros((K,N),tl.float32)
 for k in range((tl.program_id(2)+BASE)*(R//S),(tl.program_id(2)+BASE+1)*(R//S),K):
  acc=tl.dot(tl.trans(tl.load(A+(k+i)[:,None]*LA+i)),tl.load(B+(k+i)[:,None]*LB+j),acc)
 tl.store(P+O+i[:,None]*LB+j,acc)
@triton.jit
def partials(H0,H1,H2,G1,G2,G3,P,M:tl.constexpr,R:tl.constexpr,W:tl.constexpr,S:tl.constexpr,F:tl.constexpr,K:tl.constexpr=64,E:tl.constexpr=16,BASE:tl.constexpr=0):
 t,m,C=tl.program_id(0),tl.program_id(1),W//K
 p=P+(tl.program_id(2)+BASE)*F
 i,j,q=t//C-1,t%C,t-C-C*C
 if t<C:
  partial_tile(H0+m*R*K,G1+m*R*W+t*K,p,m*K*W+t*K,K,W,K,R,S,K,BASE)
 elif t<C+C*C:
  partial_tile(H1+m*R*W+i*K,G2+m*R*W+j*K,p,M*K*W+m*W*W+i*K*W+j*K,W,W,K,R,S,K,BASE)
 else:
  partial_tile(H2+m*R*W+q*K,G3+m*R*E,p,M*(K+W)*W+m*W*E+q*K*E,W,E,E,R,S,K,BASE)
@triton.jit(do_not_specialize=['lr','c1','c2'])
def finish(P,FL,MF,VF,HW,lr,c1,c2,F:tl.constexpr,S:tl.constexpr,B1:tl.constexpr,B2:tl.constexpr,B:tl.constexpr=256):
 o=tl.program_id(0)*B+tl.arange(0,B)
 g=tl.zeros((B,),tl.float32)
 for s in tl.static_range(S):
  g+=tl.load(P+s*F+o,o<F,0)
 g=g.to(tl.bfloat16).to(tl.float32)
 m=B1*tl.load(MF+o,o<F,0)+(1-B1)*g
 v=B2*tl.load(VF+o,o<F,0)+(1-B2)*g*g
 w=tl.load(FL+o,o<F,0)*(1-.25*lr)-lr*(m/c1)/(tl.sqrt(v/c2)+1e-8)
 tl.store(MF+o,m,o<F);tl.store(VF+o,v,o<F);tl.store(FL+o,w,o<F);tl.store(HW+o,w.to(tl.bfloat16),o<F)

# Centered ReLU, no bias. Row walk and split gradients adapted from #142.
class Students:
 def __init__(self, n, nq, dev):
  self.n, self.nq = n, nq
  dims = [DIN, W, W, DOUT]
  self.shapes = [(M, a, b) for a, b in zip(dims[:-1], dims[1:])]
  self.offs = [0]
  for s in self.shapes:
   self.offs.append(self.offs[-1] + math.prod(s))
  z = lambda *s, **k: torch.zeros(*s, device=dev, **k)
  self.flat, self.mflat, self.vflat = (z(self.offs[-1]) for _ in "fmv")
  self.hflat = z(self.offs[-1], dtype=BF)
  self.Z, self.TG, self.TT = z(n + nq, DIN, dtype=BF), z(n + nq, 10), z(n + nq, NT, DIN, dtype=BF)
  R = BL + BU
  self.U, self.N = z(M, 4), z(CHUNK, M, R, NT)
  self.ws = [z(M, R, k, dtype=BF) for k in (DIN, W, W, W, W, DOUT)]
  self.partial=torch.empty((4,self.flat.numel()),device=dev)
 def views(self, flat):
  return [flat[a:b].view(s) for a, b, s in zip(self.offs[:-1], self.offs[1:], self.shapes)]
 @torch.no_grad()
 def reset(self):
  for i, w in enumerate(self.views(self.flat)):
   if i < 2:
    w.copy_(torch.randn_like(w) / math.sqrt(60 if i == 0 else w.shape[1]))
   else:
    w.zero_()
  self.hflat.copy_(self.flat)
  self.mflat.zero_()
  self.vflat.zero_()
  self.s = 0
 def chunk(self):
  R=BL+BU
  self.U.uniform_()
  self.N.normal_()
  for z in range(CHUNK):
   s=min(self.s,STEPS-1)
   k_rows[(R//16,M)](self.Z,self.TT,self.U,self.N[z],self.TG,self.hflat,*self.ws,self.n,self.nq,z,M,R,BL,W,TW,TJ,num_warps=2,num_stages=1)
   partials[(W//64+(W//64)**2+W//64,M,4)](*self.ws,self.partial,M,R,W,4,self.flat.numel(),num_warps=4,num_stages=3)
   finish[(triton.cdiv(self.flat.numel(),256),)](self.partial,self.flat,self.mflat,self.vflat,self.hflat,LR*min(1,(1-s/STEPS)/DECAY),1-B1**(s+1),1-B2**(s+1),self.flat.numel(),4,B1,B2,num_warps=4)
   self.s+=1
 @torch.no_grad()
 def predict(self,xx,W,G):
  A,B,C=self.views(self.hflat)
  x=self.Z[self.n:].expand(M,-1,-1)
  v=torch.bmm(x,A).float()
  r1=(v.square().mean(-1,True)+1e-6).rsqrt()
  h1=v*r1
  v=torch.bmm((h1.relu()-.3).to(BF),B).float()
  r2=(v.square().mean(-1,True)+1e-6).rsqrt()
  h2=v*r2
  p=(torch.bmm((h2.relu()-.3).to(BF),C).float())[...,:10].softmax(-1)
  def back(j,w,h,r):
   v=torch.bmm(j.to(BF),w.mT).float()*(h>0)
   return r*(v-h*(v*h).mean(-1,True))
  n=1536
  # One random vector per example. Center after scaling by sqrt(p):
  # covariance diag(p)-pp^T. Pull it back through both hidden layers.
  a=p[:,:n]
  j=torch.randn_like(a)*a.sqrt()
  j=back(F.pad(j-a*j.sum(-1,True),(0,6)),C,h2[:,:n],r2[:,:n])
  j=back(j,B,h1[:,:n],r1[:,:n])
  j=torch.bmm(j.to(BF),A.mT).float()[:,:,:60].reshape(-1,60)@W.T
  H=j.T@j
  V=rep(torch.addcmul(G,H,G.trace()/H.trace().clamp_min(1e-8)))
  return p.mean(0),F.pad(F.normalize(xx@V)*7.746,(0,4))

def capture(fn):
 side = torch.cuda.Stream()
 side.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(side):
  for _ in range(2):
   fn()
 torch.cuda.current_stream().wait_stream(side)
 g = torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  out = fn()
 return g, out

def metric_d4(train_x,train_y,test_x):
 args=train_x,train_y,test_x
 key=train_x.device
 if key not in STATE:
  torch.backends.cuda.preferred_linalg_library("cusolver")
  static=[v.clone() for v in args]
  stu=Students(10000,10000,key)
  # Capture full initialization, fit and readout. No fitted weights,
  # predictions or labels are reused on the next graph replay.
  def run():
   y=static[1]
   extra,s,z,u=teacher(*static)
   pt=(fix(s,u,y,1.35,384)/.16).softmax(1)
   stu.Z.copy_(z)
   stu.TT.copy_(tangents(z,near(z,torch.cat([y,pt.argmax(1)]))))
   stu.TG[:10000].copy_(F.one_hot(y,10))
   stu.TG[10000:].copy_(pt)
   stu.reset()
   for _ in range(STEPS//CHUNK):stu.chunk()
   p,v=stu.predict(*extra)
   return fix(.9*p+.1*pt,v,y,2.9,448).argmax(1)
  STATE[key]=(static,stu)+capture(run)
 static,_,g,o=STATE[key]
 for b,v in zip(static,args):b.copy_(v)
 g.replay()
 return o.clone()
