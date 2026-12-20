import gc,math,torch as t,torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor as PE
from torch import zeros as Z,addmm as TA,addcmul as TM,bmm as TB,cat as TT,where as TW,arange as AR,cholesky_solve as CS,mm as MM
from torch.linalg import cholesky_ex as TC,solve_triangular as TS
from torch.nn.functional import pad as PD,one_hot as OH
BF,L,ST,K,SM=t.bfloat16,t.float32,{},{},158720
HD=r"""#define DF __device__ __forceinline__
#define KG extern"C" __global__ void __launch_bounds__
#define R __restrict__
#define H unsigned short
#define U unsigned
#define F float
#define LL long long
#define P _Pragma("unroll")
#define S6(a) (U)__cvta_generic_to_shared(a)
#define F4(i,n) P for(int i=0;i<n;++i)
#define LM(m,d,s) asm volatile("ldmatrix.sync.aligned.m8n8.x4" m ".shared.b16 {%0,%1,%2,%3},[%4];":"=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]):"r"(S6(s)));
#define MO(t,c,a,x,y) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." t "." t ".f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(x),"r"(y));
#define lx(d,s) LM("",d,s)
#define lt(d,s) LM(".trans",d,s)
#define m16(c,a,x,y) MO("f16",c,a,x,y)
#define mb(c,a,x,y) MO("bf16",c,a,x,y)
#define c16(d,s) asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(S6(d)),"l"(s));
#define WI asm volatile("cp.async.commit_group;");
#define WO asm volatile("cp.async.wait_group 0;");__syncthreads();
#define b2f(h) __uint_as_float(((U)(h))<<16)
#define L6(D,S,I) for(int c=t;c<512;c+=128){int i=c>>3,p=c&7;c16(&D[i][p*8],S+(I)*32+p*4)}
DF H f2h(F x){H h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));return h;}
DF F h2f(H h){F x;asm("cvt.f32.f16 %0,%1;":"=f"(x):"h"(h));return x;}
DF H f2b(F x){H h;asm("cvt.rn.bf16.f32 %0,%1;":"=h"(h):"f"(x));return h;}
DF U pb(F a,F b){U r;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(b),"f"(a));return r;}
DF void ub(U u,F&a,F&b){a=__uint_as_float((u&65535u)<<16);b=__uint_as_float(u&~65535u);}
DF U px(F a,F b){U h,r;a=fmaxf(a,-25.f);b=fmaxf(b,-25.f);asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(h):"f"(b),"f"(a));asm("ex2.approx.f16x2 %0,%1;":"=r"(r):"r"(h));return r;}
"""
CF=r"""#define KS 72
#define CS(a,b) {U q=a;if(b>a){a=b;b=q;}}
DF U x4(U v){v=max(v,__shfl_xor_sync(~0u,v,1));return max(v,__shfl_xor_sync(~0u,v,2));}
DF void i8(U&a,U&b,U&c,U&d,U&e,U&f,U&g,U&h,U k){if(k>h){h=k;CS(g,h)CS(f,g)CS(e,f)CS(d,e)CS(c,d)CS(b,c)CS(a,b)}}
KG(128) rk(const U*R Q,const F*R QN,H*R O,int M){
__shared__ __align__(16) H A[64][KS],B[64][KS];__shared__ F N0[64],N1[64];
int t=threadIdx.x,w=t>>5,l=t&31,g=l>>2,tg=l&3,r0=blockIdx.x*64,c0=blockIdx.y*64;
L6(A,Q,min(r0+i,M-1))L6(B,Q,min(c0+i,M-1))
if(t<64)N0[t]=QN[min(r0+t,M-1)],N1[t]=QN[min(c0+t,M-1)];WI WO
int m=(w>>1)*32,n=(w&1)*32,la=((l>>3)&1)*8+(l&7),ca=(l>>4)*8,lb=(l>>4)*8+(l&7),cb=((l>>3)&1)*8;
F4(rm,2){F s[4][4]={};F4(k,4){U a[4];lx(a,&A[m+rm*16+la][k*16+ca]);F4(cn,2){U b[4];lx(b,&B[n+cn*16+lb][k*16+cb]);m16(s[2*cn],a,b[0],b[1])m16(s[2*cn+1],a,b[2],b[3])}}
F4(u,4){int cc=c0+n+u*8+2*tg,x=r0+m+rm*16+g;if(cc<M)F4(hh,2){int rx=x+hh*8;if(rx<M){U v=px(s[u][hh*2]+N0[m+rm*16+g+hh*8]+N1[n+u*8+2*tg],s[u][hh*2+1]+N0[m+rm*16+g+hh*8]+N1[n+u*8+2*tg+1]);H*p=O+rx*M+cc;p[0]=rx==cc?f2h(h2f(((H*)&v)[0])+.1f):((H*)&v)[0];p[1]=rx==cc+1?f2h(h2f(((H*)&v)[1])+.1f):((H*)&v)[1];}}}}}
KG(128) nr(const U*R Z,const LL*R I,LL*R O){
__shared__ __align__(16) H A[64][KS],B[2][64][KS];__shared__ int IR[64],IC[2][64];
int t=threadIdx.x,w=t>>5,l=t&31,g=l>>2,tg=l&3,r0=blockIdx.x*64;const LL*ib=I+blockIdx.y*2176;
if(t<64)IR[t]=ib[r0+t],IC[0][t]=ib[t];__syncthreads();L6(A,Z,IR[i])L6(B[0],Z,IC[0][i])WI WO
int m=w*16,la=((l>>3)&1)*8+(l&7),ca=(l>>4)*8,lb=(l>>4)*8+(l&7),cb=((l>>3)&1)*8,r1=IR[m+g],r2=IR[m+g+8];
U a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0,d0=0,d1=0,d2=0,d3=0,d4=0,d5=0,d6=0,d7=0;
for(int q=0;q<34;++q){int cu=q&1,nx=cu^1,c0=q*64;
if(q<33){if(t<64)IC[nx][t]=ib[c0+64+t];__syncthreads();L6(B[nx],Z,IC[nx][i])WI}
F4(nt,4){F s[2][4]={};F4(k,4){U a[4],b[4];lx(a,&A[m+la][k*16+ca]);lx(b,&B[cu][nt*16+lb][k*16+cb]);m16(s[0],a,b[0],b[1])m16(s[1],a,b[2],b[3])}
F4(u,2)F4(j,2){int lc=nt*16+u*8+2*tg+j,cq=c0+lc;if(IC[cu][lc]<2e4){if(r1<2e4&&cq!=r0+m+g&&s[u][j])i8(a0,a1,a2,a3,a4,a5,a6,a7,((U)f2h(s[u][j]+64)<<12)|cq);if(r2<2e4&&cq!=r0+m+g+8&&s[u][2+j])i8(d0,d1,d2,d3,d4,d5,d6,d7,((U)f2h(s[u][2+j]+64)<<12)|cq);}}}
if(q<33){WO}}
auto fl=[&](int qr,U x0,U x1,U x2,U x3,U x4_,U x5,U x6,U x7){U v[8]={x0,x1,x2,x3,x4_,x5,x6,x7};int p=0;F4(k,8){U y=p<8?v[p]:0,mv=x4(y);if(y==mv&&mv)++p;if(!tg&&qr<2e4)O[qr*8+k]=mv?ib[mv&4095]:qr;}};
fl(r1,a0,a1,a2,a3,a4,a5,a6,a7);fl(r2,d0,d1,d2,d3,d4,d5,d6,d7);}
KG(256) tc(const LL*R Y,const int*R K,int*R C){__shared__ int lc[10];int t=threadIdx.x,b=blockIdx.x;if(t<10)lc[t]=0;__syncthreads();int s=b*1024,e=min(20000,s+1024);for(int i=s+t;i<e;i+=256)if(K[i]){int c=Y[i];if(c<10)atomicAdd(lc+c,1);}__syncthreads();if(t<10)C[b*10+t]=lc[t];}
KG(256) tp(const LL*R Y,const int*R K,const int*R C,LL*R TB){__shared__ int bs[10],tt[10];int t=threadIdx.x,b=blockIdx.x;if(t<10){int o=0,tot=0;F4(k,20){int v=C[k*10+t];if(k<b)o+=v;tot+=v;}bs[t]=o;tt[t]=tot;}__syncthreads();if(t<32){int of[10]={},s=b*1024,e=min(20000,s+1024);for(int i0=s;i0<e;i0+=32){int i=i0+t,cl=(i<e&&K[i])?(int)Y[i]:10;F4(c,10){U mk=__ballot_sync(~0u,cl==c);if(mk){int p=bs[c]+of[c]+__popc(mk&((1u<<t)-1u));if(cl==c&&p<2176)TB[c*2176+p]=i;of[c]+=__popc(mk);}}}}if(!b)F4(c,10)for(int j=tt[c]+t;j<2176;j+=256)TB[c*2176+j]=2e4;}
KG(256) c64(const F*R G,F*R D){__shared__ F L[64][65];int t=threadIdx.x;const float4*gm=(const float4*)(G+(LL)blockIdx.x*4096);for(int i=t;i<1024;i+=256){int r=i>>4,c=(i&15)<<2;float4 v=gm[i];L[r][c]=v.x;L[r][c+1]=v.y;L[r][c+2]=v.z;L[r][c+3]=v.w;}__syncthreads();int r4=t>>2,c4=t&3;for(int k=0;k<64;++k){if(!t)L[k][k]=sqrtf(fmaxf(L[k][k],1e-12f));__syncthreads();F iv=1/L[k][k];if(t>k&&t<64)L[t][k]*=iv;__syncthreads();if(r4>k){F x=L[r4][k];for(int c=k+1+c4;c<=r4;c+=4)L[r4][c]-=x*L[c][k];}__syncthreads();}if(!t){F d=L[63][63];D[blockIdx.x]=logf(fmaxf(1/(d*d)-.015625f,1e-8f));}}
"""
CM=r"""#define SW 136
#define SE 24
#define FP 26624
#define Q(x) b2f(f2b(x))
DF U mx(U x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
DF F u1(U h){return(h>>8)*(1.f/16777216.f);}
DF F r4(F v){v+=__shfl_xor_sync(~0u,v,1);return v+__shfl_xor_sync(~0u,v,2);}
DF F m4(F v){v=fmaxf(v,__shfl_xor_sync(~0u,v,1));return fmaxf(v,__shfl_xor_sync(~0u,v,2));}
DF void gb(U*b,U tg){__syncthreads();if(!threadIdx.x){U p;asm volatile("atom.global.acq_rel.gpu.add.u32 %0,[%1],1;":"=r"(p):"l"(b));U c=p+1;while(c<tg)asm volatile("ld.global.acquire.gpu.u32 %0,[%1];":"=r"(c):"l"(b));}__syncthreads();}
template<int K,int TA,int TB>DF void gm(F(&ac)[4][2][4],const H*A,int LA,const H*B,int LB,int l){int la=((l>>3)&1)*8+(l&7),ca=(l>>4)*8,lb=(l>>4)*8+(l&7),cb=((l>>3)&1)*8;F4(e,32)ac[e>>3][(e>>2)&1][e&3]=0;F4(k,K){U a[4];if(TA){lt(a,A+(k*16+lb)*LA+cb)}else{lx(a,A+la*LA+k*16+ca)}F4(n,4){U b[4];if(TB){lx(b,B+(n*16+lb)*LB+k*16+cb)}else{lt(b,B+(k*16+la)*LB+n*16+ca)}mb(ac[n][0],a,b[0],b[1])mb(ac[n][1],a,b[2],b[3])}}}
KG(256,1) mg(const H*R Z,const H*R TT,const F*R TG,F*R FL,F*R MF,F*R VF,H*R HW,H*R PB,U*R BR){
extern __shared__ H sm[];
H*W1=sm,*W2=W1+64*SW,*W3=W2+128*SW,*H0=W3+128*SE,*Z1=H0+64*72,*H1=Z1+64*SW,*H2=H1+64*SW,*G2=H2+64*SW,*G3=G2+64*SW;F*RD=(F*)(G3+64*SE);
int t=threadIdx.x,w=t>>5,l=t&31,g=l>>2,tg=l&3,m=blockIdx.x>>5,ci=blockIdx.x&31,rb=ci*64,wb=w>>1,wh=w&1,r0=wb*16,c0=wh*64;
int la=((l>>3)&1)*8+(l&7),ca=(l>>4)*8,lb=(l>>4)*8+(l&7),cb=((l>>3)&1)*8;
F*fl=FL+m*FP,*mf=MF+m*FP,*vf=VF+m*FP,*q0=RD+(r0+g)*2,*q1=q0+16;H*hw=HW+m*FP,*pt=PB+(m*32+ci)*FP;U*br=BR+m*32,gt=0;
for(int i=ci*832+t;i<(ci+1)*832;i+=256){U h=mx(i*2+(7+m*7)*997);F z=(u1(h)+u1(mx(h+1))-1)*2.44949f,v=i<8192?z*rsqrtf(60.f):(i<24576?z*rsqrtf(128.f):0);fl[i]=v;mf[i]=vf[i]=0;hw[i]=f2b(v);}
gt+=32;gb(br,gt);F bp1=1,bp2=1;int ok=rb<1536,sz=10000;
for(int st=0;st<130;++st){
P for(int i=t;i<1024;i+=256)c16(W1+(i>>4)*SW+((i&15)<<3),hw+i*8)
P for(int i=t;i<2048;i+=256)c16(W2+(i>>4)*SW+((i&15)<<3),hw+8192+i*8)
P for(int i=t;i<256;i+=256)c16(W3+(i>>1)*SE+((i&1)<<3),hw+24576+i*8)
WI bp1*=.8f;bp2*=.88f;int ck=st/10,zp=st-ck*10;F lr=.028f*fminf(1.f,(1.f-(F)st/130)/.3f),c1=1-bp1,c2=1-bp2;
auto rl=[&](int q){int a=(int)(u1(mx(q))*5000)*2+1;return a%5?a:a+2;};
int aa=rl(ck*4+(ok?91:93)+m*17),oo=u1(mx(ck*4+(ok?92:94)+m*17))*sz;
auto ix=[&](int r){return(aa*(zp*(ok?1536:512)+(ok?r:r-1536))+oo)%sz+(ok?0:sz);};
auto jp=[&](U h,int k){return((int)((h>>k)&255)+(int)((h>>(k+8))&255)-255)*.011496f;};
for(int rr=w;rr<64;rr+=8){int r=rb+rr,i=ix(r);U h=mx(st*8192+r*4+217+m*101),h2=mx(h^0x9e3779b9u);
F j[4]={jp(h,0),jp(h,16),jp(h2,0),jp(h2,16)},v0=b2f(Z[i*64+l]),v1=b2f(Z[i*64+l+32]);
F4(k,4)v0+=j[k]*b2f(TT[(i*4+k)*64+l]),v1+=j[k]*b2f(TT[(i*4+k)*64+l+32]);H0[rr*72+l]=f2b(v0);H0[rr*72+l+32]=f2b(v1);}
WO F ac[4][2][4],r10,r11,r20,r21;
auto wz=[&](H*p,int n,int q)->U&{return*(U*)&p[(r0+g+(q&1)*8)*SW+c0+n*16+(q>>1)*8+2*tg];};
auto nA=[&](H*dz,H*dh,F&x0,F&x1){F s0=0,s1=0;F4(n,4)F4(q,4){U u=pb(ac[n][q>>1][(q&1)*2],ac[n][q>>1][(q&1)*2+1]);wz(dz,n,q)=u;F a,b;ub(u,a,b);(q&1?s1:s0)+=a*a+b*b;}s0=r4(s0);s1=r4(s1);if(!tg)q0[wh]=s0,q1[wh]=s1;__syncthreads();x0=rsqrtf((q0[0]+q0[1])*.0078125f+1e-6f);x1=rsqrtf((q1[0]+q1[1])*.0078125f+1e-6f);F4(n,4)F4(q,4){F a,b,rr=q&1?x1:x0;ub(wz(dz,n,q),a,b);wz(dh,n,q)=pb(fmaxf(a*rr,0)-.3f,fmaxf(b*rr,0)-.3f);}__syncthreads();};
auto nB=[&](H*bz,F x0,F x1){F d0=0,d1=0;U gr[4][4];F4(n,4)F4(q,4){F za,zb,rr=q&1?x1:x0;ub(wz(bz,n,q),za,zb);F ga=za>0?Q(ac[n][q>>1][(q&1)*2]):0,gv=zb>0?Q(ac[n][q>>1][(q&1)*2+1]):0;gr[n][q]=pb(ga,gv);(q&1?d1:d0)+=(ga*za+gv*zb)*rr;}d0=r4(d0);d1=r4(d1);if(!tg)q0[wh]=d0,q1[wh]=d1;__syncthreads();d0=(q0[0]+q0[1])*.0078125f;d1=(q1[0]+q1[1])*.0078125f;F4(n,4)F4(q,4){F za,zb,ga,gv,rr=q&1?x1:x0,dd=q&1?d1:d0;ub(wz(bz,n,q),za,zb);ub(gr[n][q],ga,gv);wz(bz,n,q)=pb(rr*(ga-za*rr*dd),rr*(gv-zb*rr*dd));}__syncthreads();};
auto s4=[&](int o,int mr){F4(n,4)F4(q,4)*(U*)&pt[o+(mr+g+(q&1)*8)*128+c0+n*16+(q>>1)*8+2*tg]=pb(ac[n][q>>1][(q&1)*2],ac[n][q>>1][(q&1)*2+1]);};
gm<4,0,0>(ac,H0+r0*72,72,W1+c0,SW,l);nA(Z1,H1,r10,r11);
gm<8,0,0>(ac,H1+r0*SW,SW,W2+c0,SW,l);nA(G2,H2,r20,r21);
if(!wh){F z3[2][4]={};F4(k,8){U a[4],b[4];lx(a,&H2[(r0+la)*SW+k*16+ca]);lt(b,&W3[(k*16+la)*SE+ca]);mb(z3[0],a,b[0],b[1])mb(z3[1],a,b[2],b[3])}
int i0=ix(rb+r0+g),i1=ix(rb+r0+g+8),cl[4]={2*tg,2*tg+1,8+2*tg,9+2*tg};F v0[4],v1[4],m0=-1e30f,m1=-1e30f,e0[4],e1[4],s0=0,s1=0,sc=ok?1.f/1536:.3f/512;
F4(q,4){v0[q]=cl[q]<10?Q(z3[q>>1][q&1]):-1e30f;v1[q]=cl[q]<10?Q(z3[q>>1][2+(q&1)]):-1e30f;m0=fmaxf(m0,v0[q]);m1=fmaxf(m1,v1[q]);}m0=m4(m0);m1=m4(m1);
F4(q,4){e0[q]=cl[q]<10?__expf(v0[q]-m0):0;e1[q]=cl[q]<10?__expf(v1[q]-m1):0;s0+=e0[q];s1+=e1[q];}s0=1/r4(s0);s1=1/r4(s1);
F g0[4],g1[4];F4(q,4)g0[q]=cl[q]<10?(e0[q]*s0-TG[i0*16+cl[q]])*sc:0,g1[q]=cl[q]<10?(e1[q]*s1-TG[i1*16+cl[q]])*sc:0;
F4(q,4)*(U*)&G3[(r0+g+(q&1)*8)*SE+(q>>1)*8+2*tg]=q&1?pb(g1[(q>>1)*2],g1[(q>>1)*2+1]):pb(g0[(q>>1)*2],g0[(q>>1)*2+1]);}__syncthreads();
gm<1,0,1>(ac,G3+r0*SE,SE,W3+c0*SE,SE,l);nB(G2,r20,r21);
gm<8,0,1>(ac,G2+r0*SW,SW,W2+c0*SW,SW,l);nB(Z1,r10,r11);
gm<4,1,0>(ac,H0+r0,72,Z1+c0,SW,l);s4(0,r0);
F4(rp,2){int mr=(wb*2+rp)*16;gm<4,1,0>(ac,H1+mr,SW,G2+c0,SW,l);s4(8192,mr);}
{int mr=w*16;F a3[2][4]={};F4(k,4){U a[4],b[4];lt(a,&H2[(k*16+lb)*SW+mr+cb]);lt(b,&G3[(k*16+la)*SE+ca]);mb(a3[0],a,b[0],b[1])mb(a3[1],a,b[2],b[3])}F4(q,4)*(U*)&pt[24576+(mr+g+(q&1)*8)*16+(q>>1)*8+2*tg]=pb(a3[q>>1][(q&1)*2],a3[q>>1][(q&1)*2+1]);}
gt+=32;gb(br,gt);
if(t<208){int i=ci*832+t*4;F s[4]={};F4(c,32){uint2 u=*(const uint2*)&PB[(m*32+c)*FP+i];F a,b,e,f;ub(u.x,a,b);ub(u.y,e,f);s[0]+=a;s[1]+=b;s[2]+=e;s[3]+=f;}
float4 mv=*(float4*)&mf[i],vv=*(float4*)&vf[i],fv=*(float4*)&fl[i];F*mp=&mv.x,*vp=&vv.x,*fp=&fv.x;
F4(q,4){F gs=Q(s[q]);mp[q]=.8f*mp[q]+.2f*gs;vp[q]=.88f*vp[q]+.12f*gs*gs;fp[q]=fp[q]*(1-.25f*lr)-lr*(mp[q]/c1)/(sqrtf(vp[q]/c2)+1e-8f);}
*(float4*)&mf[i]=mv;*(float4*)&vf[i]=vv;*(float4*)&fl[i]=fv;*(uint2*)&hw[i]={pb(fv.x,fv.y),pb(fv.z,fv.w)};}
gt+=32;gb(br,gt);}}
"""
def kn():
 if not K:
  from torch.cuda._utils import _cuda_load_module as lm,_nvrtc_compile as nc
  with PE(2) as p:
   f1,f2=p.submit(nc,HD+CF,"rk",None,None,["--no-cache"]),p.submit(nc,HD+CM,"mg",None,None,["--no-cache"])
   b1,b2=f1.result()[0],f2.result()[0]
  K.update(lm(b1,["rk","nr","tc","tp","c64"]));K.update(lm(b2,["mg"]));K["mg"].set_shared_memory_config(SM)
 return K
def ch(a):return TC(a)[0] if a.ndim==3 or len(a)>64 else TC(t.stack([a,a]))[0][0]
def sq(a,e):
 c=a.norm();n=len(a);x=Z(2*n,2*n,device=a.device);x[:n,n:]=a/c;x[n:,:n]=e[:n,:n]
 for _ in range(4):x=x@TA(e*1.5,x,x,alpha=-.5)
 return x[:n,n:]*c.sqrt()
def em(tx,ty,q,B):
 e1,e6,e2,o1=B[:4];r=TT([tx,q]);xx=r*r.square().mean(1,True).clamp_min(1e-8).pow(-.3);x=xx[:10000];oh=OH(ty,10).float();cn=oh.sum(0).clamp_min(1);n,d=tx.shape
 A=(oh.T@tx).mul_((cn*n).rsqrt()[:,None]).T;C=1-1/n+1e-3;Bm=TA(e6/C,A,CS(A.T,ch(TA(e1,A.T,A,alpha=-1/C))),alpha=3/C**2);Bm.mul_(d/Bm.trace());Nm=CS(e6,ch(e6*.5+Bm*.5))
 S=(TT([x,o1],1).T@(oh[:,:,None]*x[:,None,:]).view(n,10*d)).view(d+1,10,d);rc=1/cn;mu=S[d]*rc[:,None]
 sg=t.baddbmm(S[:d].transpose(0,1)*rc[:,None,None],mu[:,:,None],mu[:,None,:],beta=.7,alpha=-.7);Lc=ch(sg.add_(Nm,alpha=.3));Li=TS(Lc,e6.expand(10,d,d),upper=False)
 Dl=x[:1024][None]-mu[:,None];J=TB(Dl,Li.mT@Li);p=((Dl*J).sum(2).add_(Lc.diagonal(dim1=1,dim2=2).log().sum(1)[:,None],alpha=2)*-.075).T.softmax(1)
 Gv=J.transpose(0,1);Kv=TB(p[:,None,:],Gv).squeeze(1);G=TA((J*p.T[:,:,None]).view(-1,d).T@J.view(-1,d),Kv.T,Kv,alpha=-1);Sm=sq(G,e2);Hm=Sm@sq(Sm,e2)
 U=TM(.196*Bm+.02*e6,Hm,47/Hm.trace());Fi=CS(e6,ch(G+e6*(.1*G.trace()/60)));V=ch(U);Bx=x.T@x;Kk=Fi@V;L0=x[:1024].T@TB((oh[:1024]-p)[:,None,:],Gv).squeeze(1)@Kk;Nv=Bx@V;L1=Nv@(V.T@Kk)
 Ld=TM(L0,(Nv*L0).sum()/(Nv*L1).sum(),L1,value=-1);Nn=TM(V,(V.square().sum()/Ld.square().sum()).sqrt(),Ld,value=-.2);Wm=Nn.mul_(((V*Nv).sum()/(Nn*(Bx@Nn)).sum()).sqrt())
 A2=xx@Wm;Q=A2.norm(dim=1,keepdim=True).clamp_min(1e-6);Pm=Q[:10000].square().mean();lq=(Q/Pm.sqrt()).log();s=Pm.sqrt()*(1+.25*lq[:10000].square().mean()).rsqrt()
 return xx,Wm,TT([A2*(s/Q),lq*(.5*s)],1)
def cp(z,lb):
 n,d=z.shape;m=160;dv=z.device;oh=OH(lb,10).T.float();rk=(oh.cumsum(1)*oh).sum(0).long()-1;sd=Z(m+1,dtype=t.long,device=dv);sd.scatter_(0,TW(rk<16,lb*16+rk,m),AR(n,device=dv))
 zh=z.half();zl=TT([zh,(z-zh.float()).half(),t.ones_like(zh[:,:1])],1);ow=lb[:,None,None].expand(n,1,16);ar=AR(m,device=dv);bs=lb*16
 sc=lambda C:TA(C.square().sum(1),zh,C.half().T,beta=-.5,out_dtype=L).view(n,10,16)
 ct=lambda o,C:(lambda s:(TW(s[:,2*d:]>0,(s[:,:d]+s[:,d:2*d])/s[:,2*d:].clamp_min(1),C),s[:,2*d]))(MM(o.T,zl,out_dtype=L))
 C=z[sd[:m]];C=ct((sc(C).gather(1,ow).squeeze(1).argmax(1).add_(bs)[:,None]==ar).half(),C)[0]
 S=sc(C);jo,ja=S.gather(1,ow).squeeze(1).max(1);ot=S.masked_fill(OH(lb,10).bool()[:,:,None],-1e30).amax((1,2));hd=((jo-ot)/(z.square().sum(1)-jo-ot).clamp_min(1e-6)).argsort()[:3296]
 Q,cn=ct((ja.add_(bs)[:,None]==ar).half().index_fill_(0,hd,0),C);return TT([z[hd],Q]),TT([lb[hd],ar//16]),TT([t.ones_like(hd,dtype=L),cn]),C
def tb(y,v,K,ct,ta):K["tc"](grid=(20,1,1),block=(256,1,1),args=[y,v,ct]);K["tp"](grid=(20,1,1),block=(256,1,1),args=[y,v,ct,ta]);return ta
def fx(s,z,y,ml,tp,K,do,ct,ta):
 v,cl=s.topk(3,1);mg=v[:,0]-v[:,1];ix=mg.topk(tp,largest=False).indices;cs=cl[ix];i=tb(TT([y,cl[:,0]]),TT([t.ones_like(y),mg>.19]).index_fill_(0,ix+10000,0).int(),K,ct,ta)
 q=z[ix+10000];dt=MM(q.half(),PD(z,(0,0,0,1))[i].half().flatten(0,1).T).view(tp,10,-1).masked_fill_((i==20000)[None],-1e3)
 rc=i[cs];rw=rc.gather(2,dt.gather(1,cs[:,:,None].expand(-1,-1,2176)).topk(64,2,sorted=False).indices);rw=TW(rw==20000,(ix+10000)[:,None,None],rw)
 a=(z[rw].half()-q[:,None,None].half()).view(-1,64,64);a[:,:,63]=1;g=TB(a.mT,a,out_dtype=L);g.diagonal(dim1=1,dim2=2)[:,:63].add_(4)
 nb=len(g);K["c64"](grid=(nb,1,1),block=(256,1,1),args=[g,do[:nb]]);d=do[:nb].view(-1,3);return s.index_add(0,ix,t.zeros_like(s[ix]).scatter_(1,cs,ml*(d.mean(1,True)-d)))
def mb(dv):
 e=lambda*s,**k:t.empty(*s,device=dv,**k);G=t.Generator(device=dv).manual_seed(99)
 return(t.eye(10,device=dv),t.eye(60,device=dv),t.eye(120,device=dv),t.ones(10000,1,device=dv),e(3456,3456,dtype=t.float16),e(10000,10),e(20000,8,dtype=t.long),Z(20000,16,device=dv),e(2,26624),e(2,26624),e(2,26624),e(2,26624,dtype=BF),e(64,26624,dtype=BF),Z(64,dtype=t.int32,device=dv),e(1344),e(10000,dtype=t.int64),e(20,10,dtype=t.int32),e(10,2176,dtype=t.long),t.randn((2,1536,10),device=dv,generator=G),math.sqrt(.04/math.log(2)))
def rn(tx,ty,vx,B,K):
 e1,e6,e2,o1,RM,SC,nb,TG,FL,MF,VF,HW,PB,BR,do,ot,ct,ta,jn,k0=B;dv=ty.device;b2=(128,1,1);mf=t.backends.cuda.matmul
 mf.allow_tf32=True;xx,Wm,z=em(tx,ty,vx,B);mf.allow_tf32=False
 pt,lb,w,C=cp(z[:10000],ty);Mp=len(pt);sw=w.sqrt();cn=C.square().sum(1);D=TA(cn,C,C.T,alpha=-2).add_(cn[:,None]).mul_(-.02).exp_();D.diagonal().add_(1e-4)
 Km=TA(cn,pt,C.T,alpha=-2).add_(pt.square().sum(1,True)).mul_(-.02).exp_();iv=(.1+w*(1-Km.amax(1).square()/1.0001).clamp_min_(0)).reciprocal();Km.mul_(sw[:,None]);DK=Km*iv[:,None]
 P=TS(ch(TA(D,Km.T,DK)),DK.T,upper=False);PH=(PD(pt,(0,3))*k0).half().contiguous();K["rk"](grid=(54,54,1),block=b2,args=[PH,-.5*PH.float().square().sum(1)+.5*w.clamp_min(1e-30).log()/math.log(2),RM,Mp])
 pre=lambda a:TA(a*iv,a@P.T,P,alpha=-1);y0=(lb==AR(10,device=dv)[:,None])*sw;Dp=y0.new_empty(6,*y0.shape);Gp=y0.new_empty(6,10,1);r=y0.clone();zp=pre(r)
 rh=TB(r[:,None,:],zp[:,:,None])[:,0];d=t.div(zp,rh,out=Dp[0])
 for k in range(5):
  ap=MM(d.half(),RM,out_dtype=L);g=TB(d[:,None,:],ap[:,:,None],out=Gp[k][:,:,None])[:,0];r.addcdiv_(ap,g,value=-1);zp=pre(r);r2=TB(r[:,None,:],zp[:,:,None])[:,0];d=t.addcdiv(d,zp,r2,out=Dp[k+1])
  if k==4:t.mul(g,rh/r2,out=Gp[5])
  rh=r2
 a=(Dp/Gp).sum(0).mul_(sw).T.contiguous();sa=a.abs().amax(0,True).clamp_min(1e-30);qf=(z[10000:]*.2).half();kf=(pt*.2).half();kn=-.5*kf.float().square().sum(1,True)
 fo,fl=t.ops.aten._scaled_dot_product_flash_attention(PD(TT([qf,t.ones_like(qf[:,:2])],1),(0,1))[None,None],PD(TT([kf,kn.half(),(kn-kn.half().float()).half()],1),(0,1))[None,None],PD((a*(256/sa)).half(),(0,54))[None,None],scale=1.)[:2]
 SC.copy_(fo[0,0,:,:10]*(fl[0,0]-.5*qf.float().square().sum(1)).exp_()[:,None]*(sa/256));aa=a/sw.clamp_min(1)[:,None]
 j=MM(RM[:2048],TT([aa,(aa[:,:,None]*pt[:,None,:60]).flatten(1)],1).half(),out_dtype=L);gm=(j[:,10:].view(-1,10,60)-j[:,:10,None]*pt[:2048,None,:60]).reshape(-1,60)@Wm.T
 Gm=gm.T@gm;nm=lambda u:PD(F.normalize(xx@u)*7.746,(0,4)).contiguous();zt,ut=nm(Wm),nm(ch(TM(e6*.02,Gm,58.8/Gm.trace())))
 p1=(fx(SC,ut,ty,1.35,384,K,do,ct,ta)/.16).softmax(1);it=tb(TT([ty,p1.argmax(1)]),t.ones(20000,dtype=t.int32,device=dv),K,ct,ta)
 nb.copy_(AR(20000,device=dv)[:,None]);K["nr"](grid=(34,10,1),block=b2,args=[PD(zt,(0,0,0,1)).half().contiguous(),it,nb]);Tn=((zt[nb[:,::2]]-.45*zt[nb[:,1::2]]-.55*zt[:,None])*.5).to(BF).contiguous()
 TG[:10000,:10].copy_(OH(ty,10));TG[10000:,:10].copy_(p1);BR.zero_();K["mg"](grid=(64,1,1),block=(256,1,1),shared_mem=SM,args=[zt.to(BF).contiguous(),Tn,TG,FL,MF,VF,HW,PB,BR])
 A,Bm,Cm=HW[:,:8192].view(2,64,128),HW[:,8192:24576].view(2,128,128),HW[:,24576:].view(2,128,16);v=TB(zt[10000:].to(BF).expand(2,-1,-1),A).float();r1=(v.square().mean(-1,True)+1e-6).rsqrt();h1=v*r1
 v=TB((h1.relu()-.3).to(BF),Bm).float();r2=(v.square().mean(-1,True)+1e-6).rsqrt();h2=v*r2;p=TB((h2.relu()-.3).to(BF),Cm).float()[...,:10].softmax(-1)
 bk=lambda j,w,h,r:(lambda vv:r*(vv-h*(vv*h).mean(-1,True)))(TB(j.to(BF),w.mT).float()*(h>0));ap=p[:,:1536];jv=jn*ap.sqrt()
 jv=TB(bk(bk(PD(jv-ap*jv.sum(-1,True),(0,6)),Cm,h2[:,:1536],r2[:,:1536]),Bm,h1[:,:1536],r1[:,:1536]).to(BF),A.mT).float()[:,:,:60].reshape(-1,60)@Wm.T
 Hm=jv.T@jv;G2=TM(Gm,Hm,Gm.trace()/Hm.trace().clamp_min(1e-8));ot.copy_(fx(.9*p.mean(0)+.1*p1,nm(ch(TM(e6*.02,G2,58.8/G2.trace()))),ty,2.9,448,K,do,ct,ta).argmax(1));return ot
def mega_d4(train_x,train_y,test_x):
 dv=train_x.device
 if dv not in ST:
  m=t.backends.cuda.matmul;m.allow_tf32=m.allow_fp16_reduced_precision_reduction=False;t.set_num_threads(1);t.backends.cuda.preferred_linalg_library("cusolver");K=kn();B=mb(dv);st=[train_x,train_y,test_x]
  s=t.cuda.Stream();s.wait_stream(t.cuda.current_stream())
  with t.cuda.stream(s):rn(*st,B,K);rn(*st,B,K)
  t.cuda.current_stream().wait_stream(s);g=t.cuda.CUDAGraph()
  with t.cuda.graph(g):o=rn(*st,B,K)
  ST[dv]=(st,g,o,B);gc.collect();gc.freeze()
 st,g,o,_=ST[dv]
 for b,x in zip(st,(train_x,train_y,test_x)):
  if b.data_ptr()!=x.data_ptr():b.copy_(x)
 g.replay();return o
