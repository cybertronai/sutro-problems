"""Parzen window in a QDA-Fisher metric, difficulty 1. The metric is the LDA + QDA Fisher-information metric of
@sigkillme0's #125 as rebuilt in @spartanhaden's Fisher-HKNN D3 record (radial scaling, LDA-shrunk class Gaussians,
tempered Fisher information over 2,048 rows, F^(3/4) by coupled Newton-Schulz), as U = 0.004 I + 0.996 F^(3/4) with
no LDA term. The readout is a Parzen window over all training rows: 2^(q.k) on fp16 tensor cores against one-hot
labels. One CUDA graph of cuBLAS GEMMs and NVRTC kernels; no Triton, no backprop. The CUDA strings are minified to
fit 20,480 bytes; the readable source and minifier are in this folder."""
import gc

import torch

torch.backends.cuda.matmul.allow_tf32 = True
P = {"NPOW": 0.6, "LDA_S": 3.0, "SHR": 0.7, "QT": 0.15, "R": 2048, "UW0": 0.996, "NS": 4, "BLEND": 0.02, "G": 0.4,
  "SEG": 192, "S": 16}
WARM = 16
_G = {}
_K = {}

HDR = r"""
#define _R __restrict__
#define _S __syncthreads
#define _K extern "C" __global__ void
#define _D __device__ __forceinline__
#define _u unsigned
#define _T threadIdx.x
#define _CF const float*
#define _Z size_t
#define _FU __float_as_uint
#define _F 0xffffffffu
#define _U _Pragma("unroll")
#define NPOW {NPOW}f
#define SC0 {SC0}f
#define SEG {SEG}
#define SHR {SHR}f
#define QT {QT}f
#define LDA_S {LDA_S}f
#define NSIT {NS}
#define BLEND {BLEND}f
#define UW0 {UW0}f
#define GAM {G}f
_D _u short f2h(float x){{_u short h;asm("cvt.rn.f16.f32%0,%1;":"=h"(h):"f"(x));return h;}}_D void mma16(float*c,const _u*a,_u b0,_u b1){{asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32{{%0,%1,%2,%3}},{{%4,%5,%6,%7}},{{%8,%9}},""{{%0,%1,%2,%3}};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}}_D _u ph2(float lo,float hi){{_u h;asm("cvt.rn.f16x2.f32%0,%1,%2;":"=r"(h):"f"(hi),"f"(lo));return h;}}_D float fex2(float x){{float r;asm("ex2.approx.ftz.f32%0,%1;":"=f"(r):"f"(x));return r;}}_D float wsum(float v){{for(int o=16;o;o>>=1)v+=__shfl_xor_sync(_F,v,o);return v;}}"""

SRC = {

 "prep": r"""
_K prep(_CF _R tx,_CF _R vx,const long long*_R ty,float*_R XX,float*_R XS,int*_R cnt,_u short*_R Y16,int n,int m){int lane=_T&31,row=blockIdx.x*8+(_T>>5);if(row>=n+m)return;_CF s=row<n?tx+(_Z)row*60:vx+(_Z)(row-n)*60;bool hi=lane<28;float a=s[lane],b=hi?s[lane+32]:0.f;float nr=sqrtf(wsum(a*a+b*b));float sc=exp2f(-NPOW*log2f(fmaxf(nr,1e-6f)))*SC0;float xa=a*sc,xb=hi?b*sc:(lane==28?1.f:0.f);float*d=XX+(_Z)row*64;d[lane]=xa;d[lane+32]=xb;if(row<n){int c=(int)ty[row],seg=c*8+(blockIdx.x&7),slot=0;if(lane==0){slot=atomicAdd(cnt+seg,1);Y16[row]=(_u short)c;}slot=__shfl_sync(_F,slot,0);if(slot<SEG){float*x=XS+((_Z)seg*SEG+slot)*128;x[lane]=xa;x[lane+32]=xb;x[64+lane]=a;x[96+lane]=b;}}}""",

 "gram": r"""
_K __launch_bounds__(256)gram(_CF _R A,_CF _R Bm,int ld,int sstride,int scap,const int*_R cnt,int usecnt,float*_R OUT,float*_R CS,int usecs){__shared__ __align__(16)float As[32*72],Bs[32*72];int seg=blockIdx.y*gridDim.x+blockIdx.x,nr=usecnt?min(cnt[seg],scap):scap;if(nr<=0)return;A+=(_Z)seg*sstride;Bm+=(_Z)seg*sstride;int t=_T,w=t>>5,lane=t&31,g=lane>>2,tg=lane&3;int ri=(w>>1)*16+g,cj=(w&1)*32;float acc[16],cs=0.f;_U for(int e=0;e<16;++e)acc[e]=0.f;float4 va[2],vb[2];auto fetch=[&](int r0){_U for(int h=0;h<2;++h){int rr=(t+256*h)>>4,c4=((t+256*h)&15)*4;bool ok=r0+rr<nr;va[h]=ok?*(const float4*)(A+(_Z)(r0+rr)*ld+c4):make_float4(0.f,0.f,0.f,0.f);vb[h]=ok?*(const float4*)(Bm+(_Z)(r0+rr)*ld+c4):make_float4(0.f,0.f,0.f,0.f);}};fetch(0);for(int r0=0;r0<nr;r0+=32){_U for(int h=0;h<2;++h){int rr=(t+256*h)>>4,c4=((t+256*h)&15)*4;*(float4*)(As+rr*72+c4)=va[h];*(float4*)(Bs+rr*72+c4)=vb[h];}if(usecs){for(int rr=r0+(t>>6);rr<min(r0+32,nr);rr+=4)cs+=A[(_Z)rr*ld+64+(t&63)];}_S();if(r0+32<nr)fetch(r0+32);_U for(int ks=0;ks<4;++ks){_CF ap=As+(ks*8+tg)*72+ri;_u a0=_FU(ap[0]),a1=_FU(ap[8]);_u a2=_FU(ap[288]),a3=_FU(ap[296]);_U for(int nt=0;nt<4;++nt){_CF bp=Bs+(ks*8+tg)*72+cj+nt*8+g;_u b0=_FU(bp[0]),b1=_FU(bp[288]);asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32{%0,%1,%2,%3},{%4,%5,%6,%7},""{%8,%9},{%0,%1,%2,%3};":"+f"(acc[4*nt]),"+f"(acc[4*nt+1]),"+f"(acc[4*nt+2]),"+f"(acc[4*nt+3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}}_S();}float*o=OUT+(_Z)blockIdx.y*4096;_U for(int e=0;e<16;++e)atomicAdd(o+(ri+((e&3)>>1)*8)*64+cj+(e>>2)*8+2*tg+(e&1),acc[e]);if(usecs)atomicAdd(CS+blockIdx.y*64+(t&63),cs);}""",
 "small1": r"""
#define FULL 0xffffffffu
__device__ float wgj16(float*m,int nv){int l=_T&31,i=l>>1,h=l&1;float ldet=0.f;_U for(int k=0;k<16;++k){if(k<nv){float p=__shfl_sync(FULL,m[k&7],2*k+(k>>3));float cik=__shfl_sync(FULL,m[k&7],2*i+(k>>3));float rk[8];_U for(int q=0;q<8;++q)rk[q]=__shfl_sync(FULL,m[q],2*k+h);float inv=__frcp_rn(p);ldet+=__logf(p);_U for(int q=0;q<8;++q){int j=h*8+q;float v=m[q]-cik*rk[q]*inv;if(i==k)v=rk[q]*inv;if(j==k)v=(i==k)?inv:-cik*inv;m[q]=v;}}}return ldet;}__device__ void gj16s(float*M,int nv){int t=_T,i=t>>4,j=t&15;for(int k=0;k<nv;++k){_S();float v;if(t<256){float cik=M[i*16+k],rk=M[k*16+j],inv=__frcp_rn(M[k*17]);v=M[t]-cik*rk*inv;if(i==k)v=rk*inv;if(j==k)v=(i==k)?inv:-cik*inv;}_S();if(t<256)M[t]=v;}_S();}_K __launch_bounds__(1024)small1(_CF _R MOM,_CF _R RSUM,float*_R PAUG,float*_R LD,float*_R MU,int n){__shared__ __align__(16)float S[64*64];__shared__ __align__(16)float A[64*16],AK[64*16];__shared__ float H[16*16],K10[16*16],AA[16*16];__shared__ __align__(16)float RT[16*64],CC[64*16],CT[64*16],PI[16*16];__shared__ float mu[64],cv[16],scal[4];int t=_T,c=blockIdx.x,i=t>>4,j0=t&15;const float C=1.f-1.f/n+1e-3f;float m[4];if(i<60&&j0<15){float4 v=*(const float4*)(MOM+((_Z)c*64+i)*64+4*j0);m[0]=v.x;m[1]=v.y;m[2]=v.z;m[3]=v.w;}else{m[0]=m[1]=m[2]=m[3]=0.f;}if(t<16)cv[t]=t<10?MOM[((_Z)t*64+60)*64+60]:1.f;_S();float rc=1.f/cv[c];if(t<64)mu[t]=t<60?MOM[((_Z)c*64+60)*64+t]*rc:0.f;{int r=t>>4,j=t&15;A[t]=(r<60&&j<10)?RSUM[j*64+r]*rsqrtf(cv[j]*n):0.f;}_S();if(t<256){int a=t>>4,b=t&15;float s=0.f;for(int r=0;r<64;++r)s+=A[r*16+a]*A[r*16+b];AA[t]=s;H[t]=(a==b?1.f:0.f)-s/C;}gj16s(H,10);if(t<32){float tr=0.f;for(int e=t;e<256;e+=32)tr+=H[e]*AA[e];tr=wsum(tr);float trB=60.f/C+LDA_S/(C*C)*tr;float k=60.f/trB,b=0.5f+0.5f*k/C;scal[0]=b;scal[1]=b/(0.5f*k*LDA_S/(C*C));}_S();float b=scal[0],beta=scal[1];if(t<256){int a=t>>4,bb=t&15;K10[t]=(a<10&&bb<10)?(1.f-beta/C)*AA[t]+(a==bb?beta:0.f):(a==bb?1.f:0.f);}gj16s(K10,10);{int r=t>>4,j=t&15;float s=0.f;for(int q=0;q<10;++q)s+=A[r*16+q]*K10[q*16+j];AK[t]=s;}_S();{float ak[10];_U for(int r=0;r<10;++r)ak[r]=AK[i*16+r];_U for(int q=0;q<4;++q){int j=4*j0+q;if(i<60&&j<60){const float4*a4=(const float4*)(A+j*16);float4 x=a4[0],y=a4[1],z=a4[2];float nm=(i==j?1.f:0.f)-(ak[0]*x.x+ak[1]*x.y+ak[2]*x.z+ak[3]*x.w+ak[4]*y.x+ak[5]*y.y+ak[6]*y.z+ak[7]*y.w+ak[8]*z.x+ak[9]*z.y);m[q]=SHR*(m[q]*rc-mu[i]*mu[j])+(1.f-SHR)*nm/b;}else{m[q]=(i==j)?1.f:0.f;}}}float ldet=0.f;const float4*RT4=(const float4*)RT;
#pragma unroll 1
for(int pb=0;pb<4;++pb){bool ib=(i>>4)==pb,jb=(j0>>2)==pb;int jc=4*(j0&3);_S();if(ib)*(float4*)(RT+(i&15)*64+4*j0)=make_float4(m[0],m[1],m[2],m[3]);if(jb)*(float4*)(CC+i*16+jc)=make_float4(m[0],m[1],m[2],m[3]);_S();if(t<32){int o=(t>>1)*64+pb*16+(t&1)*8;_U float pm[8];_U for(int q=0;q<8;++q)pm[q]=RT[o+q];ldet+=wgj16(pm,16);_U for(int q=0;q<8;++q)PI[(t>>1)*16+(t&1)*8+q]=pm[q];}_S();{float s=0.f;_U for(int r=0;r<16;++r)s-=CC[i*16+r]*PI[r*16+j0];CT[i*16+j0]=s;}_S();if(jb){float4 v=*(const float4*)((ib?PI+(i&15)*16:CT+i*16)+jc);m[0]=v.x;m[1]=v.y;m[2]=v.z;m[3]=v.w;}else{const float4*cf=(const float4*)(ib?PI+(i&15)*16:CT+i*16);float k[16];_U for(int r=0;r<4;++r){float4 v=cf[r];k[4*r]=v.x;k[4*r+1]=v.y;k[4*r+2]=v.z;k[4*r+3]=v.w;}if(ib)m[0]=m[1]=m[2]=m[3]=0.f;_U for(int r=0;r<16;++r){float4 v=RT4[r*16+j0];m[0]+=k[r]*v.x;m[1]+=k[r]*v.y;m[2]+=k[r]*v.z;m[3]+=k[r]*v.w;}}}*(float4*)(S+i*64+4*j0)=make_float4(m[0],m[1],m[2],m[3]);_S();for(int e=t;e<4096;e+=blockDim.x){int r=e>>6,j=e&63;float v=0.f;if(j<60){if(r<60)v=S[e];else if(r==60){for(int q=0;q<60;++q)v-=mu[q]*S[q*64+j];}}PAUG[(_Z)r*640+c*64+j]=v;}if(t<64)MU[c*64+t]=mu[t];if(t==0)LD[c]=ldet;}""",
 "fisher": r"""
_K fisher(_CF _R XX,_CF _R MU,_CF _R LD,float*_R JB,float*_R AB,int R){int lane=_T&31,r=blockIdx.x*8+(_T>>5);if(r>=R)return;float x0=XX[(_Z)r*64+lane],x1=XX[(_Z)r*64+32+lane];if(lane>=28)x1=0.f;float j0[10],j1[10],lg[10],mx=-1e30f;_U for(int c=0;c<10;++c){j0[c]=JB[(_Z)r*640+c*64+lane];j1[c]=JB[(_Z)r*640+c*64+32+lane];float m=wsum((x0-MU[c*64+lane])*j0[c]+(x1-MU[c*64+32+lane])*j1[c]);lg[c]=-0.5f*QT*(m+LD[c]);mx=fmaxf(mx,lg[c]);}float z=0.f;_U for(int c=0;c<10;++c){lg[c]=__expf(lg[c]-mx);z+=lg[c];}float k0=0.f,k1=0.f;_U for(int c=0;c<10;++c){float p=lg[c]/z;AB[((_Z)r*10+c)*64+lane]=p*j0[c];AB[((_Z)r*10+c)*64+32+lane]=p*j1[c];k0+=p*j0[c];k1+=p*j1[c];}size_t o=((_Z)R*10+r)*64;AB[o+lane]=-k0;AB[o+32+lane]=-k1;JB[o+lane]=k0;JB[o+32+lane]=k1;}""",

 "small2": r"""
_D int swh(int r,int wc){return(r<<5)+(wc^((r&7)<<2));}template<int NX>_D void mmh(const _u*X0,const _u*X1,const _u*Y,float(*c)[16],int ra,int cb,int g,int tg){_U for(int x=0;x<NX;++x)_U for(int e=0;e<16;++e)c[x][e]=0.f;_U for(int ks=0;ks<4;++ks){int w0=ks*8+tg;_u b[4][2];_U for(int nt=0;nt<4;++nt){int rb=cb+nt*8+g;b[nt][0]=Y[swh(rb,w0)];b[nt][1]=Y[swh(rb,w0+4)];}_U for(int x=0;x<NX;++x){const _u*X=x?X1:X0;_u a[4]={X[swh(ra,w0)],X[swh(ra+8,w0)],X[swh(ra,w0+4)],X[swh(ra+8,w0+4)]};_U for(int nt=0;nt<4;++nt)mma16(c[x]+4*nt,a,b[nt][0],b[nt][1]);}}}__device__ float bsum8(float v,float*red){v=wsum(v);_S();if((_T&31)==0)red[_T>>5]=v;_S();float s=0.f;_U for(int w=0;w<8;++w)s+=red[w];_S();return s;}_K __launch_bounds__(256)small2(_CF _R FM,float*_R U){__shared__ __align__(16)_u SM[3*2048];_u*Ys=SM,*Zs=SM+2048,*Ts=SM+4096;float*red=(float*)Ts;int t=_T,w=t>>5,lane=t&31,g=lane>>2,tg=lane&3;int ra=(w>>1)*16+g,cb=(w&1)*32;int ri[16],ci[16],wd[8];float a[16],sq[16],o[2][16];_U for(int e=0;e<16;++e){ri[e]=ra+(((e&3)>>1)<<3);ci[e]=cb+(e>>2)*8+2*tg+(e&1);a[e]=FM[ri[e]*64+ci[e]];}_U for(int p=0;p<8;++p)wd[p]=swh(ri[2*p],ci[2*p]>>1);
#define EYE(e) ((ri[e] == ci[e] && ri[e] < 60) ? 1.f : 0.f)
#define PUT(M, v) _Pragma("unroll") for (int p = 0; p < 8; ++p) M[wd[p]] = ph2(v(2 * p), v(2 * p + 1));
for(int stage=0;stage<2;++stage){float ss=0.f;_U for(int e=0;e<16;++e)ss+=a[e]*a[e];float inv=rsqrtf(bsum8(ss,red));
#define VA(e) (a[e] * inv)
PUT(Ys,VA)PUT(Zs,EYE)_S();for(int it=0;it<NSIT;++it){mmh<1>(Zs,Zs,Ys,o,ra,cb,g,tg);
#define VT(e) (1.5f * EYE(e) - 0.5f * o[0][e])
PUT(Ts,VT)_S();mmh<2>(Ys,Zs,Ts,o,ra,cb,g,tg);_S();
#define V0(e) (o[0][e])
#define V1(e) (o[1][e])
PUT(Ys,V0)PUT(Zs,V1)_S();}_U for(int e=0;e<16;++e){a[e]=o[0][e];if(stage==0)sq[e]=a[e];}_S();}
#define VS(e) (sq[e])
#define VF(e) (a[e])
PUT(Ys,VS)PUT(Zs,VF)_S();mmh<1>(Ys,Ys,Zs,o,ra,cb,g,tg);_S();float*F32=(float*)SM;_U for(int e=0;e<16;++e)F32[ri[e]*64+ci[e]]=o[0][e];_S();float trc=0.f;_U for(int e=0;e<16;++e){o[0][e]+=F32[ci[e]*64+ri[e]];trc+=EYE(e)*o[0][e];}float trm=bsum8(trc,red);float sc=UW0*(1.f-BLEND)*60.f/trm,di=(1.f-UW0)+UW0*BLEND;_U for(int e=0;e<16;++e)U[ri[e]*64+ci[e]]=sc*o[0][e]+di*EYE(e);}""",
 "feat1": r"""
_K feat1(_CF _R XX,_CF _R W,const long long*_R ty,_u short*_R KH,float*_R LQ,float*_R SUMS,int n,int m){__shared__ float red[3][8];int w=_T>>5,lane=_T&31,row=blockIdx.x*8+w;float s0=0.f,s1=0.f,s2=0.f;if(row<n+m){size_t o=(_Z)row*64;float x0=XX[o+lane],x1=lane<28?XX[o+32+lane]:0.f;float q2=fmaxf(wsum(W[o+lane]*x0+W[o+32+lane]*x1),1e-12f);float lq=0.5f*logf(q2),iq=rsqrtf(q2);if(row<n){KH[o+lane]=f2h(x0*iq);KH[o+32+lane]=f2h(lane<28?x1*iq:(lane==28?lq:(lane==29?lq*lq:0.f)));s0=q2;s1=lq;s2=lq*lq;}else if(lane==0){LQ[row-n]=lq;}}if(lane==0){red[0][w]=s0;red[1][w]=s1;red[2][w]=s2;}_S();if(_T<3){float s=0.f;for(int q=0;q<8;++q)s+=red[_T][q];atomicAdd(SUMS+_T,s);}}""",

 "feat2": r"""
_K feat2(_CF _R QW,_CF _R LQ,_CF _R SUMS,_u short*_R QH,int n,int m){int lane=_T&31,r=blockIdx.x*8+(_T>>5);if(r>=m)return;float pm=SUMS[0]/n,e1=SUMS[1]/n,e2=SUMS[2]/n;float h=0.5f*logf(pm);float s2=1.f/(1.f+0.25f*(e2-2.f*h*e1+h*h));float c2=0.25f*pm*s2;float lq=LQ[r];float f=2.f*GAM*pm*s2*__expf(-lq)*1.4426950409f;size_t o=(_Z)r*64;QH[o+lane]=f2h(f*QW[o+lane]);float v=lane<28?f*QW[o+32+lane]:(lane==28?2.885390082f*GAM*c2*lq:(lane==29?-1.4426950409f*GAM*c2:0.f));QH[o+32+lane]=f2h(v);}""",
 "parzen": r"""
_D _u pex2(float lo,float hi){_u h,r;asm("cvt.rn.f16x2.f32%0,%1,%2;":"=r"(h):"f"(hi),"f"(lo));asm("ex2.approx.f16x2%0,%1;":"=r"(r):"r"(h));return r;}_D void cpa16(void*dst,const void*src,int bytes){_u sa=(_u)__cvta_generic_to_shared(dst);asm volatile("cp.async.cg.shared.global[%0],[%1],16,%2;"::"r"(sa),"l"(src),"r"(bytes));}
#define KS 72
_K __launch_bounds__(128)parzen(const _u*_R Q,const _u*_R Kg,const _u*_R Y2,float*_R ACC,float*_R MX,int m,int n,int nper){__shared__ __align__(16)_u short Ks[3][32*KS];int t=_T,w=t>>5,lane=t&31,g=lane>>2,tg=lane&3;int row0=blockIdx.x*128+w*32,sp=blockIdx.y;int k0=sp*nper,kend=min(n,k0+nper),nb=(kend-k0+31)>>5;_u qf[2][4][4];_U for(int mt=0;mt<2;++mt){int r=row0+mt*16+g;_U for(int ks=0;ks<4;++ks){qf[mt][ks][0]=r<m?Q[r*32+ks*8+tg]:0u;qf[mt][ks][1]=r+8<m?Q[(r+8)*32+ks*8+tg]:0u;qf[mt][ks][2]=r<m?Q[r*32+ks*8+4+tg]:0u;qf[mt][ks][3]=r+8<m?Q[(r+8)*32+ks*8+4+tg]:0u;}}float acc[2][2][4],mr[2][2];_U for(int mt=0;mt<2;++mt){mr[mt][0]=mr[mt][1]=-1e30f;_U for(int e=0;e<8;++e)acc[mt][e>>2][e&3]=0.f;}auto load=[&](int buf,int kb){_U for(int c=t;c<256;c+=128){int kr=c>>3,part=c&7,key=kb+kr;cpa16(&Ks[buf][kr*KS+part*8],Kg+(_Z)min(key,n-1)*32+part*4,key<kend?16:0);}asm volatile("cp.async.commit_group;");};load(0,k0);if(nb>1)load(1,k0+32);for(int b=0;b<nb;++b){int kb=k0+b*32;if(b+1<nb)asm volatile("cp.async.wait_group 1;");else asm volatile("cp.async.wait_group 0;");_S();if(b+2<nb)load((b+2)%3,kb+64);const _u short*Kt=Ks[b%3];float s[2][4][4];_U for(int e=0;e<32;++e)s[e>>4][(e>>2)&3][e&3]=0.f;_u kbase=(_u)__cvta_generic_to_shared(Kt+((lane>>4)*8+(lane&7))*KS+((lane>>3)&1)*8);_U for(int ks=0;ks<4;++ks){_U for(int np=0;np<2;++np){_u b[4];asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16{%0,%1,%2,%3},[%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(kbase+(np*16*KS+ks*16)*2));mma16(s[0][2*np],qf[0][ks],b[0],b[1]);mma16(s[1][2*np],qf[1][ks],b[0],b[1]);mma16(s[0][2*np+1],qf[0][ks],b[2],b[3]);mma16(s[1][2*np+1],qf[1][ks],b[2],b[3]);}}if(kb+32>kend){_U for(int e=0;e<32;++e)if(kb+((e>>2)&3)*8+2*tg+(e&1)>=kend)s[e>>4][(e>>2)&3][e&3]=-1e30f;}_u lb[2][2];_U for(int j=0;j<2;++j){lb[j][0]=Y2[(kb>>1)+8*j+tg];lb[j][1]=Y2[(kb>>1)+8*j+4+tg];}_U for(int mt=0;mt<2;++mt){_U for(int hh=0;hh<2;++hh){float mx=mr[mt][hh];_U for(int nt=0;nt<4;++nt)mx=fmaxf(mx,fmaxf(s[mt][nt][2*hh],s[mt][nt][2*hh+1]));mx=fmaxf(mx,__shfl_xor_sync(_F,mx,1));mx=fmaxf(mx,__shfl_xor_sync(_F,mx,2));float sc=fex2(mr[mt][hh]-mx);mr[mt][hh]=mx;acc[mt][0][2*hh]*=sc;acc[mt][0][2*hh+1]*=sc;acc[mt][1][2*hh]*=sc;acc[mt][1][2*hh+1]*=sc;}_U for(int j=0;j<2;++j){_u a[4];a[0]=pex2(s[mt][2*j][0]-mr[mt][0],s[mt][2*j][1]-mr[mt][0]);a[1]=pex2(s[mt][2*j][2]-mr[mt][1],s[mt][2*j][3]-mr[mt][1]);a[2]=pex2(s[mt][2*j+1][0]-mr[mt][0],s[mt][2*j+1][1]-mr[mt][0]);a[3]=pex2(s[mt][2*j+1][2]-mr[mt][1],s[mt][2*j+1][3]-mr[mt][1]);_U for(int ct=0;ct<2;++ct){_u cls=(ct*8+g)*0x10001u;mma16(acc[mt][ct],a,__vcmpeq2(lb[j][0],cls)&0x3C003C00u,__vcmpeq2(lb[j][1],cls)&0x3C003C00u);}}}}_U for(int mt=0;mt<2;++mt){_U for(int hh=0;hh<2;++hh){int r=row0+mt*16+g+8*hh;if(r<m){if(tg==0)MX[(_Z)r*gridDim.y+sp]=mr[mt][hh];float*o=ACC+((_Z)r*gridDim.y+sp)*16+2*tg;*(float2*)o=make_float2(acc[mt][0][2*hh],acc[mt][0][2*hh+1]);*(float2*)(o+8)=make_float2(acc[mt][1][2*hh],acc[mt][1][2*hh+1]);}}}}""",
 "vote": r"""
_K vote(_CF _R ACC,_CF _R MX,long long*_R out,int m,int S){int t=blockIdx.x*blockDim.x+_T,r=t/S,sp=t%S;bool ok=r<m;float mx=ok?MX[t]:-1e30f,M=mx;for(int o=1;o<S;o<<=1)M=fmaxf(M,__shfl_xor_sync(_F,M,o));float w=ok?fex2(mx-M):0.f,s[10];const float4*a=(const float4*)(ACC+(_Z)(ok?t:0)*16);float4 x=a[0],y=a[1],z=a[2];s[0]=x.x;s[1]=x.y;s[2]=x.z;s[3]=x.w;s[4]=y.x;s[5]=y.y;s[6]=y.z;s[7]=y.w;s[8]=z.x;s[9]=z.y;_U for(int c=0;c<10;++c){s[c]*=w;for(int o=1;o<S;o<<=1)s[c]+=__shfl_xor_sync(_F,s[c],o);}if(ok&&sp==0){int b=0;_U for(int c=1;c<10;++c)if(s[c]>s[b])b=c;out[r]=b;}}""",
}

def _kernels():
 if not _K:

  from concurrent.futures import ThreadPoolExecutor

  from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

  hdr = HDR.format(SC0=60 ** (P["NPOW"] / 2), **P)
  with ThreadPoolExecutor(len(SRC)) as pool:
   bins = list(pool.map(lambda kv: _nvrtc_compile(hdr + kv[1], kv[0], nvcc_options=["--no-cache"])[0], SRC.items()))
  for name, binary in zip(SRC, bins):
   _K.update(_cuda_load_module(binary, [name]))
 return _K

def _buffers(n, m, dev):
 f32 = dict(device=dev, dtype=torch.float32)
 R = P["R"]
 ws = torch.zeros(45824, **f32)
 return dict(ws=ws, MOM=ws[:40960].view(10, 64, 64), RSUM=ws[40960:41600], FM=ws[41600:45696].view(64, 64),
    SUMS=ws[45696:45712], cnt=ws[45728:45808].view(torch.int32),
    XS=torch.empty(80 * P["SEG"], 128, **f32), XX=torch.empty(n + m, 64, **f32), PAUG=torch.empty(64, 640, **f32), LD=torch.empty(16, **f32),
    MU=torch.empty(10, 64, **f32), JB=torch.empty(R * 11, 64, **f32), AB=torch.empty(R * 11, 64, **f32),
    U=torch.empty(64, 64, **f32),
    KH=torch.empty(n, 64, device=dev, dtype=torch.float16),
    QH=torch.empty(m, 64, device=dev, dtype=torch.float16), W=torch.empty(n + m, 64, **f32),
    LQ=torch.empty(m, **f32), PRED=torch.empty(m, device=dev, dtype=torch.int64),
    Y16=torch.full((n + 64,), -1, device=dev, dtype=torch.int16),
    ACC=torch.empty(P["S"] * m * 16, **f32), MX=torch.empty(P["S"] * m, **f32))

def run(train_x, train_y, test_x, B):
 K = _kernels()
 n, m, R = train_x.shape[0], test_x.shape[0], P["R"]
 B["ws"].zero_()
 K["prep"](grid=((n + m + 7) // 8, 1, 1), block=(256, 1, 1),
     args=[train_x, test_x, train_y, B["XX"], B["XS"], B["cnt"], B["Y16"], n, m])
 SEG = P["SEG"]
 K["gram"](grid=(8, 10, 1), block=(256, 1, 1),
     args=[B["XS"], B["XS"], 128, SEG * 128, SEG, B["cnt"], 1, B["MOM"], B["RSUM"], 1])
 K["small1"](grid=(10, 1, 1), block=(1024, 1, 1), args=[B["MOM"], B["RSUM"], B["PAUG"], B["LD"], B["MU"], n])
 torch.mm(B["XX"][:R], B["PAUG"], out=B["JB"][:R * 10].view(R, 640))
 K["fisher"](grid=((R + 7) // 8, 1, 1), block=(256, 1, 1), args=[B["XX"], B["MU"], B["LD"], B["JB"], B["AB"], R])
 rs = R * 11 // 128
 K["gram"](grid=(128, 1, 1), block=(256, 1, 1), args=[B["AB"], B["JB"], 64, rs * 64, rs, B["cnt"], 0, B["FM"], B["FM"], 0])
 K["small2"](grid=(1, 1, 1), block=(256, 1, 1), args=[B["FM"], B["U"]])
 torch.mm(B["XX"], B["U"], out=B["W"])
 K["feat1"](grid=((n + m + 7) // 8, 1, 1), block=(256, 1, 1),
      args=[B["XX"], B["W"], train_y, B["KH"], B["LQ"], B["SUMS"], n, m])
 K["feat2"](grid=((m + 7) // 8, 1, 1), block=(256, 1, 1), args=[B["W"][n:], B["LQ"], B["SUMS"], B["QH"], n, m])
 S = P["S"]
 nper = (n + 32 * S - 1) // (32 * S) * 32
 K["parzen"](grid=((m + 127) // 128, S, 1), block=(128, 1, 1),
    args=[B["QH"], B["KH"], B["Y16"], B["ACC"], B["MX"], m, n, nper])
 K["vote"](grid=((m * S + 255) // 256, 1, 1), block=(256, 1, 1), args=[B["ACC"], B["MX"], B["PRED"], m, S])
 return B["PRED"]

def parzen_d1(train_x, train_y, test_x):
 hit = _G.get((train_x.data_ptr(), train_y.data_ptr(), test_x.data_ptr(), len(train_x), len(test_x)))
 if hit:
  return hit()
 key = (tuple(train_x.shape), tuple(test_x.shape), str(train_x.device))
 if key not in _G:
  torch.backends.cuda.matmul.allow_tf32 = True
  static = [train_x, train_y, test_x]
  B = _buffers(train_x.shape[0], test_x.shape[0], train_x.device)
  side = torch.cuda.Stream()
  side.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(side):
   for _ in range(2):
    run(*static, B)
  torch.cuda.current_stream().wait_stream(side)
  graph = torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   out = run(*static, B)
  _G[key] = (graph, static, out, B)
  _G[(*(x.data_ptr() for x in static), len(train_x), len(test_x))] = lambda: (graph.replay(), out)[1]
  gc.collect()
  gc.freeze()
  for _ in range(WARM):
   graph.replay()
  torch.cuda.synchronize()
 graph, static, out, _ = _G[key]
 for buf, x in zip(static, (train_x, train_y, test_x)):
  if buf.data_ptr() != x.data_ptr():
   buf.copy_(x)
 graph.replay()
 return out
