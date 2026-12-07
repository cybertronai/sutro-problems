"""MNIST difficulty 2: matrix-free Flash-RBF Fisher-PCG in a closed-form learned metric.
No backprop, no Triton; one CUDA graph of cuBLAS/cuSOLVER ops and NVRTC tensor-core kernels.
Credits: @spartanhaden, @sigkillme0 (#125), @sjbaebae, @islamborghini, @brunosag.
"""
import gc
import math
import torch
torch.backends.cuda.matmul.allow_tf32=True
P={"NPOW":0.6,"LDA_S":3.0,"SHR":0.7,"QT":0.15,"R":2048,"UW0":0.8,"UW1":0.196,"NS":4,"BLEND":0.02,"KPC":24,"NHARD":4096,"GAM":0.02,"RIDGE":0.1,"JIT":1e-4,"STEPS":5,"SEG":208,"SMV":12,}
WARM=160
_G={}
_K={}
HDR=r"""
#define _K extern "C" __global__ void
#define _D __device__ __forceinline__
#define _q unsigned short
#define _u unsigned
#define _4 float4
#define _f float
#define _i int
#define _v void
#define _c const
#define _R __restrict__
#define _4c _c _4*
#define _h _c _q*_R
#define _H _q*_R
#define _O _c _u*_R
#define _C _c _f*_R
#define _F _f*_R
#define _J _c _i*_R
#define _I _i*_R
#define _Y 0xffffffffu
#define _x(v,o) __shfl_xor_sync(_Y,v,o)
#define _s(v,o) __shfl_sync(_Y,v,o)
#define _G __cvta_generic_to_shared
#define _V asm volatile
#define _S __syncthreads
#define _T threadIdx.x
#define _X blockIdx.x
#define _Q __shared__
#define _E __align__(16)
#define _B __launch_bounds__
#define _A atomicAdd
#define _M fmaxf
#define _P __float_as_uint
#define _r return
#define _U _Pragma("unroll")
#define _L(i,n) for(_i i=0;i<(n);++i)
#define _W(N) _i l=_T&31,r=_X*8+(_T>>5);if(r>=(N))_r;
#define _Z _i c=_T&15,i0=(_X*16+(_T>>4))*4;
#define NPOW {NPOW}f
#define SC0 {SC0}f
#define SEG {SEG}
#define SHR {SHR}f
#define QT {QT}f
#define LDA_S {LDA_S}f
#define KPC {KPC}
#define LM {LM}
#define NH {NHARD}
#define GAM {GAM}f
#define KS0 {KS0}f
#define RDG {RIDGE}f
#define JIT {JIT}f
_D _q f2h(_f x){{_q h;asm("cvt.rn.f16.f32%0,%1;":"=h"(h):"f"(x));_r h;}}_D _f h2f(_q h){{_f x;asm("cvt.f32.f16%0,%1;":"=f"(x):"h"(h));_r x;}}_D _v mma16(_f*c,_c _u*a,_u b0,_u b1){{_V("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32{{%0,%1,%2,%3}},{{%4,%5,%6,%7}},{{%8,%9}},{{%0,%1,%2,%3}};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}}_D _f wsum(_f v){{for(_i o=16;o;o>>=1)v+=_x(v,o);_r v;}}_D _v wmax(_f&v,_i&b){{for(_i o=16;o;o>>=1){{_f ov=_x(v,o);_i ob=_x(b,o);if(ov>v||(ov==v&&ob<b)){{v=ov;b=ob;}}}}}}_D _v prbf(_f z0,_f z1,_i l,_q*H,_f*N,_i sl){{_q h0=f2h(z0*KS0),h1=f2h(z1*KS0);_f q0=h2f(h0),q1=h2f(h1),qn=-0.5f*wsum(q0*q0+q1*q1);H[sl*64+l]=h0;H[sl*64+32+l]=h1;if(l==0)N[sl]=qn;}}"""
SRC=[(("prep","fisher"),r"""
_K prep(_C tx,_C vx,_c long long*_R ty,_F XX,_F XS,_I cnt,_H Y,_I SD,_i n,_i m){_W(n+m)_c _f*s=r<n?tx+r*60:vx+(r-n)*60;_f a=s[l],b=l<28?s[l+32]:0.f;_f sc=exp2f(-NPOW*log2f(_M(sqrtf(wsum(a*a+b*b)),1e-6f)))*SC0;_f xa=a*sc,xb=l<28?b*sc:(l==28?1.f:0.f);XX[r*64+l]=xa;XX[r*64+32+l]=xb;if(r<n){_i c=(_i)ty[r],sb=_X&7,sg=c*8+sb,sl=0;if(l==0){sl=_A(cnt+sg,1);Y[r]=(_q)c;if(sl<(KPC/8))SD[c*KPC+sb*(KPC/8)+sl]=r;}sl=_s(sl,0);if(sl<SEG){_f*x=XS+(sg*SEG+sl)*128;x[l]=xa;x[l+32]=xb;x[64+l]=a;x[96+l]=b;}}}_K fisher(_C XX,_C MU,_C LD,_F JB,_F AB,_i R){_W(R)_f x0=XX[r*64+l],x1=l<28?XX[r*64+32+l]:0.f,j0[10],j1[10],lg[10],mx=-1e30f;_U _L(c,10){j0[c]=JB[r*640+c*64+l];j1[c]=JB[r*640+c*64+32+l];lg[c]=-0.5f*QT*(wsum((x0-MU[c*64+l])*j0[c]+(x1-MU[c*64+32+l])*j1[c])+LD[c]);mx=_M(mx,lg[c]);}_f z=0.f,k0=0.f,k1=0.f;_U _L(c,10){lg[c]=__expf(lg[c]-mx);z+=lg[c];}_U _L(c,10){_f p=lg[c]/z;AB[(r*10+c)*64+l]=p*j0[c];AB[(r*10+c)*64+32+l]=p*j1[c];k0+=p*j0[c];k1+=p*j1[c];}_i o=(R*10+r)*64;AB[o+l]=-k0;AB[o+32+l]=-k1;JB[o+l]=k0;JB[o+32+l]=k1;}"""),(("gram",),r"""
_K _B(256)gram(_C A,_C Bm,_i ld,_i ss,_i sc,_J cnt,_i uc,_F OUT,_F CS,_i ucs){_Q _E _f As[32*72],Bs[32*72];_i sg=blockIdx.y*gridDim.x+_X,nr=uc?min(cnt[sg],sc):sc;if(nr<=0)_r;A+=sg*ss;Bm+=sg*ss;_i t=_T,w=t>>5,l=t&31,g=l>>2,tg=l&3,ri=(w>>1)*16+g,cj=(w&1)*32;_f ac[16],cs=0.f;_U _L(e,16)ac[e]=0.f;_4 va[2],vb[2],z4=make_float4(0.f,0.f,0.f,0.f);auto ft=[&](_i r0){_U _L(h,2){_i rr=(t+256*h)>>4,c4=((t+256*h)&15)*4;bool ok=r0+rr<nr;va[h]=ok?*(_4c)(A+(r0+rr)*ld+c4):z4;vb[h]=ok?*(_4c)(Bm+(r0+rr)*ld+c4):z4;}};ft(0);for(_i r0=0;r0<nr;r0+=32){_U _L(h,2){_i rr=(t+256*h)>>4,c4=((t+256*h)&15)*4;*(_4*)(As+rr*72+c4)=va[h];*(_4*)(Bs+rr*72+c4)=vb[h];}if(ucs)for(_i rr=r0+(t>>6);rr<min(r0+32,nr);rr+=4)cs+=A[rr*ld+64+(t&63)];_S();if(r0+32<nr)ft(r0+32);_U _L(ks,4){_c _f*ap=As+(ks*8+tg)*72+ri;_u a0=_P(ap[0]),a1=_P(ap[8]),a2=_P(ap[288]),a3=_P(ap[296]);_U _L(nt,4){_c _f*bp=Bs+(ks*8+tg)*72+cj+nt*8+g;_u b0=_P(bp[0]),b1=_P(bp[288]);_V("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(ac[4*nt]),"+f"(ac[4*nt+1]),"+f"(ac[4*nt+2]),"+f"(ac[4*nt+3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}}_S();}_f*o=OUT+blockIdx.y*4096;_U _L(e,16)_A(o+(ri+((e&3)>>1)*8)*64+cj+(e>>2)*8+2*tg+(e&1),ac[e]);if(ucs)_A(CS+blockIdx.y*64+(t&63),cs);}"""),(("small1",),r"""
__device__ _f wgj16(_f*m){_i l=_T&31,i=l>>1,h=l&1;_f ld=0.f;_U _L(k,16){_f p=_s(m[k&7],2*k+(k>>3));_f cik=_s(m[k&7],2*i+(k>>3)),rk[8],iv=__frcp_rn(p);_U _L(q,8)rk[q]=_s(m[q],2*k+h);ld+=__logf(p);_U _L(q,8){_i j=h*8+q;_f v=m[q]-cik*rk[q]*iv;m[q]=j==k?(i==k?iv:-cik*iv):(i==k?rk[q]*iv:v);}}_r ld;}__device__ _v gj16s(_f*M){_i t=_T,i=t>>4,j=t&15;_L(k,10){_S();_f v=0.f;if(t<256){_f cik=M[i*16+k],rk=M[k*16+j],iv=__frcp_rn(M[k*17]);v=j==k?(i==k?iv:-cik*iv):(i==k?rk*iv:M[t]-cik*rk*iv);}_S();if(t<256)M[t]=v;}_S();}_K _B(1024)small1(_C MO,_C RS,_F PG,_F LD,_F MU,_F BM,_i n){_Q _E _f S[4096],A[1024],AK[1024],RT[1024],CC[1024],CT[1024];_Q _f H[256],K10[256],AA[256],PI[256],mu[64],cv[16],sc[4];_i t=_T,c=_X,i=t>>4,j0=t&15;_c _f C=1.f-1.f/n+1e-3f;_f m[4]={0.f,0.f,0.f,0.f};if(i<60&&j0<15)*(_4*)m=*(_4c)(MO+(c*64+i)*64+4*j0);if(t<16)cv[t]=t<10?MO[(t*64+60)*64+60]:1.f;_S();_f rc=1.f/cv[c];if(t<64)mu[t]=t<60?MO[(c*64+60)*64+t]*rc:0.f;A[t]=(i<60&&j0<10)?RS[j0*64+i]*rsqrtf(cv[j0]*n):0.f;_S();if(t<256){_i a=t>>4,b=t&15;_f s=0.f;_L(r,64)s+=A[r*16+a]*A[r*16+b];AA[t]=s;H[t]=(a==b?1.f:0.f)-s/C;}gj16s(H);if(t<32){_f tr=0.f;for(_i e=t;e<256;e+=32)tr+=H[e]*AA[e];_f k=60.f/(60.f/C+LDA_S/(C*C)*wsum(tr)),b=0.5f+0.5f*k/C;sc[0]=b;sc[1]=b/(0.5f*k*LDA_S/(C*C));sc[2]=k;}_S();_f b=sc[0],bt=sc[1],ksc=sc[2];if(c==0){_f s=0.f;_L(q,10)s+=A[i*16+q]*H[q*16+j0];AK[t]=s;_S();_U _L(q,4){_i j2=4*j0+q;_f d=0.f;if(i<60&&j2<60){_L(r2,10)d+=AK[i*16+r2]*A[j2*16+r2];d=ksc*((i==j2?1.f/C:0.f)+(LDA_S/(C*C))*d);}BM[i*64+j2]=d;}_S();}if(t<256){_i a=t>>4,bb=t&15;K10[t]=(a<10&&bb<10)?(1.f-bt/C)*AA[t]+(a==bb?bt:0.f):(a==bb?1.f:0.f);}gj16s(K10);{_f s=0.f;_L(q,10)s+=A[i*16+q]*K10[q*16+j0];AK[t]=s;}_S();_U _L(q,4){_i j=4*j0+q;if(i<60&&j<60){_f d=0.f;_L(r,10)d+=AK[i*16+r]*A[j*16+r];m[q]=SHR*(m[q]*rc-mu[i]*mu[j])+(1.f-SHR)*((i==j?1.f:0.f)-d)/b;}else m[q]=i==j?1.f:0.f;}_f ld=0.f;_4c RT4=(_4c)RT;
#pragma unroll 1
_L(pb,4){bool ib=(i>>4)==pb,jb=(j0>>2)==pb;_i jc=4*(j0&3);_S();if(ib)*(_4*)(RT+(i&15)*64+4*j0)=*(_4*)m;if(jb)*(_4*)(CC+i*16+jc)=*(_4*)m;_S();if(t<32){_i o=(t>>1)*64+pb*16+(t&1)*8;_f pm[8];_U _L(q,8)pm[q]=RT[o+q];ld+=wgj16(pm);_U _L(q,8)PI[(t>>1)*16+(t&1)*8+q]=pm[q];}_S();{_f s=0.f;_L(r,16)s-=CC[i*16+r]*PI[r*16+j0];CT[i*16+j0]=s;}_S();_c _f*cf=ib?PI+(i&15)*16:CT+i*16;if(jb)*(_4*)m=*(_4c)(cf+jc);else{if(ib)m[0]=m[1]=m[2]=m[3]=0.f;_U _L(r,16){_4 v=RT4[r*16+j0];_f kr=cf[r];m[0]+=kr*v.x;m[1]+=kr*v.y;m[2]+=kr*v.z;m[3]+=kr*v.w;}}}*(_4*)(S+i*64+4*j0)=*(_4*)m;_S();for(_i e=t;e<4096;e+=1024){_i r=e>>6,j=e&63;_f v=0.f;if(j<60){if(r<60)v=S[e];else if(r==60){_L(q,60)v-=mu[q]*S[q*64+j];}}PG[r*640+c*64+j]=v;}if(t<64)MU[c*64+t]=mu[t];if(t==0)LD[c]=ld;}"""),(("f1","f2","ly1","cf","mh","ht","cp"),r"""
_K f1(_F A,_F L,_F S,_i n,_i m){_Q _f rd[3][8];_i w=_T>>5,l=_T&31,r=_X*8+w;_f s0=0.f,s1=0.f,s2=0.f;if(r<n+m){_i o=r*64;_f a0=A[o+l],a1=l<28?A[o+32+l]:0.f;_f q2=_M(wsum(a0*a0+a1*a1),1e-12f),iq=rsqrtf(q2),lq=0.5f*logf(q2);A[o+l]=a0*iq;if(l<28)A[o+32+l]=a1*iq;if(l==0)L[r]=lq;if(r<n){s0=q2;s1=lq;s2=lq*lq;}}if(l==0){rd[0][w]=s0;rd[1][w]=s1;rd[2][w]=s2;}_S();if(_T<3){_f s=0.f;_L(q,8)s+=rd[_T][q];_A(S+_T,s);}}_K f2(_C A,_C L,_C S,_F Z,_H ZH,_F ZN,_H QH,_F QN,_i n,_i m){_W(n+m)_f pm=S[0]/n,e1=S[1]/n,e2=S[2]/n,h=0.5f*logf(pm);_f sd=sqrtf(pm)*rsqrtf(1.f+0.25f*(e2-2.f*h*e1+h*h));_i o=r*64;_f z0=A[o+l]*sd,z1=l<28?A[o+32+l]*sd:(l==28?(L[r]-h)*0.5f*sd:0.f);if(r<n){_f zn=wsum(z0*z0+z1*z1);Z[o+l]=z0;Z[o+32+l]=z1;ZH[o+l]=f2h(z0);ZH[o+32+l]=f2h(z1);if(l==0)ZN[r]=zn;}else prbf(z0,z1,l,QH,QN,r-n);}_K ly1(_C SC,_C CN,_C Z,_h Y,_F CS,_I CC,_i n){_W(n)_i k0=(_i)Y[r]*KPC,b=l;_f v=l<KPC?SC[r*LM+k0+l]-0.5f*CN[k0+l]:-1e30f;wmax(v,b);_i id=k0+b;_A(CS+id*64+l,Z[r*64+l]);if(l<29)_A(CS+id*64+32+l,Z[r*64+32+l]);if(l==0)_A(CC+id,1);}_K cf(_C S,_J C,_C F,_J SD,_F O,_H OH,_F ON,_F O3,_H PL,_F W,_F SW,_i md){_W(LM)_i c=C[r],fr=md?r:SD[r],sl=md?(NH+r):r,o=sl*64;_f v0=c>0?S[r*64+l]/c:F[fr*64+l];_f v1=l<29?(c>0?S[r*64+32+l]/c:F[fr*64+32+l]):0.f,n2=wsum(v0*v0+v1*v1);O[o+l]=v0;O[o+32+l]=v1;if(md){prbf(v0,v1,l,OH,ON,sl);if(l==0){O3[sl]=n2;PL[sl]=(_q)(r/KPC);W[sl]=c;SW[sl]=sqrtf(c);}}else{OH[o+l]=f2h(v0);OH[o+32+l]=f2h(v1);if(l==0)O3[sl]=n2;}}_K mh(_C SC,_C CN,_C ZN,_h Y,_H RB,_H RJ,_I H,_i n){_W(n)_i k0=(_i)Y[r]*KPC,oa=k0;_f om=-1e30f,xm=-1e30f;for(_i k=l;k<LM;k+=32){_f v=SC[r*LM+k]-0.5f*CN[k];if(k>=k0&&k<k0+KPC){if(v>om||(v==om&&k<oa)){om=v;oa=k;}}else xm=_M(xm,v);}wmax(om,oa);for(_i o=16;o;o>>=1)xm=_M(xm,_x(xm,o));if(l==0){_i b=min(1023,max(0,(_i)(((om-xm)/_M(ZN[r]-om-xm,1e-6f)+1.f)*511.5f)));RB[r]=(_q)b;RJ[r]=(_q)oa;_A(H+b,1);}}_K ht(_J H,_I MT){if(_T==0){_i a=0,b=1023;_L(i,1024){if(a+H[i]>=NH){b=i;break;}a+=H[i];}MT[0]=b;MT[1]=NH-a;MT[2]=0;MT[3]=0;}}_K cp(_C Z,_C ZN,_h Y,_h RB,_h RJ,_I MT,_F P,_H PH,_F PN,_F P3,_H PL,_F W,_F SW,_F QS,_I QC,_i n){_W(n)_i ih=0,sl=0,c=0;if(l==0){_i b=(_i)RB[r],bs=MT[0];ih=b<bs||(b==bs&&_A(MT+2,1)<MT[1]);sl=ih?_A(MT+3,1):(_i)RJ[r];c=(_i)Y[r];}ih=_s(ih,0);sl=_s(sl,0);c=_s(c,0);_f z0=Z[r*64+l],z1=l<29?Z[r*64+32+l]:0.f;if(ih){P[sl*64+l]=z0;P[sl*64+32+l]=z1;prbf(z0,z1,l,PH,PN,sl);if(l==0){P3[sl]=ZN[r];PL[sl]=(_q)c;W[sl]=1.f;SW[sl]=1.f;}}else{_A(QS+sl*64+l,z0);if(l<29)_A(QS+sl*64+32+l,z1);if(l==0)_A(QC+sl,1);}}"""),(("fp","zr","dm","pv","dg","rx"),r"""
_K fp(_C D,_C P3,_C CN,_C W,_C SW,_h PL,_F KW,_F DK,_F DI,_F R,_i M){_W(M)_f n1=P3[r],mx=0.f,kc[8];_U _L(p,8){_i j=l+p*32;if(j<LM){kc[p]=__expf(-GAM*_M(n1+CN[j]-2.f*D[r*LM+j],0.f));mx=_M(mx,kc[p]);}}for(_i o=16;o;o>>=1)mx=_M(mx,_x(mx,o));_f sw=SW[r],di=1.f/(RDG+W[r]*_M(1.f-mx*mx/(1.f+JIT),0.f)),sk=di*sw;_U _L(p,8){_i j=l+p*32;if(j<LM){KW[r*LM+j]=sw*kc[p];DK[r*LM+j]=sk*kc[p];}}if(l==0)DI[r]=di;if(l<16)R[r*16+l]=l==(_i)PL[r]?sw:0.f;}_K zr(_C R,_C U,_C DI,_F Z,_F RH,_i M){_Z _f s=0.f;_L(q,4){_i i=i0+q;if(i<M){_f rv=c<10?R[i*16+c]:0.f,zv=c<10?DI[i]*rv-U[i*16+c]:0.f;Z[i*16+c]=zv;s+=rv*zv;}}if(c<10)_A(RH+c,s);}_K dm(_C Z,_F D,_F X,_C SW,_C RH,_C RP,_C GP,_I VM,_i st,_i ls,_i M){_Z if(c>=10)_r;_f rh=RH[c],ex=ls?rh/(RP[c]*GP[c]):0.f,mx=0.f;_L(q,4){_i i=i0+q;if(i<M){_i o=i*16+c;_f dv=st==0?Z[o]/rh:D[o]+Z[o]/rh;D[o]=dv;if(ls){_f xv=(X[o]+dv*ex)*SW[i];X[o]=xv;mx=_M(mx,fabsf(xv));}else{if(st==0)X[o]=0.f;mx=_M(mx,fabsf(SW[i]*dv));}}}atomicMax(VM+c,__float_as_int(mx));}_K pv(_C S,_C SW,_J VM,_H VH,_F VS,_F AP,_i us,_i M){_i t=_X*256+_T,i=t>>4,c=t&15;if(i>=M)_r;_f mx=c<10?_M(__int_as_float(VM[c]),1e-30f):1.f;if(t<16)VS[c]=c<10?mx*(1.f/256.f):0.f;VH[t]=f2h(c<10?S[t]*(us?SW[i]:1.f)*(256.f/mx):0.f);if(us)AP[t]=0.f;}_K dg(_C D,_C AP,_F GO,_i M){_Z if(c>=10)_r;_f s=0.f;_L(q,4){_i i=i0+q;if(i<M)s+=D[i*16+c]*AP[i*16+c];}_A(GO+c,s);}_K rx(_F X,_F R,_C D,_C AP,_C G,_i M){_i t=_X*256+_T,i=t>>4,c=t&15;if(i>=M||c>=10)_r;_f ig=1.f/G[c];X[t]+=D[t]*ig;R[t]-=AP[t]*ig;}"""),(("fr",),r"""
_D _u px2(_f lo,_f hi){_u h,r;lo=_M(lo,-25.f);hi=_M(hi,-25.f);asm("cvt.rn.f16x2.f32%0,%1,%2;":"=r"(h):"f"(hi),"f"(lo));asm("ex2.approx.f16x2%0,%1;":"=r"(r):"r"(h));_r r;}_D _v c16(_v*d,_c _v*s,_i b){_V("cp.async.cg.shared.global[%0],[%1],16,%2;"::"r"((_u)_G(d)),"l"(s),"r"(b));}
#define KS 72
#define VS 24
_K _B(128)fr(_O Q,_C QN,_O Kg,_C KN,_O Vg,_C VI,_C SW,_C D,_F AP,long long*_R PR,_i mq,_i mk,_i np0,_i md){_Q _E _q Ks[3][32*KS],Vs[3][32*VS];_Q _E _f KNs[3][32];_i t=_T,w=t>>5,l=t&31,g=l>>2,tg=l&3;_i row0=_X*128+w*32,sp=blockIdx.y;_i k0=sp*np0,ke=min(mk,k0+np0),nb=(ke-k0+31)>>5;if(nb<=0)_r;_u qf[2][4][4];_f qn[2][2],ac[2][2][4];_U _L(mt,2){_i r0=row0+mt*16+g,r1=r0+8;qn[mt][0]=r0<mq?QN[r0]:-1e30f;qn[mt][1]=r1<mq?QN[r1]:-1e30f;_U _L(ks,4){qf[mt][ks][0]=r0<mq?Q[r0*32+ks*8+tg]:0u;qf[mt][ks][1]=r1<mq?Q[r1*32+ks*8+tg]:0u;qf[mt][ks][2]=r0<mq?Q[r0*32+ks*8+4+tg]:0u;qf[mt][ks][3]=r1<mq?Q[r1*32+ks*8+4+tg]:0u;}}_U _L(e,16)ac[e>>3][(e>>2)&1][e&3]=0.f;auto ld=[&](_i bf,_i kb){_U for(_i c=t;c<256;c+=128){_i kr=c>>3,p=c&7,ky=kb+kr;c16(&Ks[bf][kr*KS+p*8],Kg+min(ky,mk-1)*32+p*4,ky<ke?16:0);}if(t<64){_i kr=t>>1,p=t&1,ky=kb+kr;c16(&Vs[bf][kr*VS+p*8],Vg+min(ky,mk-1)*8+p*4,ky<ke?16:0);}else if(t<96){_i kr=t-64,ky=kb+kr;_V("cp.async.ca.shared.global[%0],[%1],4,%2;"::"r"((_u)_G(&KNs[bf][kr])),"l"(KN+min(ky,mk-1)),"r"(ky<ke?4:0));}_V("cp.async.commit_group;");};ld(0,k0);if(nb>1)ld(1,k0+32);_L(b,nb){_i kb=k0+b*32;if(b+1<nb)_V("cp.async.wait_group 1;");else _V("cp.async.wait_group 0;");_S();if(b+2<nb)ld((b+2)%3,kb+64);_c _q*Kt=Ks[b%3],*Vt=Vs[b%3];_c _f*Kt2=KNs[b%3];_f s[2][4][4];_U _L(e,32)s[e>>4][(e>>2)&3][e&3]=0.f;_u kb0=(_u)_G(Kt+((l>>4)*8+(l&7))*KS+((l>>3)&1)*8);_U _L(ks,4)_U _L(np,2){_u bm[4];_V("ldmatrix.sync.aligned.m8n8.x4.shared.b16{%0,%1,%2,%3},[%4];":"=r"(bm[0]),"=r"(bm[1]),"=r"(bm[2]),"=r"(bm[3]):"r"(kb0+(np*16*KS+ks*16)*2));_U _L(mt,2){mma16(s[mt][2*np],qf[mt][ks],bm[0],bm[1]);mma16(s[mt][2*np+1],qf[mt][ks],bm[2],bm[3]);}}_u vb0=(_u)_G(Vt+(((l>>3)&1)*8+(l&7))*VS+(l>>4)*8),vb[2][4];_U _L(j,2)_V("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16{%0,%1,%2,%3},[%4];":"=r"(vb[j][0]),"=r"(vb[j][1]),"=r"(vb[j][2]),"=r"(vb[j][3]):"r"(vb0+j*16*VS*2));_U _L(u,4){_f kv[2]={Kt2[u*8+2*tg],Kt2[u*8+2*tg+1]};bool ok[2]={kb+u*8+2*tg<ke,kb+u*8+2*tg+1<ke};_U _L(mt,2)_U _L(e,4)s[mt][u][e]=ok[e&1]?s[mt][u][e]+qn[mt][e>>1]+kv[e&1]:-1e30f;}_U _L(mt,2)_U _L(j,2){_u a[4]={px2(s[mt][2*j][0],s[mt][2*j][1]),px2(s[mt][2*j][2],s[mt][2*j][3]),px2(s[mt][2*j+1][0],s[mt][2*j+1][1]),px2(s[mt][2*j+1][2],s[mt][2*j+1][3])};mma16(ac[mt][0],a,vb[j][0],vb[j][1]);mma16(ac[mt][1],a,vb[j][2],vb[j][3]);}}_i cl[4]={2*tg,2*tg+1,8+2*tg,9+2*tg};_f sc[4]={VI[cl[0]],VI[cl[1]],VI[cl[2]],VI[cl[3]]};_U _L(mt,2)_U _L(h,2){_i r=row0+mt*16+g+8*h;if(md==0){if(r<mq){_f sw=SW[r];_i o=r*16;_U _L(q,4)if(cl[q]<10)_A(AP+o+cl[q],sw*ac[mt][q>>1][2*h+(q&1)]*sc[q]+(sp==0?RDG*D[o+cl[q]]:0.f));}}else{_f bv=-1e30f;_i bc=0;_U _L(q,4)if(cl[q]<10){_f vv=ac[mt][q>>1][2*h+(q&1)]*sc[q];if(vv>bv){bv=vv;bc=cl[q];}}for(_i o=1;o<=2;o<<=1){_f ov=_x(bv,o);_i oc=_x(bc,o);if(ov>bv||(ov==bv&&oc<bc)){bv=ov;bc=oc;}}if(tg==0&&r<mq)PR[r]=bc;}}}"""),]
def _kernels():
 if not _K:
  from concurrent.futures import ThreadPoolExecutor
  from torch.cuda._utils import _cuda_load_module,_nvrtc_compile
  g2=P["GAM"]/math.log(2.0)
  hdr=HDR.format(SC0=60**(P["NPOW"]/2),LM=10*P["KPC"],KS0=math.sqrt(2.0*g2),**P)
  with ThreadPoolExecutor(len(SRC)) as pool:
   bins=list(pool.map(lambda it:_nvrtc_compile(hdr+it[1],it[0][0],nvcc_options=["--no-cache"])[0],SRC))
  for(names,_),binary in zip(SRC,bins):
   _K.update(_cuda_load_module(binary,list(names)))
 return _K
def _buffers(n,m,dev):
 T=torch
 f32,f16,i32,i16=T.float32,T.float16,T.int32,T.int16
 R,L,M,st=P["R"],10*P["KPC"],P["NHARD"]+10*P["KPC"],P["STEPS"]+1
 ws=T.zeros(46816+130*L+48*st,device=dev,dtype=f32)
 o=0
 def sl(sz,dt=f32,sh=None):
  nonlocal o
  t=ws[o:o+sz]
  o+=sz
  t=t.view(dt) if dt!=f32 else t
  return t.view(*sh) if sh else t
 B=dict(ws=ws,MO=sl(40960,f32,(10,64,64)),RS=sl(640),FM=sl(4096,f32,(64,64)),sm=sl(16),cnt=sl(80,i32),cs=sl(L*64,f32,(L,64)),cc=sl(L,i32),qs=sl(L*64,f32,(L,64)),qc=sl(L,i32),hi=sl(1024,i32),rho=sl(st*16,f32,(st,16)),G=sl(st*16,f32,(st,16)),vm=sl(st*16,i32,(st,16)))
 for dt,grp in[(f32,[((80*P["SEG"],128),"XS"),((n+m,64),"XX A"),((64,640),"PG"),((16,),"LD vs"),((10,64),"MU"),((64,64),"BM"),((R*11,64),"JB AB"),((n+m,),"lq"),((n,64),"Z"),((n,),"ZN"),((m,),"qn"),((L,64),"C1"),((L,),"C1N"),((M,64),"P"),((M,),"PN P3 W SW di"),((M,L),"dt KW DK"),((L,L),"M2"),((M,16),"R X ZV DV AP")]),(f16,[((n,64),"ZH"),((m,64),"qt"),((L,64),"C1H"),((M,64),"PH"),((M,16),"VH")]),(i16,[((n,),"y16 rb rj"),((M,),"pl")]),(i32,[((4,),"mt")]),(T.int64,[((m,),"pr")]),]:
  for sh,nms in grp:
   for nm in nms.split():
    B[nm]=T.empty(sh,device=dev,dtype=dt)
 e60,z60=T.eye(60,device=dev),T.zeros(60,60,device=dev)
 B.update(sd=T.zeros(L,device=dev,dtype=i32),e60=e60,e120=T.eye(120,device=dev)*1.5,z60=z60,iz60=T.cat([e60,z60],1),z4=T.zeros(60,4,device=dev))
 return B
def run(tx,ty,vx,B):
 T,K=torch,_kernels()
 n,m,R,L=tx.shape[0],vx.shape[0],P["R"],10*P["KPC"]
 M,SG,smv,g=P["NHARD"]+L,P["SEG"],P["SMV"],P["GAM"]
 ga=lambda s:[B[k] for k in s.split()]
 def go(nm,gr,args,blk=256):
  K[nm](grid=(gr,1,1) if isinstance(gr,int) else gr,block=(blk,1,1),args=args)
 def sm(a):
  c=a.norm()
  x=T.cat([T.cat([B["z60"],a/c],1),B["iz60"]],0)
  for _ in range(P["NS"]):
   x=x@T.addmm(B["e120"],x,x,alpha=-0.5)
  return x[:60,60:]*c.sqrt()
 T.backends.cuda.matmul.allow_tf32=True
 B["ws"].zero_()
 go("prep",(n+m+7)//8,[tx,vx,ty]+ga("XX XS cnt y16 sd")+[n,m])
 go("gram",(8,10,1),ga("XS XS")+[128,SG*128,SG,B["cnt"],1,B["MO"],B["RS"],1])
 go("small1",10,ga("MO RS PG LD MU BM")+[n],1024)
 T.mm(B["XX"][:R],B["PG"],out=B["JB"][:R*10].view(R,640))
 go("fisher",(R+7)//8,ga("XX MU LD JB AB")+[R])
 rs=R*11//128
 go("gram",128,ga("AB JB")+[64,rs*64,rs,B["cnt"],0,B["FM"],B["FM"],0])
 sq=sm(B["FM"][:60,:60])
 fm=sq@sm(sq)
 fm=fm+fm.T
 w0,w1,bl=P["UW0"],P["UW1"],P["BLEND"]
 u=T.addcmul(B["e60"]*(1-w0-w1+w0*bl),fm,w0*(1-bl)*60/fm.trace()).add_(B["BM"][:60,:60],alpha=w1)
 T.mm(B["XX"][:,:60],T.cat([T.linalg.cholesky_ex(T.stack([u,B["e60"]]))[0][0],B["z4"]],1),out=B["A"])
 go("f1",(n+m+7)//8,ga("A lq sm")+[n,m])
 go("f2",(n+m+7)//8,ga("A lq sm Z ZH ZN qt qn")+[n,m])
 ZH,sd=B["ZH"],B["sd"]
 go("ly1",(n+7)//8,[T.mm(ZH,ZH[sd].T,out_dtype=T.float32),B["ZN"][sd]]+ga("Z y16 cs cc")+[n])
 go("cf",(L+7)//8,ga("cs cc Z sd C1 C1H C1N C1N pl W SW")+[0])
 go("mh",(n+7)//8,[T.mm(ZH,B["C1H"].T,out_dtype=T.float32)]+ga("C1N ZN y16 rb rj hi")+[n])
 go("ht",1,ga("hi mt"),32)
 go("cp",(n+7)//8,ga("Z ZN y16 rb rj mt P PH PN P3 pl W SW qs qc")+[n])
 go("cf",(L+7)//8,ga("qs qc C1 sd P PH PN P3 pl W SW")+[1])
 T.backends.cuda.matmul.allow_tf32=False
 T.mm(B["P"],B["C1"].T,out=B["dt"])
 go("fp",(M+7)//8,ga("dt P3 C1N W SW pl KW DK di R")+[M])
 C1,C1N=B["C1"],B["C1N"]
 KMM=T.addmm(C1N,C1,C1.T,beta=-g,alpha=2*g).sub_(C1N[:,None],alpha=g).clamp_max_(0.0).exp_()
 KMM.diagonal().add_(P["JIT"])
 T.addmm(KMM,B["KW"].T,B["DK"],out=B["M2"])
 QT=T.linalg.solve_triangular(T.linalg.cholesky_ex(B["M2"])[0],B["DK"].T,upper=False)
 gr16,gpv,nper=(M+63)//64,(M*16+255)//256,((M+32*smv-1)//(32*smv))*32
 rho,G,vm=B["rho"],B["G"],B["vm"]
 for s in range(P["STEPS"]+1):
  DU=T.mm(QT.T,T.mm(QT,B["R"]))
  go("zr",gr16,[B["R"],DU,B["di"],B["ZV"],rho[s],M])
  ls=int(s==P["STEPS"])
  go("dm",gr16,ga("ZV DV X SW")+[rho[s],rho[max(0,s-1)],G[max(0,s-1)],vm[s],s,ls,M])
  if ls:
   go("pv",gpv,ga("X SW")+[vm[s]]+ga("VH vs AP")+[0,M])
   go("fr",((m+127)//128,1,1),ga("qt qn PH PN VH vs SW DV AP pr")+[m,M,M+32,1],128)
  else:
   go("pv",gpv,ga("DV SW")+[vm[s]]+ga("VH vs AP")+[1,M])
   go("fr",((M+127)//128,smv,1),ga("PH PN PH PN VH vs SW DV AP pr")+[M,M,nper,0],128)
   go("dg",gr16,ga("DV AP")+[G[s],M])
   go("rx",gpv,ga("X R DV AP")+[G[s],M])
 return B["pr"]
def flash_pcg_d2(train_x,train_y,test_x):
 T=torch
 k=(train_x.data_ptr(),train_y.data_ptr(),test_x.data_ptr(),len(train_x),len(test_x))
 h=_G.get(k)
 if h:
  return h()
 sk=(tuple(train_x.shape),tuple(test_x.shape),str(train_x.device))
 if sk not in _G:
  st=[train_x,train_y,test_x]
  b=_buffers(len(train_x),len(test_x),train_x.device)
  s=T.cuda.Stream()
  s.wait_stream(T.cuda.current_stream())
  with T.cuda.stream(s):
   run(*st,b)
   run(*st,b)
  T.cuda.current_stream().wait_stream(s)
  g=T.cuda.CUDAGraph()
  with T.cuda.graph(g):
   o=run(*st,b)
  _G[sk]=(g,st,o,b)
  _G[k]=lambda:(g.replay(),o)[1]
  gc.collect()
  gc.freeze()
  for _ in range(WARM):
   g.replay()
  T.cuda.synchronize()
 g,st,o,_=_G[sk]
 for buf,x in zip(st,(train_x,train_y,test_x)):
  if buf.data_ptr()!=x.data_ptr():
   buf.copy_(x)
 g.replay()
 return o
if __name__=="__main__":
 import mnist
 print(mnist.score(flash_pcg_d2,difficulty=2),"ms per call")
