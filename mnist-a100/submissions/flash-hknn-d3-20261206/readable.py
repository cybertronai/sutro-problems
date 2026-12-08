"""MNIST difficulty 3: matrix-free Flash-RBF Fisher-PCG (rank-47, 3 k-steps) + tensor-core HKNN.
No backprop, no Triton; one CUDA graph. Credits: @spartanhaden, @sigkillme0 (#125), @sjbaebae,
@islamborghini, Vincent & Bengio (2002).
"""
import gc
import math

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
P = {
    "NPOW": 0.6, "LDA_S": 3.0, "SHR": 0.7, "QT": 0.15, "R": 2048,
    "UW0": 0.8, "UW1": 0.196, "RANKD": 47, "NAT": 0.2, "NATD": 0.1,
    "NS": 4, "BLEND": 0.02, "KPC": 24, "NHARD": 4096, "GAM": 0.02,
    "RIDGE": 0.1, "JIT": 1e-4, "STEPS": 5, "SMV": 12,
    "CONF": 0.2, "NU": 512, "HK_K": 70, "HK_LAM": 3.0, "HK_T": 2.0,
    "HK_W": 0.15, "CAP": 2048, "RSHIFT": 3.0,
}
WARM = 160
_G = {}
_K = {}
_ST = {}

HDR = r"""
#define NPOW {NPOW}f
#define KPC {KPC}
#define LM {LM}
#define NH {NHARD}
#define GAM {GAM}f
#define KS0 {KS0}f
#define RDG {RIDGE}f
#define JIT {JIT}f
#define CNF {CONF}f
#define NU {NU}
#define HKK {HK_K}
#define HKL {HK_LAM}f
#define HKT {HK_T}f
#define HKW {HK_W}f
#define CAP {CAP}
#define ERSH {ERSH}f
__device__ __forceinline__ unsigned short f2h(float x) {{ unsigned short h; asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x)); return h; }}
__device__ __forceinline__ float h2f(unsigned short h) {{ float x; asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(h)); return x; }}
__device__ __forceinline__ void mma16(float* c, const unsigned* a, unsigned b0, unsigned b1) {{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%0,%1,%2,%3}},{{%4,%5,%6,%7}},{{%8,%9}},{{%0,%1,%2,%3}};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ float wsum(float v) {{ for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }}
__device__ __forceinline__ void wmax(float& v, int& b) {{
    for (int o = 16; o; o >>= 1) {{
        float ov = __shfl_xor_sync(0xffffffffu, v, o); int ob = __shfl_xor_sync(0xffffffffu, b, o);
        if (ov > v || (ov == v && ob < b)) {{ v = ov; b = ob; }}
    }}
}}
__device__ __forceinline__ void prbf(float z0, float z1, int l, unsigned short* H, float* N, int sl) {{
    unsigned short h0 = f2h(z0 * KS0), h1 = f2h(z1 * KS0);
    float q0 = h2f(h0), q1 = h2f(h1), qn = -0.5f * wsum(q0 * q0 + q1 * q1);
    H[sl * 64 + l] = h0; H[sl * 64 + 32 + l] = h1;
    if (l == 0) N[sl] = qn;
}}
"""

SRC = [
    (("f1", "f2", "ly1", "cf", "mh", "ht", "cp"), r"""
extern "C" __global__ void f1(float* __restrict__ A, float* __restrict__ L, float* __restrict__ S, int n, int m) {
    __shared__ float rd[3][8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    if (r < n + m) {
        int o = r * 64; float a0 = A[o + l], a1 = l < 15 ? A[o + 32 + l] : 0.f;
        float q2 = fmaxf(wsum(a0 * a0 + a1 * a1), 1e-12f), iq = rsqrtf(q2), lq = 0.5f * logf(q2);
        A[o + l] = a0 * iq; if (l < 15) A[o + 32 + l] = a1 * iq;
        if (l == 0) L[r] = lq;
        if (r < n) { s0 = q2; s1 = lq; s2 = lq * lq; }
    }
    if (l == 0) { rd[0][w] = s0; rd[1][w] = s1; rd[2][w] = s2; }
    __syncthreads();
    if (threadIdx.x < 3) { float s = 0.f; for (int q = 0; q < 8; ++q) s += rd[threadIdx.x][q]; atomicAdd(S + threadIdx.x, s); }
}
extern "C" __global__ void f2(const float* __restrict__ A, const float* __restrict__ L, const float* __restrict__ S,
                              const long long* __restrict__ ty, int* __restrict__ cnt, unsigned short* __restrict__ Y,
                              int* __restrict__ SD, int* __restrict__ VT, int* __restrict__ VC,
                              float* __restrict__ Z, unsigned short* __restrict__ ZH, float* __restrict__ ZN,
                              unsigned short* __restrict__ QH, float* __restrict__ QN, int n, int m) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n + m) return;
    float pm = S[0] / n, e1 = S[1] / n, e2 = S[2] / n, h = 0.5f * logf(pm);
    float sd = sqrtf(pm) * rsqrtf(1.f + 0.25f * (e2 - 2.f * h * e1 + h * h));
    int o = r * 64; float z0 = A[o + l] * sd, z1 = l < 15 ? A[o + 32 + l] * sd : (l == 15 ? (L[r] - h) * 0.5f * sd : 0.f);
    float zn = wsum(z0 * z0 + z1 * z1);
    Z[o + l] = z0; Z[o + 32 + l] = z1; ZH[o + l] = f2h(z0); ZH[o + 32 + l] = f2h(z1);
    if (l == 0) ZN[r] = zn;
    if (r < n) {
        if (l == 0) {
            int c = (int)ty[r], sb = r & 7, sl = atomicAdd(cnt + c * 8 + sb, 1), v = atomicAdd(VC + c, 1);
            Y[r] = (unsigned short)c;
            if (sl < (KPC / 8)) SD[c * KPC + sb * (KPC / 8) + sl] = r;
            if (v < CAP) VT[c * CAP + v] = r;
        }
    } else prbf(z0, z1, l, QH, QN, r - n);
}
extern "C" __global__ void ly1(const float* __restrict__ SC, const float* __restrict__ CN, const float* __restrict__ Z,
                               const unsigned short* __restrict__ Y, float* __restrict__ CS, int* __restrict__ CC, int n) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n) return;
    int k0 = (int)Y[r] * KPC, b = l;
    float v = l < KPC ? SC[r * LM + k0 + l] - 0.5f * CN[k0 + l] : -1e30f;
    wmax(v, b); int id = k0 + b;
    atomicAdd(CS + id * 64 + l, Z[r * 64 + l]);
    if (l < 16) atomicAdd(CS + id * 64 + 32 + l, Z[r * 64 + 32 + l]);
    if (l == 0) atomicAdd(CC + id, 1);
}
extern "C" __global__ void cf(const float* __restrict__ S, const int* __restrict__ C, const float* __restrict__ F,
                              const int* __restrict__ SD, float* __restrict__ O, unsigned short* __restrict__ OH,
                              float* __restrict__ ON, float* __restrict__ O3, unsigned short* __restrict__ PL,
                              float* __restrict__ W, float* __restrict__ SW, int md) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= LM) return;
    int c = C[r], fr = md ? r : SD[r], sl = md ? (NH + r) : r, o = sl * 64;
    float v0 = c > 0 ? S[r * 64 + l] / c : F[fr * 64 + l];
    float v1 = l < 16 ? (c > 0 ? S[r * 64 + 32 + l] / c : F[fr * 64 + 32 + l]) : 0.f, n2 = wsum(v0 * v0 + v1 * v1);
    O[o + l] = v0; O[o + 32 + l] = v1;
    if (md) { prbf(v0, v1, l, OH, ON, sl); if (l == 0) { O3[sl] = n2; PL[sl] = (unsigned short)(r / KPC); W[sl] = c; SW[sl] = sqrtf(c); } }
    else { OH[o + l] = f2h(v0); OH[o + 32 + l] = f2h(v1); if (l == 0) O3[sl] = n2; }
}
extern "C" __global__ void mh(const float* __restrict__ SC, const float* __restrict__ CN, const float* __restrict__ ZN,
                              const unsigned short* __restrict__ Y, unsigned short* __restrict__ RB,
                              unsigned short* __restrict__ RJ, int* __restrict__ H, int n) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n) return;
    int k0 = (int)Y[r] * KPC, oa = k0; float om = -1e30f, xm = -1e30f;
    for (int k = l; k < LM; k += 32) {
        float v = SC[r * LM + k] - 0.5f * CN[k];
        if (k >= k0 && k < k0 + KPC) { if (v > om || (v == om && k < oa)) { om = v; oa = k; } }
        else xm = fmaxf(xm, v);
    }
    wmax(om, oa);
    for (int o = 16; o; o >>= 1) xm = fmaxf(xm, __shfl_xor_sync(0xffffffffu, xm, o));
    if (l == 0) {
        int b = min(1023, max(0, (int)(((om - xm) / fmaxf(ZN[r] - om - xm, 1e-6f) + 1.f) * 511.5f)));
        RB[r] = (unsigned short)b; RJ[r] = (unsigned short)oa; atomicAdd(H + b, 1);
    }
}
extern "C" __global__ void ht(const int* __restrict__ H, int* __restrict__ MT) {
    if (threadIdx.x == 0) {
        int a = 0, b = 1023;
        for (int i = 0; i < 1024; ++i) { if (a + H[i] >= NH) { b = i; break; } a += H[i]; }
        MT[0] = b; MT[1] = NH - a; MT[2] = 0; MT[3] = 0;
    }
}
extern "C" __global__ void cp(const float* __restrict__ Z, const float* __restrict__ ZN, const unsigned short* __restrict__ Y,
                              const unsigned short* __restrict__ RB, const unsigned short* __restrict__ RJ, int* __restrict__ MT,
                              float* __restrict__ P, unsigned short* __restrict__ PH, float* __restrict__ PN,
                              float* __restrict__ P3, unsigned short* __restrict__ PL, float* __restrict__ W,
                              float* __restrict__ SW, float* __restrict__ QS, int* __restrict__ QC, int n) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n) return;
    int ih = 0, sl = 0, c = 0;
    if (l == 0) {
        int b = (int)RB[r], bs = MT[0];
        ih = b < bs || (b == bs && atomicAdd(MT + 2, 1) < MT[1]);
        sl = ih ? atomicAdd(MT + 3, 1) : (int)RJ[r]; c = (int)Y[r];
    }
    ih = __shfl_sync(0xffffffffu, ih, 0); sl = __shfl_sync(0xffffffffu, sl, 0); c = __shfl_sync(0xffffffffu, c, 0);
    float z0 = Z[r * 64 + l], z1 = l < 16 ? Z[r * 64 + 32 + l] : 0.f;
    if (ih) {
        P[sl * 64 + l] = z0; P[sl * 64 + 32 + l] = z1; prbf(z0, z1, l, PH, PN, sl);
        if (l == 0) { P3[sl] = ZN[r]; PL[sl] = (unsigned short)c; W[sl] = 1.f; SW[sl] = 1.f; }
    } else { atomicAdd(QS + sl * 64 + l, z0); if (l < 16) atomicAdd(QS + sl * 64 + 32 + l, z1); if (l == 0) atomicAdd(QC + sl, 1); }
}
"""),
    (("fp", "zr", "dm", "pv", "dg", "rx"), r"""
extern "C" __global__ void fp(const float* __restrict__ D, const float* __restrict__ P3, const float* __restrict__ CN,
                              const float* __restrict__ W, const float* __restrict__ SW, const unsigned short* __restrict__ PL,
                              float* __restrict__ KW, float* __restrict__ DK, float* __restrict__ DI, float* __restrict__ R, int M) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= M) return;
    float n1 = P3[r], mx = 0.f, kc[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int j = l + p * 32;
        if (j < LM) { kc[p] = __expf(-GAM * fmaxf(n1 + CN[j] - 2.f * D[r * LM + j], 0.f)); mx = fmaxf(mx, kc[p]); }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sw = SW[r], di = 1.f / (RDG + W[r] * fmaxf(1.f - mx * mx / (1.f + JIT), 0.f)), sk = di * sw;
    #pragma unroll
    for (int p = 0; p < 8; ++p) { int j = l + p * 32; if (j < LM) { KW[r * LM + j] = sw * kc[p]; DK[r * LM + j] = sk * kc[p]; } }
    if (l == 0) DI[r] = di;
    if (l < 16) R[r * 16 + l] = l == (int)PL[r] ? sw : 0.f;
}
extern "C" __global__ void zr(const float* __restrict__ R, const float* __restrict__ U, const float* __restrict__ DI,
                              float* __restrict__ Z, float* __restrict__ RH, int M) {
    int c = threadIdx.x & 15, i0 = (blockIdx.x * 16 + (threadIdx.x >> 4)) * 4; float s = 0.f;
    for (int q = 0; q < 4; ++q) {
        int i = i0 + q;
        if (i < M) { float rv = c < 10 ? R[i * 16 + c] : 0.f, zv = c < 10 ? DI[i] * rv - U[i * 16 + c] : 0.f; Z[i * 16 + c] = zv; s += rv * zv; }
    }
    if (c < 10) atomicAdd(RH + c, s);
}
extern "C" __global__ void dm(const float* __restrict__ Z, float* __restrict__ D, float* __restrict__ X,
                              const float* __restrict__ SW, const float* __restrict__ RH, const float* __restrict__ RP,
                              const float* __restrict__ GP, int* __restrict__ VM, int st, int ls, int M) {
    int c = threadIdx.x & 15, i0 = (blockIdx.x * 16 + (threadIdx.x >> 4)) * 4;
    if (c >= 10) return;
    float rh = RH[c], ex = ls ? rh / (RP[c] * GP[c]) : 0.f, mx = 0.f;
    for (int q = 0; q < 4; ++q) {
        int i = i0 + q;
        if (i < M) {
            int o = i * 16 + c; float dv = st == 0 ? Z[o] / rh : D[o] + Z[o] / rh; D[o] = dv;
            if (ls) { float xv = (X[o] + dv * ex) * SW[i]; X[o] = xv; mx = fmaxf(mx, fabsf(xv)); }
            else { if (st == 0) X[o] = 0.f; mx = fmaxf(mx, fabsf(SW[i] * dv)); }
        }
    }
    atomicMax(VM + c, __float_as_int(mx));
}
extern "C" __global__ void pv(const float* __restrict__ S, const float* __restrict__ SW, const int* __restrict__ VM,
                              unsigned short* __restrict__ VH, float* __restrict__ VS, float* __restrict__ AP, int us, int M) {
    int t = blockIdx.x * 256 + threadIdx.x, i = t >> 4, c = t & 15;
    if (i >= M) return;
    float mx = c < 10 ? fmaxf(__int_as_float(VM[c]), 1e-30f) : 1.f;
    if (t < 16) VS[c] = c < 10 ? mx * (1.f / 256.f) : 0.f;
    VH[t] = f2h(c < 10 ? S[t] * (us ? SW[i] : 1.f) * (256.f / mx) : 0.f);
    if (us) AP[t] = 0.f;
}
extern "C" __global__ void dg(const float* __restrict__ D, const float* __restrict__ AP, float* __restrict__ GO, int M) {
    int c = threadIdx.x & 15, i0 = (blockIdx.x * 16 + (threadIdx.x >> 4)) * 4;
    if (c >= 10) return;
    float s = 0.f;
    for (int q = 0; q < 4; ++q) { int i = i0 + q; if (i < M) s += D[i * 16 + c] * AP[i * 16 + c]; }
    atomicAdd(GO + c, s);
}
extern "C" __global__ void rx(float* __restrict__ X, float* __restrict__ R, const float* __restrict__ D,
                              const float* __restrict__ AP, const float* __restrict__ G, int M) {
    int t = blockIdx.x * 256 + threadIdx.x, i = t >> 4, c = t & 15;
    if (i >= M || c >= 10) return;
    float ig = 1.f / G[c];
    X[t] += D[t] * ig; R[t] -= AP[t] * ig;
}
"""),
    (("fr",), r"""
__device__ __forceinline__ unsigned px2(float lo, float hi) {
    unsigned h, r;
    lo = fmaxf(lo, -25.f); hi = fmaxf(hi, -25.f);
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(h) : "f"(hi), "f"(lo));
    asm("ex2.approx.f16x2 %0,%1;" : "=r"(r) : "r"(h));
    return r;
}
__device__ __forceinline__ void c16(void* d, const void* s, int b) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s), "r"(b));
}
#define KS 72
#define VS 24
extern "C" __global__ void __launch_bounds__(128) fr(
    const unsigned* __restrict__ Q, const float* __restrict__ QN, const unsigned* __restrict__ Kg,
    const float* __restrict__ KN, const unsigned* __restrict__ Vg, const float* __restrict__ VI,
    const float* __restrict__ SW, const float* __restrict__ D, float* __restrict__ AP, long long* __restrict__ PR,
    int* __restrict__ NC, int* __restrict__ UI, int* __restrict__ CL, float* __restrict__ SU,
    int* __restrict__ VT, int* __restrict__ VC, int mq, int mk, int np0, int nt, int md) {
    __shared__ __align__(16) unsigned short Ks[3][32 * KS], Vs[3][32 * VS];
    __shared__ __align__(16) float KNs[3][32];
    int t = threadIdx.x, w = t >> 5, l = t & 31, g = l >> 2, tg = l & 3;
    int row0 = blockIdx.x * 128 + w * 32, sp = blockIdx.y;
    int k0 = sp * np0, ke = min(mk, k0 + np0), nb = (ke - k0 + 31) >> 5;
    if (nb <= 0) return;
    unsigned qf[2][3][4]; float qn[2][2], ac[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = row0 + mt * 16 + g, r1 = r0 + 8;
        qn[mt][0] = r0 < mq ? QN[r0] : -1e30f; qn[mt][1] = r1 < mq ? QN[r1] : -1e30f;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            qf[mt][ks][0] = r0 < mq ? Q[r0 * 32 + ks * 8 + tg] : 0u; qf[mt][ks][1] = r1 < mq ? Q[r1 * 32 + ks * 8 + tg] : 0u;
            qf[mt][ks][2] = r0 < mq ? Q[r0 * 32 + ks * 8 + 4 + tg] : 0u; qf[mt][ks][3] = r1 < mq ? Q[r1 * 32 + ks * 8 + 4 + tg] : 0u;
        }
    }
    #pragma unroll
    for (int e = 0; e < 16; ++e) ac[e >> 3][(e >> 2) & 1][e & 3] = 0.f;
    auto ld = [&](int bf, int kb) {
        #pragma unroll
        for (int c = t; c < 192; c += 128) {
            int kr = c / 6, p = c % 6, ky = kb + kr;
            c16(&Ks[bf][kr * KS + p * 8], Kg + min(ky, mk - 1) * 32 + p * 4, ky < ke ? 16 : 0);
        }
        if (t < 64) { int kr = t >> 1, p = t & 1, ky = kb + kr; c16(&Vs[bf][kr * VS + p * 8], Vg + min(ky, mk - 1) * 8 + p * 4, ky < ke ? 16 : 0); }
        else if (t < 96) { int kr = t - 64, ky = kb + kr; asm volatile("cp.async.ca.shared.global [%0],[%1],4,%2;" :: "r"((unsigned)__cvta_generic_to_shared(&KNs[bf][kr])), "l"(KN + min(ky, mk - 1)), "r"(ky < ke ? 4 : 0)); }
        asm volatile("cp.async.commit_group;");
    };
    ld(0, k0); if (nb > 1) ld(1, k0 + 32);
    for (int b = 0; b < nb; ++b) {
        int kb = k0 + b * 32;
        if (b + 1 < nb) asm volatile("cp.async.wait_group 1;"); else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (b + 2 < nb) ld((b + 2) % 3, kb + 64);
        const unsigned short *Kt = Ks[b % 3], *Vt = Vs[b % 3]; const float* Kt2 = KNs[b % 3];
        float s[2][4][4];
        #pragma unroll
        for (int e = 0; e < 32; ++e) s[e >> 4][(e >> 2) & 3][e & 3] = 0.f;
        unsigned kb0 = (unsigned)__cvta_generic_to_shared(Kt + ((l >> 4) * 8 + (l & 7)) * KS + ((l >> 3) & 1) * 8);
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned bm[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                             : "=r"(bm[0]), "=r"(bm[1]), "=r"(bm[2]), "=r"(bm[3]) : "r"(kb0 + (np * 16 * KS + ks * 16) * 2));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) { mma16(s[mt][2 * np], qf[mt][ks], bm[0], bm[1]); mma16(s[mt][2 * np + 1], qf[mt][ks], bm[2], bm[3]); }
            }
        unsigned vb0 = (unsigned)__cvta_generic_to_shared(Vt + (((l >> 3) & 1) * 8 + (l & 7)) * VS + (l >> 4) * 8), vb[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                         : "=r"(vb[j][0]), "=r"(vb[j][1]), "=r"(vb[j][2]), "=r"(vb[j][3]) : "r"(vb0 + j * 16 * VS * 2));
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float kv[2] = {Kt2[u * 8 + 2 * tg], Kt2[u * 8 + 2 * tg + 1]};
            bool ok[2] = {kb + u * 8 + 2 * tg < ke, kb + u * 8 + 2 * tg + 1 < ke};
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int e = 0; e < 4; ++e) s[mt][u][e] = ok[e & 1] ? s[mt][u][e] + qn[mt][e >> 1] + kv[e & 1] : -1e30f;
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned a[4] = {px2(s[mt][2 * j][0], s[mt][2 * j][1]), px2(s[mt][2 * j][2], s[mt][2 * j][3]),
                                 px2(s[mt][2 * j + 1][0], s[mt][2 * j + 1][1]), px2(s[mt][2 * j + 1][2], s[mt][2 * j + 1][3])};
                mma16(ac[mt][0], a, vb[j][0], vb[j][1]); mma16(ac[mt][1], a, vb[j][2], vb[j][3]);
            }
    }
    int cl[4] = {2 * tg, 2 * tg + 1, 8 + 2 * tg, 9 + 2 * tg};
    float sc[4] = {VI[cl[0]], VI[cl[1]], VI[cl[2]], VI[cl[3]]};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int r = row0 + mt * 16 + g + 8 * h;
            if (md == 0) {
                if (r < mq) {
                    float sw = SW[r]; int o = r * 16;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) if (cl[q] < 10)
                        atomicAdd(AP + o + cl[q], sw * ac[mt][q >> 1][2 * h + (q & 1)] * sc[q] + (sp == 0 ? RDG * D[o + cl[q]] : 0.f));
                }
            } else {
                float vv[4], tv[3]; int tc[3];
                #pragma unroll
                for (int q = 0; q < 4; ++q) vv[q] = cl[q] < 10 ? ac[mt][q >> 1][2 * h + (q & 1)] * sc[q] : -1e30f;
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    float bv = -1e30f; int bc = 0;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) if (cl[q] < 10 && (k < 1 || cl[q] != tc[0]) && (k < 2 || cl[q] != tc[1]) && vv[q] > bv) { bv = vv[q]; bc = cl[q]; }
                    for (int o = 1; o <= 2; o <<= 1) {
                        float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oc = __shfl_xor_sync(0xffffffffu, bc, o);
                        if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
                    }
                    tv[k] = bv; tc[k] = bc;
                }
                if (tg == 0 && r < mq) {
                    PR[r] = tc[0];
                    if (tv[0] - tv[1] < CNF) {
                        int sl = atomicAdd(NC, 1);
                        if (sl < NU) { UI[sl] = r; for (int k = 0; k < 3; ++k) { CL[sl * 3 + k] = tc[k]; SU[sl * 3 + k] = tv[k] * ERSH; } }
                    } else { int vs = atomicAdd(VC + tc[0], 1); if (vs < CAP) VT[tc[0] * CAP + vs] = nt + r; }
                }
            }
        }
}
"""),
    (("gu", "htop", "hpk", "hf"), r"""
__device__ __forceinline__ int wsi(int v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
extern "C" __global__ void gu(const unsigned short* __restrict__ ZH, const int* __restrict__ UI,
                              const int* __restrict__ NC, unsigned short* __restrict__ ZU, int nt) {
    int qi = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (qi >= NU) return;
    int qr = qi < min(NC[0], NU) ? nt + UI[qi] : nt;
    ZU[qi * 64 + l] = ZH[qr * 64 + l]; ZU[qi * 64 + 32 + l] = ZH[qr * 64 + 32 + l];
}
extern "C" __global__ void __launch_bounds__(128) htop(
    const unsigned short* __restrict__ DU, const float* __restrict__ Z, const float* __restrict__ ZN,
    const int* __restrict__ VT, const int* __restrict__ VC, const int* __restrict__ NC,
    const int* __restrict__ UI, const int* __restrict__ CL,
    unsigned short* __restrict__ VH, float* __restrict__ RV, float* __restrict__ CV, int nt, int tot) {
    __shared__ unsigned short D[4][CAP];
    __shared__ int NB[4][HKK + 4];
    int t = threadIdx.x, w = t >> 5, l = t & 31, bi = blockIdx.x * 4 + w, qi = bi / 3;
    if (bi >= NU * 3 || qi >= min(NC[0], NU)) return;
    int qr = nt + UI[qi], c = CL[bi], nv = min(VC[c], CAP);
    float qn = ZN[qr];
    const unsigned short* dr = DU + qi * tot;
    const int* vtr = VT + c * CAP;
    unsigned short* Ds = D[w];
    for (int k = l; k < nv; k += 32) { int v = vtr[k]; Ds[k] = f2h(fminf(fmaxf(qn + ZN[v] - 2.f * h2f(dr[v]), 0.f), 65000.f)) & 0x7FFFu; }
    __syncwarp();
    int lo = 0;
    for (int b = 14; b >= 0; --b) { int m = lo | (1 << b), cnt = 0; for (int k = l; k < nv; k += 32) if ((int)Ds[k] < m) ++cnt; if (wsi(cnt) < HKK) lo = m; }
    int* nbo = NB[w]; int off = 0;
    for (int ph = 0; ph < 2; ++ph)
        for (int k0 = 0; k0 < nv && off < HKK; k0 += 32) {
            int k = k0 + l;
            unsigned mk = __ballot_sync(0xffffffffu, k < nv && (ph ? (int)Ds[k] == lo : (int)Ds[k] < lo));
            int p = off + __popc(mk & ((1u << l) - 1u));
            if ((mk & (1u << l)) && p < HKK) nbo[p] = vtr[k];
            off += __popc(mk);
        }
    __syncwarp();
    float m0 = 0.f, m1 = 0.f;
    for (int k = 0; k < HKK; ++k) { int v = nbo[k]; m0 += Z[v * 64 + l]; if (l < 16) m1 += Z[v * 64 + 32 + l]; }
    m0 *= (1.f / HKK); m1 *= (1.f / HKK);
    unsigned short* vh = VH + bi * HKK * 48;
    for (int k = 0; k < HKK; ++k) {
        int v = nbo[k]; vh[k * 48 + l] = f2h(Z[v * 64 + l] - m0);
        if (l < 16) vh[k * 48 + 32 + l] = f2h(Z[v * 64 + 32 + l] - m1);
    }
    float r0 = Z[qr * 64 + l] - m0, r1 = l < 16 ? Z[qr * 64 + 32 + l] - m1 : 0.f;
    RV[bi * 48 + l] = r0; if (l < 16) RV[bi * 48 + 32 + l] = r1;
    float cv = wsum(r0 * r0 + r1 * r1) * (1.f / HKL) + 1.f;
    if (l == 0) CV[bi] = cv;
}
extern "C" __global__ void hpk(const float* __restrict__ GI, const float* __restrict__ RV, const float* __restrict__ CV,
                               const int* __restrict__ NC, float* __restrict__ GB) {
    int bi = blockIdx.x, qi = bi / 3, t = threadIdx.x; float* go = GB + bi * 2401;
    bool act = qi < min(NC[0], NU);
    for (int x = t; x < 2401; x += 256) {
        int i = x / 49, j = x % 49; float v = i == j ? 1.f : 0.f;
        if (act) v = i < 48 && j < 48 ? GI[bi * 2304 + i * 48 + j] + (i == j ? HKL : 0.f) : (i == 48 && j < 48 ? RV[bi * 48 + j] : (j == 48 && i < 48 ? RV[bi * 48 + i] : CV[bi]));
        go[x] = v;
    }
}
extern "C" __global__ void hf(const int* __restrict__ NC, const int* __restrict__ UI, const int* __restrict__ CL,
                              const float* __restrict__ SU, const float* __restrict__ CV, const float* __restrict__ LB, long long* __restrict__ PR) {
    int q = blockIdx.x * 256 + threadIdx.x;
    if (q >= min(NC[0], NU)) return;
    float d[3], p[3], mn = 1e30f, zp = 0.f;
    for (int k = 0; k < 3; ++k) { float lv = LB[(q * 3 + k) * 2401 + 2400]; d[k] = CV[q * 3 + k] - lv * lv; mn = fminf(mn, d[k]); }
    float it = 1.f / fmaxf(HKT * mn, 1e-12f);
    for (int k = 0; k < 3; ++k) { p[k] = __expf((mn - d[k]) * it); zp += p[k]; }
    int b = 0; float bs = -1e30f;
    for (int k = 0; k < 3; ++k) { float s = SU[q * 3 + k] + p[k] * (HKW / zp); if (s > bs) { bs = s; b = k; } }
    PR[UI[q]] = CL[q * 3 + b];
}
"""),
]


def _kernels():
    if not _K:
        from concurrent.futures import ThreadPoolExecutor

        from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

        g2 = P["GAM"] / math.log(2.0)
        hdr = HDR.format(LM=10 * P["KPC"], KS0=math.sqrt(2.0 * g2), ERSH=math.exp(-P["RSHIFT"]), **P)
        with ThreadPoolExecutor(len(SRC)) as pool:
            bins = list(pool.map(lambda it: _nvrtc_compile(hdr + it[1], it[0][0], nvcc_options=["--no-cache"])[0], SRC))
        for (names, _), binary in zip(SRC, bins):
            _K.update(_cuda_load_module(binary, list(names)))
    return _K


def _buffers(n, m, dev):
    T = torch
    f32, f16, i32, i16 = T.float32, T.float16, T.int32, T.int16
    L, M, st, nu, cap, hk = 10 * P["KPC"], P["NHARD"] + 10 * P["KPC"], P["STEPS"] + 1, P["NU"], P["CAP"], P["HK_K"]
    ws = T.zeros(1140 + 130 * L + 48 * st, device=dev, dtype=f32)
    o = 0
    def sl(sz, dt=f32, sh=None):
        nonlocal o
        t = ws[o:o + sz]
        o += sz
        t = t.view(dt) if dt != f32 else t
        return t.view(*sh) if sh else t
    B = dict(ws=ws, sm=sl(16), cnt=sl(80, i32), vc=sl(16, i32), nc=sl(4, i32),
             cs=sl(L * 64, f32, (L, 64)), cc=sl(L, i32), qs=sl(L * 64, f32, (L, 64)), qc=sl(L, i32),
             hi=sl(1024, i32), rho=sl(st * 16, f32, (st, 16)), G=sl(st * 16, f32, (st, 16)), vm=sl(st * 16, i32, (st, 16)))
    for dt, grp in [
        (f32, [((n + m, 64), "A Z"), ((n + m,), "lq ZN"), ((m,), "qn"), ((L, 64), "C1"), ((L,), "C1N"),
               ((M, 64), "P"), ((M,), "PN P3 W SW di"), ((M, L), "dt KW DK"), ((L, L), "M2"),
               ((M, 16), "R X ZV DV AP"), ((16,), "vs"), ((nu * 3,), "su cv"), ((nu * 3, 48), "rv"), ((nu * 3, 49, 49), "gb")]),
        (f16, [((n + m, 64), "ZH"), ((m, 64), "qt"), ((L, 64), "C1H"), ((M, 64), "PH"), ((M, 16), "VH"), ((nu, 64), "zu"), ((nu * 3, hk, 48), "vhk")]),
        (i16, [((n,), "y16 rb rj"), ((M,), "pl")]),
        (i32, [((4,), "mt"), ((10 * cap,), "vt"), ((nu,), "ui"), ((nu * 3,), "cl")]),
        (T.int64, [((m,), "pr")]),
    ]:
        for sh, nms in grp:
            for nm in nms.split():
                B[nm] = T.empty(sh, device=dev, dtype=dt)
    e60, z60 = T.eye(60, device=dev), T.zeros(60, 60, device=dev)
    B.update(sd=T.zeros(L, device=dev, dtype=i32), e10=T.eye(10, device=dev), e60=e60, e120=T.eye(120, device=dev) * 1.5,
             z60=z60, iz60=T.cat([e60, z60], 1), o1=T.ones(n, 1, device=dev), z17=T.zeros(60, 17, device=dev),
             ed=T.eye(P["RANKD"], device=dev, dtype=T.float64))
    return B


def run(tx, ty, vx, B):
    T, K = torch, _kernels()
    n, d = tx.shape
    m, R, L = vx.shape[0], P["R"], 10 * P["KPC"]
    M, smv, g, nu = P["NHARD"] + L, P["SMV"], P["GAM"], P["NU"]
    ga = lambda s: [B[k] for k in s.split()]
    def go(nm, gr, args, blk=256):
        K[nm](grid=(gr, 1, 1) if isinstance(gr, int) else gr, block=(blk, 1, 1), args=args)
    ch = lambda a: T.linalg.cholesky_ex(a)[0]
    chb = lambda a, e: ch(T.stack([a, e]))[0]
    def sm(a):
        c = a.norm()
        x = T.cat([T.cat([B["z60"], a / c], 1), B["iz60"]], 0)
        for _ in range(P["NS"]):
            x = x @ T.addmm(B["e120"], x, x, alpha=-0.5)
        return x[:60, 60:] * c.sqrt()
    T.backends.cuda.matmul.allow_tf32 = True
    B["ws"].zero_()
    raw = T.cat([tx, vx]).float()
    xx = raw * raw.norm(dim=1, keepdim=True).clamp_min_(1e-6).pow_(-P["NPOW"]).mul_(d ** (P["NPOW"] / 2))
    x = xx[:n]
    y1h = F.one_hot(ty.long(), 10).float()
    cnt = y1h.sum(0)
    main = T.cuda.current_stream()
    if "s" not in _ST:
        _ST["s"] = T.cuda.Stream(priority=-1)
    side = _ST["s"]
    side.wait_stream(main)
    with T.cuda.stream(side):
        Bx = x.T @ x
        S = (T.cat([x, B["o1"]], 1).T @ (y1h[:, :, None] * x[:, None, :]).view(n, 10 * d)).view(d + 1, 10, d)
    Al = (y1h.T @ raw[:n]).mul_((cnt * n).rsqrt()[:, None]).T
    C = 1 - 1 / n + 1e-3
    AA = Al.T @ Al
    H = T.add(B["e10"], AA, alpha=-1 / C)
    Bm = T.addmm(B["e60"] * (1 / C), Al, T.cholesky_solve(Al.T, chb(H, B["e10"])), alpha=P["LDA_S"] / C ** 2)
    k = d / Bm.trace()
    bb = 0.5 + 0.5 * k / C
    K10 = AA + H * (bb / (0.5 * k * P["LDA_S"] / C ** 2))
    Nm = T.addmm(B["e60"], Al, T.cholesky_solve(Al.T, chb(K10, B["e10"])), alpha=-1).div_(bb)
    Bm.mul_(k)
    main.wait_stream(side)
    rc = 1.0 / cnt
    mu = S[d] * rc[:, None]
    sig = T.baddbmm(S[:d].transpose(0, 1) * rc[:, None, None], mu[:, :, None], mu[:, None, :], beta=P["SHR"], alpha=-P["SHR"])
    Lc = ch(sig.add_(Nm, alpha=1 - P["SHR"]))
    Li = T.linalg.solve_triangular(Lc, B["e60"].expand(10, d, d), upper=False)
    Pc = Li.transpose(1, 2) @ Li
    Dl = x[:R][None] - mu[:, None]
    J = T.bmm(Dl, Pc)
    lg = (Dl * J).sum(2).add_(Lc.diagonal(dim1=1, dim2=2).log().sum(1)[:, None], alpha=2.0).mul_(-0.5 * P["QT"])
    p = T.softmax(lg.T, 1)
    Gv = J.transpose(0, 1)
    Kv = T.bmm(p[:, None, :], Gv).squeeze(1)
    df = T.bmm((y1h[:R] - p)[:, None, :], Gv).squeeze(1)
    Fm = T.addmm((J * p.T[:, :, None]).view(-1, d).T @ J.view(-1, d), Kv.T, Kv, alpha=-1)
    side.wait_stream(main)
    with T.cuda.stream(side):
        E = x[:R].T @ df
        Fi = T.cholesky_inverse(ch(T.addcmul(Fm, B["e60"], Fm.trace() * (P["NATD"] / d))))
    sq = sm(Fm)
    fm = sq @ sm(sq)
    fm = fm + fm.T
    w0, w1, bl = P["UW0"], P["UW1"], P["BLEND"]
    U = T.addcmul(B["e60"] * (1 - w0 - w1 + w0 * bl), fm, w0 * (1 - bl) * d / fm.trace()).add_(Bm, alpha=w1)
    Au = U.double()
    C2 = Au @ (Au @ x[:P["RANKD"]].T.double())
    Fu = Au @ C2
    Bu = C2.T @ Fu
    Bu = Bu + Bu.T
    Bu.diagonal().add_(1e-12 * Bu.trace())
    V = T.linalg.solve_triangular(chb(Bu, B["ed"]), Fu.T, upper=False).T.float().mul_(math.sqrt(2.0))
    main.wait_stream(side)
    Kv2 = Fi @ V
    L0 = E @ Kv2
    Nv = Bx @ V
    L1 = Nv @ (V.T @ Kv2)
    Ld = T.addcmul(L0, (Nv * L0).sum() / (Nv * L1).sum(), L1, value=-1)
    Nn = T.addcmul(V, (V.square().sum() / Ld.square().sum()).sqrt(), Ld, value=-P["NAT"])
    Tm = Nn.mul_(((V * Nv).sum() / (Nn * (Bx @ Nn)).sum()).sqrt())
    T.mm(xx, T.cat([Tm, B["z17"]], 1), out=B["A"])
    go("f1", (n + m + 7) // 8, ga("A lq sm") + [n, m])
    go("f2", (n + m + 7) // 8, ga("A lq sm") + [ty] + ga("cnt y16 sd vt vc Z ZH ZN qt qn") + [n, m])
    zt, zth, ztn, sd = B["Z"][:n], B["ZH"][:n], B["ZN"][:n], B["sd"]
    go("ly1", (n + 7) // 8, [T.mm(zth, zth[sd].T, out_dtype=T.float32), ztn[sd], zt] + ga("y16 cs cc") + [n])
    go("cf", (L + 7) // 8, ga("cs cc") + [zt, sd] + ga("C1 C1H C1N C1N pl W SW") + [0])
    go("mh", (n + 7) // 8, [T.mm(zth, B["C1H"].T, out_dtype=T.float32), B["C1N"], ztn] + ga("y16 rb rj hi") + [n])
    go("ht", 1, ga("hi mt"), 32)
    go("cp", (n + 7) // 8, [zt, ztn] + ga("y16 rb rj mt P PH PN P3 pl W SW qs qc") + [n])
    go("cf", (L + 7) // 8, ga("qs qc C1 sd P PH PN P3 pl W SW") + [1])
    T.backends.cuda.matmul.allow_tf32 = False
    T.mm(B["P"], B["C1"].T, out=B["dt"])
    go("fp", (M + 7) // 8, ga("dt P3 C1N W SW pl KW DK di R") + [M])
    C1, C1N = B["C1"], B["C1N"]
    KMM = T.addmm(C1N, C1, C1.T, beta=-g, alpha=2 * g).sub_(C1N[:, None], alpha=g).clamp_max_(0.0).exp_()
    KMM.diagonal().add_(P["JIT"])
    T.addmm(KMM, B["KW"].T, B["DK"], out=B["M2"])
    QT = T.linalg.solve_triangular(ch(B["M2"]), B["DK"].T, upper=False)
    gr4, gpv, nper = (M + 63) // 64, (M * 16 + 255) // 256, ((M + 32 * smv - 1) // (32 * smv)) * 32
    rho, G, vm = B["rho"], B["G"], B["vm"]
    for s in range(P["STEPS"] + 1):
        DU = T.mm(QT.T, T.mm(QT, B["R"]))
        go("zr", gr4, [B["R"], DU, B["di"], B["ZV"], rho[s], M])
        ls = int(s == P["STEPS"])
        go("dm", gr4, ga("ZV DV X SW") + [rho[s], rho[max(0, s - 1)], G[max(0, s - 1)], vm[s], s, ls, M])
        if ls:
            go("pv", gpv, ga("X SW") + [vm[s]] + ga("VH vs AP") + [0, M])
            go("fr", ((m + 127) // 128, 1, 1), ga("qt qn PH PN VH vs SW DV AP pr nc ui cl su vt vc") + [m, M, M + 32, n, 1], 128)
        else:
            go("pv", gpv, ga("DV SW") + [vm[s]] + ga("VH vs AP") + [1, M])
            go("fr", ((M + 127) // 128, smv, 1), ga("PH PN PH PN VH vs SW DV AP pr nc ui cl su vt vc") + [M, M, nper, n, 0], 128)
            go("dg", gr4, ga("DV AP") + [G[s], M])
            go("rx", gpv, ga("X R DV AP") + [G[s], M])
    go("gu", nu // 4, ga("ZH ui nc zu") + [n], 128)
    DUH = T.mm(B["zu"], B["ZH"].T)
    go("htop", nu * 3 // 4, [DUH] + ga("Z ZN vt vc nc ui cl vhk rv cv") + [n, n + m], 128)
    GI = T.bmm(B["vhk"].transpose(1, 2), B["vhk"], out_dtype=T.float32)
    go("hpk", nu * 3, [GI] + ga("rv cv nc gb"))
    go("hf", (nu + 255) // 256, ga("nc ui cl su cv") + [ch(B["gb"]), B["pr"]])
    return B["pr"]


def flash_hknn_d3(train_x, train_y, test_x):
    T = torch
    k = (train_x.data_ptr(), train_y.data_ptr(), test_x.data_ptr(), len(train_x), len(test_x))
    h = _G.get(k)
    if h:
        return h()
    sk = (tuple(train_x.shape), tuple(test_x.shape), str(train_x.device))
    if sk not in _G:
        st = [train_x, train_y, test_x]
        b = _buffers(len(train_x), len(test_x), train_x.device)
        s = T.cuda.Stream()
        s.wait_stream(T.cuda.current_stream())
        with T.cuda.stream(s):
            run(*st, b)
            run(*st, b)
        T.cuda.current_stream().wait_stream(s)
        g = T.cuda.CUDAGraph()
        with T.cuda.graph(g):
            o = run(*st, b)
        _G[sk] = (g, st, o, b)
        _G[k] = lambda: (g.replay(), o)[1]
        gc.collect()
        gc.freeze()
        for _ in range(WARM):
            g.replay()
        T.cuda.synchronize()
    g, st, o, _ = _G[sk]
    for buf, x in zip(st, (train_x, train_y, test_x)):
        if buf.data_ptr() != x.data_ptr():
            buf.copy_(x)
    g.replay()
    return o


if __name__ == "__main__":
    import mnist
    print(mnist.score(flash_hknn_d3, difficulty=3), "ms per call")
