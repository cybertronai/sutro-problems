"""MNIST difficulty 2: matrix-free Flash-RBF Fisher-PCG in a closed-form learned metric.
No backprop, no Triton; one CUDA graph of cuBLAS/cuSOLVER ops and NVRTC tensor-core kernels.
Credits: @spartanhaden, @sigkillme0 (#125), @sjbaebae, @islamborghini, @brunosag.
"""
import gc
import math

import torch

torch.backends.cuda.matmul.allow_tf32 = True
P = {
    "NPOW": 0.6, "LDA_S": 3.0, "SHR": 0.7, "QT": 0.15, "R": 2048,
    "UW0": 0.8, "UW1": 0.196, "NS": 4, "BLEND": 0.02,
    "KPC": 24, "NHARD": 4096, "GAM": 0.02, "RIDGE": 0.1, "JIT": 1e-4,
    "STEPS": 5, "SEG": 208, "SMV": 12,
}
WARM = 160
_G = {}
_K = {}

HDR = r"""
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
    (("prep", "fisher"), r"""
extern "C" __global__ void prep(const float* __restrict__ tx, const float* __restrict__ vx,
                                const long long* __restrict__ ty, float* __restrict__ XX, float* __restrict__ XS,
                                int* __restrict__ cnt, unsigned short* __restrict__ Y, int* __restrict__ SD, int n, int m) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n + m) return;
    const float* s = r < n ? tx + r * 60 : vx + (r - n) * 60;
    float a = s[l], b = l < 28 ? s[l + 32] : 0.f;
    float sc = exp2f(-NPOW * log2f(fmaxf(sqrtf(wsum(a * a + b * b)), 1e-6f))) * SC0;
    float xa = a * sc, xb = l < 28 ? b * sc : (l == 28 ? 1.f : 0.f);
    XX[r * 64 + l] = xa; XX[r * 64 + 32 + l] = xb;
    if (r < n) {
        int c = (int)ty[r], sb = blockIdx.x & 7, sg = c * 8 + sb, sl = 0;
        if (l == 0) {
            sl = atomicAdd(cnt + sg, 1); Y[r] = (unsigned short)c;
            if (sl < (KPC / 8)) SD[c * KPC + sb * (KPC / 8) + sl] = r;
        }
        sl = __shfl_sync(0xffffffffu, sl, 0);
        if (sl < SEG) {
            float* x = XS + (sg * SEG + sl) * 128;
            x[l] = xa; x[l + 32] = xb; x[64 + l] = a; x[96 + l] = b;
        }
    }
}
extern "C" __global__ void fisher(const float* __restrict__ XX, const float* __restrict__ MU, const float* __restrict__ LD,
                                  float* __restrict__ JB, float* __restrict__ AB, int R) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= R) return;
    float x0 = XX[r * 64 + l], x1 = l < 28 ? XX[r * 64 + 32 + l] : 0.f, j0[10], j1[10], lg[10], mx = -1e30f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        j0[c] = JB[r * 640 + c * 64 + l]; j1[c] = JB[r * 640 + c * 64 + 32 + l];
        lg[c] = -0.5f * QT * (wsum((x0 - MU[c * 64 + l]) * j0[c] + (x1 - MU[c * 64 + 32 + l]) * j1[c]) + LD[c]);
        mx = fmaxf(mx, lg[c]);
    }
    float z = 0.f, k0 = 0.f, k1 = 0.f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) { lg[c] = __expf(lg[c] - mx); z += lg[c]; }
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        float p = lg[c] / z;
        AB[(r * 10 + c) * 64 + l] = p * j0[c]; AB[(r * 10 + c) * 64 + 32 + l] = p * j1[c];
        k0 += p * j0[c]; k1 += p * j1[c];
    }
    int o = (R * 10 + r) * 64;
    AB[o + l] = -k0; AB[o + 32 + l] = -k1; JB[o + l] = k0; JB[o + 32 + l] = k1;
}
"""),
    (("gram",), r"""
extern "C" __global__ void __launch_bounds__(256) gram(const float* __restrict__ A, const float* __restrict__ Bm, int ld,
                                                      int ss, int sc, const int* __restrict__ cnt, int uc,
                                                      float* __restrict__ OUT, float* __restrict__ CS, int ucs) {
    __shared__ __align__(16) float As[32 * 72], Bs[32 * 72];
    int sg = blockIdx.y * gridDim.x + blockIdx.x, nr = uc ? min(cnt[sg], sc) : sc;
    if (nr <= 0) return;
    A += sg * ss; Bm += sg * ss;
    int t = threadIdx.x, w = t >> 5, l = t & 31, g = l >> 2, tg = l & 3, ri = (w >> 1) * 16 + g, cj = (w & 1) * 32;
    float ac[16], cs = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; ++e) ac[e] = 0.f;
    float4 va[2], vb[2], z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    auto ft = [&](int r0) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int rr = (t + 256 * h) >> 4, c4 = ((t + 256 * h) & 15) * 4;
            bool ok = r0 + rr < nr;
            va[h] = ok ? *(const float4*)(A + (r0 + rr) * ld + c4) : z4;
            vb[h] = ok ? *(const float4*)(Bm + (r0 + rr) * ld + c4) : z4;
        }
    };
    ft(0);
    for (int r0 = 0; r0 < nr; r0 += 32) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int rr = (t + 256 * h) >> 4, c4 = ((t + 256 * h) & 15) * 4;
            *(float4*)(As + rr * 72 + c4) = va[h]; *(float4*)(Bs + rr * 72 + c4) = vb[h];
        }
        if (ucs) for (int rr = r0 + (t >> 6); rr < min(r0 + 32, nr); rr += 4) cs += A[rr * ld + 64 + (t & 63)];
        __syncthreads();
        if (r0 + 32 < nr) ft(r0 + 32);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float* ap = As + (ks * 8 + tg) * 72 + ri;
            unsigned a0 = __float_as_uint(ap[0]), a1 = __float_as_uint(ap[8]), a2 = __float_as_uint(ap[288]), a3 = __float_as_uint(ap[296]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float* bp = Bs + (ks * 8 + tg) * 72 + cj + nt * 8 + g;
                unsigned b0 = __float_as_uint(bp[0]), b1 = __float_as_uint(bp[288]);
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(ac[4 * nt]), "+f"(ac[4 * nt + 1]), "+f"(ac[4 * nt + 2]), "+f"(ac[4 * nt + 3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }
    float* o = OUT + blockIdx.y * 4096;
    #pragma unroll
    for (int e = 0; e < 16; ++e) atomicAdd(o + (ri + ((e & 3) >> 1) * 8) * 64 + cj + (e >> 2) * 8 + 2 * tg + (e & 1), ac[e]);
    if (ucs) atomicAdd(CS + blockIdx.y * 64 + (t & 63), cs);
}
"""),
    (("small1",), r"""
__device__ float wgj16(float* m) {
    int l = threadIdx.x & 31, i = l >> 1, h = l & 1; float ld = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float p = __shfl_sync(0xffffffffu, m[k & 7], 2 * k + (k >> 3));
        float cik = __shfl_sync(0xffffffffu, m[k & 7], 2 * i + (k >> 3)), rk[8], iv = __frcp_rn(p);
        #pragma unroll
        for (int q = 0; q < 8; ++q) rk[q] = __shfl_sync(0xffffffffu, m[q], 2 * k + h);
        ld += __logf(p);
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            int j = h * 8 + q; float v = m[q] - cik * rk[q] * iv;
            m[q] = j == k ? (i == k ? iv : -cik * iv) : (i == k ? rk[q] * iv : v);
        }
    }
    return ld;
}
__device__ void gj16s(float* M) {
    int t = threadIdx.x, i = t >> 4, j = t & 15;
    for (int k = 0; k < 10; ++k) {
        __syncthreads();
        float v = 0.f;
        if (t < 256) {
            float cik = M[i * 16 + k], rk = M[k * 16 + j], iv = __frcp_rn(M[k * 17]);
            v = j == k ? (i == k ? iv : -cik * iv) : (i == k ? rk * iv : M[t] - cik * rk * iv);
        }
        __syncthreads();
        if (t < 256) M[t] = v;
    }
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(1024) small1(const float* __restrict__ MO, const float* __restrict__ RS,
                                                          float* __restrict__ PG, float* __restrict__ LD,
                                                          float* __restrict__ MU, float* __restrict__ BM, int n) {
    __shared__ __align__(16) float S[4096], A[1024], AK[1024], RT[1024], CC[1024], CT[1024];
    __shared__ float H[256], K10[256], AA[256], PI[256], mu[64], cv[16], sc[4];
    int t = threadIdx.x, c = blockIdx.x, i = t >> 4, j0 = t & 15;
    const float C = 1.f - 1.f / n + 1e-3f;
    float m[4] = {0.f, 0.f, 0.f, 0.f};
    if (i < 60 && j0 < 15) *(float4*)m = *(const float4*)(MO + (c * 64 + i) * 64 + 4 * j0);
    if (t < 16) cv[t] = t < 10 ? MO[(t * 64 + 60) * 64 + 60] : 1.f;
    __syncthreads();
    float rc = 1.f / cv[c];
    if (t < 64) mu[t] = t < 60 ? MO[(c * 64 + 60) * 64 + t] * rc : 0.f;
    A[t] = (i < 60 && j0 < 10) ? RS[j0 * 64 + i] * rsqrtf(cv[j0] * n) : 0.f;
    __syncthreads();
    if (t < 256) {
        int a = t >> 4, b = t & 15; float s = 0.f;
        for (int r = 0; r < 64; ++r) s += A[r * 16 + a] * A[r * 16 + b];
        AA[t] = s; H[t] = (a == b ? 1.f : 0.f) - s / C;
    }
    gj16s(H);
    if (t < 32) {
        float tr = 0.f;
        for (int e = t; e < 256; e += 32) tr += H[e] * AA[e];
        float k = 60.f / (60.f / C + LDA_S / (C * C) * wsum(tr)), b = 0.5f + 0.5f * k / C;
        sc[0] = b; sc[1] = b / (0.5f * k * LDA_S / (C * C)); sc[2] = k;
    }
    __syncthreads();
    float b = sc[0], bt = sc[1], ksc = sc[2];
    if (c == 0) {
        float s = 0.f;
        for (int q = 0; q < 10; ++q) s += A[i * 16 + q] * H[q * 16 + j0];
        AK[t] = s; __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int j2 = 4 * j0 + q; float d = 0.f;
            if (i < 60 && j2 < 60) {
                for (int r2 = 0; r2 < 10; ++r2) d += AK[i * 16 + r2] * A[j2 * 16 + r2];
                d = ksc * ((i == j2 ? 1.f / C : 0.f) + (LDA_S / (C * C)) * d);
            }
            BM[i * 64 + j2] = d;
        }
        __syncthreads();
    }
    if (t < 256) {
        int a = t >> 4, bb = t & 15;
        K10[t] = (a < 10 && bb < 10) ? (1.f - bt / C) * AA[t] + (a == bb ? bt : 0.f) : (a == bb ? 1.f : 0.f);
    }
    gj16s(K10);
    { float s = 0.f; for (int q = 0; q < 10; ++q) s += A[i * 16 + q] * K10[q * 16 + j0]; AK[t] = s; }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int j = 4 * j0 + q;
        if (i < 60 && j < 60) {
            float d = 0.f;
            for (int r = 0; r < 10; ++r) d += AK[i * 16 + r] * A[j * 16 + r];
            m[q] = SHR * (m[q] * rc - mu[i] * mu[j]) + (1.f - SHR) * ((i == j ? 1.f : 0.f) - d) / b;
        } else m[q] = i == j ? 1.f : 0.f;
    }
    float ld = 0.f;
    const float4* RT4 = (const float4*)RT;
    #pragma unroll 1
    for (int pb = 0; pb < 4; ++pb) {
        bool ib = (i >> 4) == pb, jb = (j0 >> 2) == pb; int jc = 4 * (j0 & 3);
        __syncthreads();
        if (ib) *(float4*)(RT + (i & 15) * 64 + 4 * j0) = *(float4*)m;
        if (jb) *(float4*)(CC + i * 16 + jc) = *(float4*)m;
        __syncthreads();
        if (t < 32) {
            int o = (t >> 1) * 64 + pb * 16 + (t & 1) * 8; float pm[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) pm[q] = RT[o + q];
            ld += wgj16(pm);
            #pragma unroll
            for (int q = 0; q < 8; ++q) PI[(t >> 1) * 16 + (t & 1) * 8 + q] = pm[q];
        }
        __syncthreads();
        { float s = 0.f; for (int r = 0; r < 16; ++r) s -= CC[i * 16 + r] * PI[r * 16 + j0]; CT[i * 16 + j0] = s; }
        __syncthreads();
        const float* cf = ib ? PI + (i & 15) * 16 : CT + i * 16;
        if (jb) *(float4*)m = *(const float4*)(cf + jc);
        else {
            if (ib) m[0] = m[1] = m[2] = m[3] = 0.f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float4 v = RT4[r * 16 + j0]; float kr = cf[r];
                m[0] += kr * v.x; m[1] += kr * v.y; m[2] += kr * v.z; m[3] += kr * v.w;
            }
        }
    }
    *(float4*)(S + i * 64 + 4 * j0) = *(float4*)m;
    __syncthreads();
    for (int e = t; e < 4096; e += 1024) {
        int r = e >> 6, j = e & 63; float v = 0.f;
        if (j < 60) { if (r < 60) v = S[e]; else if (r == 60) { for (int q = 0; q < 60; ++q) v -= mu[q] * S[q * 64 + j]; } }
        PG[r * 640 + c * 64 + j] = v;
    }
    if (t < 64) MU[c * 64 + t] = mu[t];
    if (t == 0) LD[c] = ld;
}
"""),
    (("f1", "f2", "ly1", "cf", "mh", "ht", "cp"), r"""
extern "C" __global__ void f1(float* __restrict__ A, float* __restrict__ L, float* __restrict__ S, int n, int m) {
    __shared__ float rd[3][8];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, r = blockIdx.x * 8 + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    if (r < n + m) {
        int o = r * 64; float a0 = A[o + l], a1 = l < 28 ? A[o + 32 + l] : 0.f;
        float q2 = fmaxf(wsum(a0 * a0 + a1 * a1), 1e-12f), iq = rsqrtf(q2), lq = 0.5f * logf(q2);
        A[o + l] = a0 * iq; if (l < 28) A[o + 32 + l] = a1 * iq;
        if (l == 0) L[r] = lq;
        if (r < n) { s0 = q2; s1 = lq; s2 = lq * lq; }
    }
    if (l == 0) { rd[0][w] = s0; rd[1][w] = s1; rd[2][w] = s2; }
    __syncthreads();
    if (threadIdx.x < 3) { float s = 0.f; for (int q = 0; q < 8; ++q) s += rd[threadIdx.x][q]; atomicAdd(S + threadIdx.x, s); }
}
extern "C" __global__ void f2(const float* __restrict__ A, const float* __restrict__ L, const float* __restrict__ S,
                              float* __restrict__ Z, unsigned short* __restrict__ ZH, float* __restrict__ ZN,
                              unsigned short* __restrict__ QH, float* __restrict__ QN, int n, int m) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n + m) return;
    float pm = S[0] / n, e1 = S[1] / n, e2 = S[2] / n, h = 0.5f * logf(pm);
    float sd = sqrtf(pm) * rsqrtf(1.f + 0.25f * (e2 - 2.f * h * e1 + h * h));
    int o = r * 64; float z0 = A[o + l] * sd, z1 = l < 28 ? A[o + 32 + l] * sd : (l == 28 ? (L[r] - h) * 0.5f * sd : 0.f);
    if (r < n) {
        float zn = wsum(z0 * z0 + z1 * z1);
        Z[o + l] = z0; Z[o + 32 + l] = z1; ZH[o + l] = f2h(z0); ZH[o + 32 + l] = f2h(z1);
        if (l == 0) ZN[r] = zn;
    } else prbf(z0, z1, l, QH, QN, r - n);
}
extern "C" __global__ void ly1(const float* __restrict__ SC, const float* __restrict__ CN, const float* __restrict__ Z,
                               const unsigned short* __restrict__ Y, float* __restrict__ CS, int* __restrict__ CC, int n) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= n) return;
    int k0 = (int)Y[r] * KPC, b = l;
    float v = l < KPC ? SC[r * LM + k0 + l] - 0.5f * CN[k0 + l] : -1e30f;
    wmax(v, b); int id = k0 + b;
    atomicAdd(CS + id * 64 + l, Z[r * 64 + l]);
    if (l < 29) atomicAdd(CS + id * 64 + 32 + l, Z[r * 64 + 32 + l]);
    if (l == 0) atomicAdd(CC + id, 1);
}
extern "C" __global__ void cf(const float* __restrict__ S, const int* __restrict__ C, const float* __restrict__ F,
                              const int* __restrict__ SD, float* __restrict__ O, unsigned short* __restrict__ OH,
                              float* __restrict__ ON, float* __restrict__ O3, unsigned short* __restrict__ PL,
                              float* __restrict__ W, float* __restrict__ SW, int md) {
    int l = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5); if (r >= LM) return;
    int c = C[r], fr = md ? r : SD[r], sl = md ? (NH + r) : r, o = sl * 64;
    float v0 = c > 0 ? S[r * 64 + l] / c : F[fr * 64 + l];
    float v1 = l < 29 ? (c > 0 ? S[r * 64 + 32 + l] / c : F[fr * 64 + 32 + l]) : 0.f, n2 = wsum(v0 * v0 + v1 * v1);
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
    float z0 = Z[r * 64 + l], z1 = l < 29 ? Z[r * 64 + 32 + l] : 0.f;
    if (ih) {
        P[sl * 64 + l] = z0; P[sl * 64 + 32 + l] = z1; prbf(z0, z1, l, PH, PN, sl);
        if (l == 0) { P3[sl] = ZN[r]; PL[sl] = (unsigned short)c; W[sl] = 1.f; SW[sl] = 1.f; }
    } else { atomicAdd(QS + sl * 64 + l, z0); if (l < 29) atomicAdd(QS + sl * 64 + 32 + l, z1); if (l == 0) atomicAdd(QC + sl, 1); }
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
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(h));
    return r;
}
__device__ __forceinline__ void c16(void* d, const void* s, int b) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"((unsigned)__cvta_generic_to_shared(d)), "l"(s), "r"(b));
}
#define KS 72
#define VS 24
extern "C" __global__ void __launch_bounds__(128) fr(
    const unsigned* __restrict__ Q, const float* __restrict__ QN, const unsigned* __restrict__ Kg,
    const float* __restrict__ KN, const unsigned* __restrict__ Vg, const float* __restrict__ VI,
    const float* __restrict__ SW, const float* __restrict__ D, float* __restrict__ AP, long long* __restrict__ PR,
    int mq, int mk, int np0, int md) {
    __shared__ __align__(16) unsigned short Ks[3][32 * KS], Vs[3][32 * VS];
    __shared__ __align__(16) float KNs[3][32];
    int t = threadIdx.x, w = t >> 5, l = t & 31, g = l >> 2, tg = l & 3;
    int row0 = blockIdx.x * 128 + w * 32, sp = blockIdx.y;
    int k0 = sp * np0, ke = min(mk, k0 + np0), nb = (ke - k0 + 31) >> 5;
    if (nb <= 0) return;
    unsigned qf[2][4][4]; float qn[2][2], ac[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = row0 + mt * 16 + g, r1 = r0 + 8;
        qn[mt][0] = r0 < mq ? QN[r0] : -1e30f; qn[mt][1] = r1 < mq ? QN[r1] : -1e30f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            qf[mt][ks][0] = r0 < mq ? Q[r0 * 32 + ks * 8 + tg] : 0u; qf[mt][ks][1] = r1 < mq ? Q[r1 * 32 + ks * 8 + tg] : 0u;
            qf[mt][ks][2] = r0 < mq ? Q[r0 * 32 + ks * 8 + 4 + tg] : 0u; qf[mt][ks][3] = r1 < mq ? Q[r1 * 32 + ks * 8 + 4 + tg] : 0u;
        }
    }
    #pragma unroll
    for (int e = 0; e < 16; ++e) ac[e >> 3][(e >> 2) & 1][e & 3] = 0.f;
    auto ld = [&](int bf, int kb) {
        #pragma unroll
        for (int c = t; c < 256; c += 128) {
            int kr = c >> 3, p = c & 7, ky = kb + kr;
            c16(&Ks[bf][kr * KS + p * 8], Kg + min(ky, mk - 1) * 32 + p * 4, ky < ke ? 16 : 0);
        }
        if (t < 64) { int kr = t >> 1, p = t & 1, ky = kb + kr; c16(&Vs[bf][kr * VS + p * 8], Vg + min(ky, mk - 1) * 8 + p * 4, ky < ke ? 16 : 0); }
        else if (t < 96) { int kr = t - 64, ky = kb + kr; asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"((unsigned)__cvta_generic_to_shared(&KNs[bf][kr])), "l"(KN + min(ky, mk - 1)), "r"(ky < ke ? 4 : 0)); }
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
        for (int ks = 0; ks < 4; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                unsigned bm[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(bm[0]), "=r"(bm[1]), "=r"(bm[2]), "=r"(bm[3]) : "r"(kb0 + (np * 16 * KS + ks * 16) * 2));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) { mma16(s[mt][2 * np], qf[mt][ks], bm[0], bm[1]); mma16(s[mt][2 * np + 1], qf[mt][ks], bm[2], bm[3]); }
            }
        unsigned vb0 = (unsigned)__cvta_generic_to_shared(Vt + (((l >> 3) & 1) * 8 + (l & 7)) * VS + (l >> 4) * 8), vb[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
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
                float bv = -1e30f; int bc = 0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) if (cl[q] < 10) {
                    float vv = ac[mt][q >> 1][2 * h + (q & 1)] * sc[q];
                    if (vv > bv) { bv = vv; bc = cl[q]; }
                }
                for (int o = 1; o <= 2; o <<= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oc = __shfl_xor_sync(0xffffffffu, bc, o);
                    if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
                }
                if (tg == 0 && r < mq) PR[r] = bc;
            }
        }
}
"""),
]


def _kernels():
    if not _K:
        from concurrent.futures import ThreadPoolExecutor

        from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

        g2 = P["GAM"] / math.log(2.0)
        hdr = HDR.format(SC0=60 ** (P["NPOW"] / 2), LM=10 * P["KPC"], KS0=math.sqrt(2.0 * g2), **P)
        with ThreadPoolExecutor(len(SRC)) as pool:
            bins = list(pool.map(lambda it: _nvrtc_compile(hdr + it[1], it[0][0], nvcc_options=["--no-cache"])[0], SRC))
        for (names, _), binary in zip(SRC, bins):
            _K.update(_cuda_load_module(binary, list(names)))
    return _K


def _buffers(n, m, dev):
    T = torch
    f32, f16, i32, i16 = T.float32, T.float16, T.int32, T.int16
    R, L, M, st = P["R"], 10 * P["KPC"], P["NHARD"] + 10 * P["KPC"], P["STEPS"] + 1
    ws = T.zeros(46816 + 130 * L + 48 * st, device=dev, dtype=f32)
    o = 0
    def sl(sz, dt=f32, sh=None):
        nonlocal o
        t = ws[o:o + sz]
        o += sz
        t = t.view(dt) if dt != f32 else t
        return t.view(*sh) if sh else t
    B = dict(ws=ws, MO=sl(40960, f32, (10, 64, 64)), RS=sl(640), FM=sl(4096, f32, (64, 64)), sm=sl(16), cnt=sl(80, i32),
             cs=sl(L * 64, f32, (L, 64)), cc=sl(L, i32), qs=sl(L * 64, f32, (L, 64)), qc=sl(L, i32),
             hi=sl(1024, i32), rho=sl(st * 16, f32, (st, 16)), G=sl(st * 16, f32, (st, 16)), vm=sl(st * 16, i32, (st, 16)))
    for dt, grp in [
        (f32, [((80 * P["SEG"], 128), "XS"), ((n + m, 64), "XX A"), ((64, 640), "PG"), ((16,), "LD vs"), ((10, 64), "MU"),
               ((64, 64), "BM"), ((R * 11, 64), "JB AB"), ((n + m,), "lq"), ((n, 64), "Z"), ((n,), "ZN"), ((m,), "qn"),
               ((L, 64), "C1"), ((L,), "C1N"), ((M, 64), "P"), ((M,), "PN P3 W SW di"), ((M, L), "dt KW DK"), ((L, L), "M2"),
               ((M, 16), "R X ZV DV AP")]),
        (f16, [((n, 64), "ZH"), ((m, 64), "qt"), ((L, 64), "C1H"), ((M, 64), "PH"), ((M, 16), "VH")]),
        (i16, [((n,), "y16 rb rj"), ((M,), "pl")]),
        (i32, [((4,), "mt")]),
        (T.int64, [((m,), "pr")]),
    ]:
        for sh, nms in grp:
            for nm in nms.split():
                B[nm] = T.empty(sh, device=dev, dtype=dt)
    e60, z60 = T.eye(60, device=dev), T.zeros(60, 60, device=dev)
    B.update(sd=T.zeros(L, device=dev, dtype=i32), e60=e60, e120=T.eye(120, device=dev) * 1.5, z60=z60, iz60=T.cat([e60, z60], 1), z4=T.zeros(60, 4, device=dev))
    return B


def run(tx, ty, vx, B):
    T, K = torch, _kernels()
    n, m, R, L = tx.shape[0], vx.shape[0], P["R"], 10 * P["KPC"]
    M, SG, smv, g = P["NHARD"] + L, P["SEG"], P["SMV"], P["GAM"]
    ga = lambda s: [B[k] for k in s.split()]
    def go(nm, gr, args, blk=256):
        K[nm](grid=(gr, 1, 1) if isinstance(gr, int) else gr, block=(blk, 1, 1), args=args)
    def sm(a):
        c = a.norm()
        x = T.cat([T.cat([B["z60"], a / c], 1), B["iz60"]], 0)
        for _ in range(P["NS"]):
            x = x @ T.addmm(B["e120"], x, x, alpha=-0.5)
        return x[:60, 60:] * c.sqrt()
    T.backends.cuda.matmul.allow_tf32 = True
    B["ws"].zero_()
    go("prep", (n + m + 7) // 8, [tx, vx, ty] + ga("XX XS cnt y16 sd") + [n, m])
    go("gram", (8, 10, 1), ga("XS XS") + [128, SG * 128, SG, B["cnt"], 1, B["MO"], B["RS"], 1])
    go("small1", 10, ga("MO RS PG LD MU BM") + [n], 1024)
    T.mm(B["XX"][:R], B["PG"], out=B["JB"][:R * 10].view(R, 640))
    go("fisher", (R + 7) // 8, ga("XX MU LD JB AB") + [R])
    rs = R * 11 // 128
    go("gram", 128, ga("AB JB") + [64, rs * 64, rs, B["cnt"], 0, B["FM"], B["FM"], 0])
    sq = sm(B["FM"][:60, :60])
    fm = sq @ sm(sq)
    fm = fm + fm.T
    w0, w1, bl = P["UW0"], P["UW1"], P["BLEND"]
    u = T.addcmul(B["e60"] * (1 - w0 - w1 + w0 * bl), fm, w0 * (1 - bl) * 60 / fm.trace()).add_(B["BM"][:60, :60], alpha=w1)
    T.mm(B["XX"][:, :60], T.cat([T.linalg.cholesky_ex(T.stack([u, B["e60"]]))[0][0], B["z4"]], 1), out=B["A"])
    go("f1", (n + m + 7) // 8, ga("A lq sm") + [n, m])
    go("f2", (n + m + 7) // 8, ga("A lq sm Z ZH ZN qt qn") + [n, m])
    ZH, sd = B["ZH"], B["sd"]
    go("ly1", (n + 7) // 8, [T.mm(ZH, ZH[sd].T, out_dtype=T.float32), B["ZN"][sd]] + ga("Z y16 cs cc") + [n])
    go("cf", (L + 7) // 8, ga("cs cc Z sd C1 C1H C1N C1N pl W SW") + [0])
    go("mh", (n + 7) // 8, [T.mm(ZH, B["C1H"].T, out_dtype=T.float32)] + ga("C1N ZN y16 rb rj hi") + [n])
    go("ht", 1, ga("hi mt"), 32)
    go("cp", (n + 7) // 8, ga("Z ZN y16 rb rj mt P PH PN P3 pl W SW qs qc") + [n])
    go("cf", (L + 7) // 8, ga("qs qc C1 sd P PH PN P3 pl W SW") + [1])
    T.backends.cuda.matmul.allow_tf32 = False
    T.mm(B["P"], B["C1"].T, out=B["dt"])
    go("fp", (M + 7) // 8, ga("dt P3 C1N W SW pl KW DK di R") + [M])
    C1, C1N = B["C1"], B["C1N"]
    KMM = T.addmm(C1N, C1, C1.T, beta=-g, alpha=2 * g).sub_(C1N[:, None], alpha=g).clamp_max_(0.0).exp_()
    KMM.diagonal().add_(P["JIT"])
    T.addmm(KMM, B["KW"].T, B["DK"], out=B["M2"])
    QT = T.linalg.solve_triangular(T.linalg.cholesky_ex(B["M2"])[0], B["DK"].T, upper=False)
    gr16, gpv, nper = (M + 63) // 64, (M * 16 + 255) // 256, ((M + 32 * smv - 1) // (32 * smv)) * 32
    rho, G, vm = B["rho"], B["G"], B["vm"]
    for s in range(P["STEPS"] + 1):
        DU = T.mm(QT.T, T.mm(QT, B["R"]))
        go("zr", gr16, [B["R"], DU, B["di"], B["ZV"], rho[s], M])
        ls = int(s == P["STEPS"])
        go("dm", gr16, ga("ZV DV X SW") + [rho[s], rho[max(0, s - 1)], G[max(0, s - 1)], vm[s], s, ls, M])
        if ls:
            go("pv", gpv, ga("X SW") + [vm[s]] + ga("VH vs AP") + [0, M])
            go("fr", ((m + 127) // 128, 1, 1), ga("qt qn PH PN VH vs SW DV AP pr") + [m, M, M + 32, 1], 128)
        else:
            go("pv", gpv, ga("DV SW") + [vm[s]] + ga("VH vs AP") + [1, M])
            go("fr", ((M + 127) // 128, smv, 1), ga("PH PN PH PN VH vs SW DV AP pr") + [M, M, nper, 0], 128)
            go("dg", gr16, ga("DV AP") + [G[s], M])
            go("rx", gpv, ga("X R DV AP") + [G[s], M])
    return B["pr"]


def flash_pcg_d2(train_x, train_y, test_x):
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
    print(mnist.score(flash_pcg_d2, difficulty=2), "ms per call")
