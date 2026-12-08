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
__device__ __forceinline__ unsigned short f2h(float x) {{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}}
__device__ __forceinline__ void mma16(float* c, const unsigned* a, unsigned b0, unsigned b1) {{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, "
                 "{{%0,%1,%2,%3}};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ unsigned ph2(float lo, float hi) {{  // packed half2
    unsigned h;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    return h;
}}
__device__ __forceinline__ float fex2(float x) {{
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}}
__device__ __forceinline__ float wsum(float v) {{
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}}
"""

SRC = {
    # rows scaled toward norm sqrt(60) -> XX (col 60 = 1); train rows also into their class's slot of XS:
    # [xx, 1, 0, 0, 0, raw, 0, 0, 0, 0]. One warp per row.
    "prep": r"""
extern "C" __global__ void prep(const float* __restrict__ tx, const float* __restrict__ vx,
                                const long long* __restrict__ ty, float* __restrict__ XX, float* __restrict__ XS,
                                int* __restrict__ cnt, unsigned short* __restrict__ Y16, int n, int m) {
    int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n + m) return;
    const float* s = row < n ? tx + (size_t)row * 60 : vx + (size_t)(row - n) * 60;
    bool hi = lane < 28;
    float a = s[lane], b = hi ? s[lane + 32] : 0.f;
    float nr = sqrtf(wsum(a * a + b * b));
    float sc = exp2f(-NPOW * log2f(fmaxf(nr, 1e-6f))) * SC0;
    float xa = a * sc, xb = hi ? b * sc : (lane == 28 ? 1.f : 0.f);
    float* d = XX + (size_t)row * 64;
    d[lane] = xa;
    d[lane + 32] = xb;
    if (row < n) {
        int c = (int)ty[row], seg = c * 8 + (blockIdx.x & 7), slot = 0;  // 8 sub-counters per class
        if (lane == 0) { slot = atomicAdd(cnt + seg, 1); Y16[row] = (unsigned short)c; }
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot < SEG) {
            float* x = XS + ((size_t)seg * SEG + slot) * 128;
            x[lane] = xa;
            x[lane + 32] = xb;
            x[64 + lane] = a;
            x[96 + lane] = b;
        }
    }
}
""",
    # one block (1024 threads) per class: LDA shrinkage target Nm from the class sums, the class's shrunk
    # Gaussian, its precision by Gauss-Jordan; writes the class's block of PAUG (row 60 = -mu' P) and log det
    "gram": r"""
extern "C" __global__ void __launch_bounds__(256) gram(const float* __restrict__ A, const float* __restrict__ Bm, int ld,
                                                      int sstride, int scap, const int* __restrict__ cnt, int usecnt,
                                                      float* __restrict__ OUT, float* __restrict__ CS, int usecs) {
    // OUT[blockIdx.y] (64 x 64) += A_seg' B_seg over one segment of rows (row stride ld) by TF32 mma.sync, then
    // atomics; segment blockIdx.y * gridDim.x + blockIdx.x holds cnt[seg] rows (scap without usecnt). With usecs,
    // also the sums of columns 64..127 of A (the raw class sums)
    __shared__ __align__(16) float As[32 * 72], Bs[32 * 72];
    int seg = blockIdx.y * gridDim.x + blockIdx.x, nr = usecnt ? min(cnt[seg], scap) : scap;
    if (nr <= 0) return;
    A += (size_t)seg * sstride;
    Bm += (size_t)seg * sstride;
    int t = threadIdx.x, w = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
    int ri = (w >> 1) * 16 + g, cj = (w & 1) * 32;
    float acc[16], cs = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; ++e) acc[e] = 0.f;
    float4 va[2], vb[2];
    auto fetch = [&](int r0) {  // the next 32-row chunk into registers (zeros past the segment)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int rr = (t + 256 * h) >> 4, c4 = ((t + 256 * h) & 15) * 4;
            bool ok = r0 + rr < nr;
            va[h] = ok ? *(const float4*)(A + (size_t)(r0 + rr) * ld + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            vb[h] = ok ? *(const float4*)(Bm + (size_t)(r0 + rr) * ld + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    fetch(0);
    for (int r0 = 0; r0 < nr; r0 += 32) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int rr = (t + 256 * h) >> 4, c4 = ((t + 256 * h) & 15) * 4;
            *(float4*)(As + rr * 72 + c4) = va[h];
            *(float4*)(Bs + rr * 72 + c4) = vb[h];
        }
        if (usecs) {  // raw sums: thread (column t % 64, rows t / 64 + 4 k)
            for (int rr = r0 + (t >> 6); rr < min(r0 + 32, nr); rr += 4) cs += A[(size_t)rr * ld + 64 + (t & 63)];
        }
        __syncthreads();
        if (r0 + 32 < nr) fetch(r0 + 32);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const float* ap = As + (ks * 8 + tg) * 72 + ri;
            unsigned a0 = __float_as_uint(ap[0]), a1 = __float_as_uint(ap[8]);
            unsigned a2 = __float_as_uint(ap[288]), a3 = __float_as_uint(ap[296]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float* bp = Bs + (ks * 8 + tg) * 72 + cj + nt * 8 + g;
                unsigned b0 = __float_as_uint(bp[0]), b1 = __float_as_uint(bp[288]);
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};" : "+f"(acc[4 * nt]), "+f"(acc[4 * nt + 1]), "+f"(acc[4 * nt + 2]),
                             "+f"(acc[4 * nt + 3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }
    float* o = OUT + (size_t)blockIdx.y * 4096;
    #pragma unroll
    for (int e = 0; e < 16; ++e)
        atomicAdd(o + (ri + ((e & 3) >> 1) * 8) * 64 + cj + (e >> 2) * 8 + 2 * tg + (e & 1), acc[e]);
    if (usecs) atomicAdd(CS + blockIdx.y * 64 + (t & 63), cs);
}
""",
    "small1": r"""
#define FULL 0xffffffffu
__device__ float wgj16(float* m, int nv) {
    // one warp inverts a 16 x 16 tile in registers (lane l: row l / 2, columns 8 (l % 2) + q); identity
    // beyond nv; returns the log determinant in every lane
    int l = threadIdx.x & 31, i = l >> 1, h = l & 1;
    float ldet = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k < nv) {
            float p = __shfl_sync(FULL, m[k & 7], 2 * k + (k >> 3));
            float cik = __shfl_sync(FULL, m[k & 7], 2 * i + (k >> 3));
            float rk[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) rk[q] = __shfl_sync(FULL, m[q], 2 * k + h);
            float inv = __frcp_rn(p);
            ldet += __logf(p);
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                int j = h * 8 + q;
                float v = m[q] - cik * rk[q] * inv;
                if (i == k) v = rk[q] * inv;
                if (j == k) v = (i == k) ? inv : -cik * inv;
                m[q] = v;
            }
        }
    }
    return ldet;
}
__device__ void gj16s(float* M, int nv) {
    // the block inverts the 16 x 16 shared tile M (identity beyond nv), one element per thread, by the same
    // arithmetic as wgj16. A rolled loop keeps the NVRTC compile (the warm-up) short; the panel inversions, which
    // dominate, keep the unrolled register version
    int t = threadIdx.x, i = t >> 4, j = t & 15;
    for (int k = 0; k < nv; ++k) {
        __syncthreads();
        float v;
        if (t < 256) {
            float cik = M[i * 16 + k], rk = M[k * 16 + j], inv = __frcp_rn(M[k * 17]);
            v = M[t] - cik * rk * inv;
            if (i == k) v = rk * inv;
            if (j == k) v = (i == k) ? inv : -cik * inv;
        }
        __syncthreads();
        if (t < 256) M[t] = v;
    }
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(1024) small1(const float* __restrict__ MOM, const float* __restrict__ RSUM,
                                                         float* __restrict__ PAUG,
                                                         float* __restrict__ LD, float* __restrict__ MU, int n) {
    __shared__ __align__(16) float S[64 * 64];
    __shared__ __align__(16) float A[64 * 16], AK[64 * 16];
    __shared__ float H[16 * 16], K10[16 * 16], AA[16 * 16];
    __shared__ __align__(16) float RT[16 * 64], CC[64 * 16], CT[64 * 16], PI[16 * 16];
    __shared__ float mu[64], cv[16], scal[4];
    int t = threadIdx.x, c = blockIdx.x, i = t >> 4, j0 = t & 15;
    const float C = 1.f - 1.f / n + 1e-3f;
    float m[4];  // this thread's entries of the class covariance tile: row i, columns 4 j0 + q (loads in flight)
    if (i < 60 && j0 < 15) {
        float4 v = *(const float4*)(MOM + ((size_t)c * 64 + i) * 64 + 4 * j0);
        m[0] = v.x; m[1] = v.y; m[2] = v.z; m[3] = v.w;
    } else {
        m[0] = m[1] = m[2] = m[3] = 0.f;
    }
    if (t < 16) cv[t] = t < 10 ? MOM[((size_t)t * 64 + 60) * 64 + 60] : 1.f;
    __syncthreads();
    float rc = 1.f / cv[c];
    if (t < 64) mu[t] = t < 60 ? MOM[((size_t)c * 64 + 60) * 64 + t] * rc : 0.f;
    {
        int r = t >> 4, j = t & 15;
        A[t] = (r < 60 && j < 10) ? RSUM[j * 64 + r] * rsqrtf(cv[j] * n) : 0.f;
    }
    __syncthreads();
    if (t < 256) {
        int a = t >> 4, b = t & 15;
        float s = 0.f;
        for (int r = 0; r < 64; ++r) s += A[r * 16 + a] * A[r * 16 + b];
        AA[t] = s;
        H[t] = (a == b ? 1.f : 0.f) - s / C;
    }
    gj16s(H, 10);  // H^-1
    if (t < 32) {
        float tr = 0.f;  // trace(A H^-1 A') = sum_ab H^-1_ab AA_ba
        for (int e = t; e < 256; e += 32) tr += H[e] * AA[e];
        tr = wsum(tr);
        float trB = 60.f / C + LDA_S / (C * C) * tr;
        float k = 60.f / trB, b = 0.5f + 0.5f * k / C;
        scal[0] = b;
        scal[1] = b / (0.5f * k * LDA_S / (C * C));
    }
    __syncthreads();
    float b = scal[0], beta = scal[1];
    if (t < 256) {
        int a = t >> 4, bb = t & 15;
        K10[t] = (a < 10 && bb < 10) ? (1.f - beta / C) * AA[t] + (a == bb ? beta : 0.f) : (a == bb ? 1.f : 0.f);
    }
    gj16s(K10, 10);
    {
        int r = t >> 4, j = t & 15;
        float s = 0.f;
        for (int q = 0; q < 10; ++q) s += A[r * 16 + q] * K10[q * 16 + j];
        AK[t] = s;
    }
    __syncthreads();
    {
        float ak[10];
        #pragma unroll
        for (int r = 0; r < 10; ++r) ak[r] = AK[i * 16 + r];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int j = 4 * j0 + q;
            if (i < 60 && j < 60) {
                const float4* a4 = (const float4*)(A + j * 16);
                float4 x = a4[0], y = a4[1], z = a4[2];
                float nm = (i == j ? 1.f : 0.f) - (ak[0] * x.x + ak[1] * x.y + ak[2] * x.z + ak[3] * x.w + ak[4] * y.x +
                                                   ak[5] * y.y + ak[6] * y.z + ak[7] * y.w + ak[8] * z.x + ak[9] * z.y);
                m[q] = SHR * (m[q] * rc - mu[i] * mu[j]) + (1.f - SHR) * nm / b;
            } else {
                m[q] = (i == j) ? 1.f : 0.f;
            }
        }
    }
    // blocked Gauss-Jordan: four 16-pivot panels, each inverted by one warp, then rank-16 updates
    float ldet = 0.f;
    const float4* RT4 = (const float4*)RT;
    #pragma unroll 1
    for (int pb = 0; pb < 4; ++pb) {
        bool ib = (i >> 4) == pb, jb = (j0 >> 2) == pb;
        int jc = 4 * (j0 & 3);
        __syncthreads();
        if (ib) *(float4*)(RT + (i & 15) * 64 + 4 * j0) = make_float4(m[0], m[1], m[2], m[3]);
        if (jb) *(float4*)(CC + i * 16 + jc) = make_float4(m[0], m[1], m[2], m[3]);
        __syncthreads();
        if (t < 32) {
            int o = (t >> 1) * 64 + pb * 16 + (t & 1) * 8;
            #pragma unroll
            float pm[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) pm[q] = RT[o + q];
            ldet += wgj16(pm, 16);
            #pragma unroll
            for (int q = 0; q < 8; ++q) PI[(t >> 1) * 16 + (t & 1) * 8 + q] = pm[q];
        }
        __syncthreads();
        {
            float s = 0.f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) s -= CC[i * 16 + r] * PI[r * 16 + j0];
            CT[i * 16 + j0] = s;
        }
        __syncthreads();
        if (jb) {
            float4 v = *(const float4*)((ib ? PI + (i & 15) * 16 : CT + i * 16) + jc);
            m[0] = v.x; m[1] = v.y; m[2] = v.z; m[3] = v.w;
        } else {
            const float4* cf = (const float4*)(ib ? PI + (i & 15) * 16 : CT + i * 16);
            float k[16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) { float4 v = cf[r]; k[4 * r] = v.x; k[4 * r + 1] = v.y; k[4 * r + 2] = v.z; k[4 * r + 3] = v.w; }
            if (ib) m[0] = m[1] = m[2] = m[3] = 0.f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float4 v = RT4[r * 16 + j0];
                m[0] += k[r] * v.x; m[1] += k[r] * v.y; m[2] += k[r] * v.z; m[3] += k[r] * v.w;
            }
        }
    }
    *(float4*)(S + i * 64 + 4 * j0) = make_float4(m[0], m[1], m[2], m[3]);
    __syncthreads();
    // PAUG (64 x 640): [P_c ; -mu' P_c] in the class's 64 columns, zero padding
    for (int e = t; e < 4096; e += blockDim.x) {
        int r = e >> 6, j = e & 63;
        float v = 0.f;
        if (j < 60) {
            if (r < 60) v = S[e];
            else if (r == 60) { for (int q = 0; q < 60; ++q) v -= mu[q] * S[q * 64 + j]; }
        }
        PAUG[(size_t)r * 640 + c * 64 + j] = v;
    }
    if (t < 64) MU[c * 64 + t] = mu[t];
    if (t == 0) LD[c] = ldet;
}
""",
    "fisher": r"""
extern "C" __global__ void fisher(const float* __restrict__ XX, const float* __restrict__ MU,
                                  const float* __restrict__ LD, float* __restrict__ JB, float* __restrict__ AB, int R) {
    int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= R) return;
    float x0 = XX[(size_t)r * 64 + lane], x1 = XX[(size_t)r * 64 + 32 + lane];
    if (lane >= 28) x1 = 0.f;
    float j0[10], j1[10], lg[10], mx = -1e30f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        j0[c] = JB[(size_t)r * 640 + c * 64 + lane];
        j1[c] = JB[(size_t)r * 640 + c * 64 + 32 + lane];
        float m = wsum((x0 - MU[c * 64 + lane]) * j0[c] + (x1 - MU[c * 64 + 32 + lane]) * j1[c]);
        lg[c] = -0.5f * QT * (m + LD[c]);
        mx = fmaxf(mx, lg[c]);
    }
    float z = 0.f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) { lg[c] = __expf(lg[c] - mx); z += lg[c]; }
    float k0 = 0.f, k1 = 0.f;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        float p = lg[c] / z;
        AB[((size_t)r * 10 + c) * 64 + lane] = p * j0[c];
        AB[((size_t)r * 10 + c) * 64 + 32 + lane] = p * j1[c];
        k0 += p * j0[c];
        k1 += p * j1[c];
    }
    size_t o = ((size_t)R * 10 + r) * 64;
    AB[o + lane] = -k0; AB[o + 32 + lane] = -k1;
    JB[o + lane] = k0; JB[o + 32 + lane] = k1;
}
""",
    # one block (1024 threads): U = (1 - UW0) I + UW0 [BLEND I + (1 - BLEND) 60 m / tr m], m = sym(sq sqrt(sq)),
    # sq = sqrt(F), both square roots by NSIT coupled Newton-Schulz steps (60 x 60 in shared memory)
    "small2": r"""
__device__ __forceinline__ int swh(int r, int wc) { return (r << 5) + (wc ^ ((r & 7) << 2)); }  // half2 words, swizzled
template <int NX>
__device__ __forceinline__ void mmh(const unsigned* X0, const unsigned* X1, const unsigned* Y, float (*c)[16], int ra, int cb,
                                    int g, int tg) {
    // the warp's 16 x 32 strip (rows ra.., columns cb..) of X @ Y for symmetric 64 x 64 fp16 tiles (fp32 accumulate);
    // Y is read as its transpose so every operand load is conflict-free
    #pragma unroll
    for (int x = 0; x < NX; ++x)
        #pragma unroll
        for (int e = 0; e < 16; ++e) c[x][e] = 0.f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int w0 = ks * 8 + tg;
        unsigned b[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int rb = cb + nt * 8 + g;
            b[nt][0] = Y[swh(rb, w0)];
            b[nt][1] = Y[swh(rb, w0 + 4)];
        }
        #pragma unroll
        for (int x = 0; x < NX; ++x) {
            const unsigned* X = x ? X1 : X0;
            unsigned a[4] = {X[swh(ra, w0)], X[swh(ra + 8, w0)], X[swh(ra, w0 + 4)], X[swh(ra + 8, w0 + 4)]};
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) mma16(c[x] + 4 * nt, a, b[nt][0], b[nt][1]);
        }
    }
}
__device__ float bsum8(float v, float* red) {  // 256 threads
    v = wsum(v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w];
    __syncthreads();
    return s;
}
extern "C" __global__ void __launch_bounds__(256) small2(const float* __restrict__ FM, float* __restrict__ U) {
    // U = (1 - UW0 + UW0 BLEND) I + UW0 (1 - BLEND) 60 F^(3/4) / tr: F^(1/2) and then its square root by coupled
    // Newton-Schulz (NSIT steps each, Frobenius-normalized starts); the trace normalization makes scales irrelevant
    __shared__ __align__(16) unsigned SM[3 * 2048];
    unsigned *Ys = SM, *Zs = SM + 2048, *Ts = SM + 4096;
    float* red = (float*)Ts;  // reductions only run while Ts is dead
    int t = threadIdx.x, w = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
    int ra = (w >> 1) * 16 + g, cb = (w & 1) * 32;
    int ri[16], ci[16], wd[8];
    float a[16], sq[16], o[2][16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        ri[e] = ra + (((e & 3) >> 1) << 3);
        ci[e] = cb + (e >> 2) * 8 + 2 * tg + (e & 1);
        a[e] = FM[ri[e] * 64 + ci[e]];
    }
    #pragma unroll
    for (int p = 0; p < 8; ++p) wd[p] = swh(ri[2 * p], ci[2 * p] >> 1);  // word of elements 2p, 2p + 1
#define EYE(e) ((ri[e] == ci[e] && ri[e] < 60) ? 1.f : 0.f)
#define PUT(M, v) _Pragma("unroll") for (int p = 0; p < 8; ++p) M[wd[p]] = ph2(v(2 * p), v(2 * p + 1));
    for (int stage = 0; stage < 2; ++stage) {
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) ss += a[e] * a[e];
        float inv = rsqrtf(bsum8(ss, red));
#define VA(e) (a[e] * inv)
        PUT(Ys, VA)
        PUT(Zs, EYE)
        __syncthreads();
        for (int it = 0; it < NSIT; ++it) {
            mmh<1>(Zs, Zs, Ys, o, ra, cb, g, tg);
#define VT(e) (1.5f * EYE(e) - 0.5f * o[0][e])
            PUT(Ts, VT)
            __syncthreads();
            mmh<2>(Ys, Zs, Ts, o, ra, cb, g, tg);
            __syncthreads();
#define V0(e) (o[0][e])
#define V1(e) (o[1][e])
            PUT(Ys, V0)
            PUT(Zs, V1)
            __syncthreads();
        }
        #pragma unroll
        for (int e = 0; e < 16; ++e) { a[e] = o[0][e]; if (stage == 0) sq[e] = a[e]; }
        __syncthreads();
    }
#define VS(e) (sq[e])
#define VF(e) (a[e])
    PUT(Ys, VS)
    PUT(Zs, VF)
    __syncthreads();
    mmh<1>(Ys, Ys, Zs, o, ra, cb, g, tg);
    __syncthreads();
    float* F32 = (float*)SM;  // 64 x 64 fp32 over Ys and Zs
    #pragma unroll
    for (int e = 0; e < 16; ++e) F32[ri[e] * 64 + ci[e]] = o[0][e];
    __syncthreads();
    float trc = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; ++e) { o[0][e] += F32[ci[e] * 64 + ri[e]]; trc += EYE(e) * o[0][e]; }
    float trm = bsum8(trc, red);
    float sc = UW0 * (1.f - BLEND) * 60.f / trm, di = (1.f - UW0) + UW0 * BLEND;
    #pragma unroll
    for (int e = 0; e < 16; ++e) U[ri[e] * 64 + ci[e]] = sc * o[0][e] + di * EYE(e);
}
""",
    "feat1": r"""
extern "C" __global__ void feat1(const float* __restrict__ XX, const float* __restrict__ W,
                                 const long long* __restrict__ ty, unsigned short* __restrict__ KH,
                                 float* __restrict__ LQ, float* __restrict__ SUMS,
                                 int n, int m) {
    __shared__ float red[3][8];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + w;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
    if (row < n + m) {
        size_t o = (size_t)row * 64;
        float x0 = XX[o + lane], x1 = lane < 28 ? XX[o + 32 + lane] : 0.f;
        float q2 = fmaxf(wsum(W[o + lane] * x0 + W[o + 32 + lane] * x1), 1e-12f);
        float lq = 0.5f * logf(q2), iq = rsqrtf(q2);
        if (row < n) {
            KH[o + lane] = f2h(x0 * iq);
            KH[o + 32 + lane] = f2h(lane < 28 ? x1 * iq : (lane == 28 ? lq : (lane == 29 ? lq * lq : 0.f)));
            s0 = q2; s1 = lq; s2 = lq * lq;
        } else if (lane == 0) {
            LQ[row - n] = lq;
        }
    }
    if (lane == 0) { red[0][w] = s0; red[1][w] = s1; red[2][w] = s2; }
    __syncthreads();
    if (threadIdx.x < 3) {
        float s = 0.f;
        for (int q = 0; q < 8; ++q) s += red[threadIdx.x][q];
        atomicAdd(SUMS + threadIdx.x, s);
    }
}
""",
    # per test row (one warp): q = [2g Pm s^2 W / Q, 2g c^2 log Q, -g c^2, 0, 0] (fp16)
    "feat2": r"""
extern "C" __global__ void feat2(const float* __restrict__ QW, const float* __restrict__ LQ,
                                 const float* __restrict__ SUMS, unsigned short* __restrict__ QH, int n, int m) {
    int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= m) return;
    float pm = SUMS[0] / n, e1 = SUMS[1] / n, e2 = SUMS[2] / n;
    float h = 0.5f * logf(pm);
    float s2 = 1.f / (1.f + 0.25f * (e2 - 2.f * h * e1 + h * h));
    float c2 = 0.25f * pm * s2;
    float lq = LQ[r];
    float f = 2.f * GAM * pm * s2 * __expf(-lq) * 1.4426950409f;
    size_t o = (size_t)r * 64;
    QH[o + lane] = f2h(f * QW[o + lane]);
    float v = lane < 28 ? f * QW[o + 32 + lane] : (lane == 28 ? 2.885390082f * GAM * c2 * lq : (lane == 29 ? -1.4426950409f * GAM * c2 : 0.f));
    QH[o + 32 + lane] = f2h(v);
}
""",
    "parzen": r"""
__device__ __forceinline__ unsigned pex2(float lo, float hi) {  // 2^lo, 2^hi as packed half2
    unsigned h, r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(h));
    return r;
}
__device__ __forceinline__ void cpa16(void* dst, const void* src, int bytes) {
    unsigned sa = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sa), "l"(src), "r"(bytes));
}
#define KS 72  // padded key row (halves): conflict-free fragment loads
extern "C" __global__ void __launch_bounds__(128) parzen(const unsigned* __restrict__ Q, const unsigned* __restrict__ Kg,
                                                        const unsigned* __restrict__ Y2, float* __restrict__ ACC,
                                                        float* __restrict__ MX, int m, int n, int nper) {
    // Parzen class sums: 2^(q . k) against one-hot labels, keys split over blockIdx.y; per row the running max (log2
    // units) and the class sums relative to it. Warp: 32 query rows (two m16 tiles); block: 128 rows; key tiles of 32
    __shared__ __align__(16) unsigned short Ks[3][32 * KS];
    int t = threadIdx.x, w = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
    int row0 = blockIdx.x * 128 + w * 32, sp = blockIdx.y;
    int k0 = sp * nper, kend = min(n, k0 + nper), nb = (kend - k0 + 31) >> 5;
    unsigned qf[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r = row0 + mt * 16 + g;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            qf[mt][ks][0] = r < m ? Q[r * 32 + ks * 8 + tg] : 0u;
            qf[mt][ks][1] = r + 8 < m ? Q[(r + 8) * 32 + ks * 8 + tg] : 0u;
            qf[mt][ks][2] = r < m ? Q[r * 32 + ks * 8 + 4 + tg] : 0u;
            qf[mt][ks][3] = r + 8 < m ? Q[(r + 8) * 32 + ks * 8 + 4 + tg] : 0u;
        }
    }
    float acc[2][2][4], mr[2][2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        mr[mt][0] = mr[mt][1] = -1e30f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[mt][e >> 2][e & 3] = 0.f;
    }
    auto load = [&](int buf, int kb) {
        #pragma unroll
        for (int c = t; c < 256; c += 128) {
            int kr = c >> 3, part = c & 7, key = kb + kr;
            cpa16(&Ks[buf][kr * KS + part * 8], Kg + (size_t)min(key, n - 1) * 32 + part * 4, key < kend ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;");
    };
    load(0, k0);
    if (nb > 1) load(1, k0 + 32);
    for (int b = 0; b < nb; ++b) {
        int kb = k0 + b * 32;
        if (b + 1 < nb) asm volatile("cp.async.wait_group 1;"); else asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (b + 2 < nb) load((b + 2) % 3, kb + 64);
        const unsigned short* Kt = Ks[b % 3];
        float s[2][4][4];
        #pragma unroll
        for (int e = 0; e < 32; ++e) s[e >> 4][(e >> 2) & 3][e & 3] = 0.f;
        unsigned kbase = (unsigned)__cvta_generic_to_shared(Kt + ((lane >> 4) * 8 + (lane & 7)) * KS + ((lane >> 3) & 1) * 8);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            #pragma unroll
            for (int np = 0; np < 2; ++np) {  // key tiles 2 np, 2 np + 1 by one ldmatrix.x4
                unsigned b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(kbase + (np * 16 * KS + ks * 16) * 2));
                mma16(s[0][2 * np], qf[0][ks], b[0], b[1]);
                mma16(s[1][2 * np], qf[1][ks], b[0], b[1]);
                mma16(s[0][2 * np + 1], qf[0][ks], b[2], b[3]);
                mma16(s[1][2 * np + 1], qf[1][ks], b[2], b[3]);
            }
        }
        if (kb + 32 > kend) {
            #pragma unroll
            for (int e = 0; e < 32; ++e)
                if (kb + ((e >> 2) & 3) * 8 + 2 * tg + (e & 1) >= kend) s[e >> 4][(e >> 2) & 3][e & 3] = -1e30f;
        }
        // one-hot label fragments (B operand, k = key, n = class): keys kb + 16 j + 2 tg (+1, +8, +9)
        unsigned lb[2][2];  // labels of keys kb + 16 j + 2 tg (+1) and (+8, +9), two 16-bit lanes each
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            lb[j][0] = Y2[(kb >> 1) + 8 * j + tg];
            lb[j][1] = Y2[(kb >> 1) + 8 * j + 4 + tg];
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float mx = mr[mt][hh];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[mt][nt][2 * hh], s[mt][nt][2 * hh + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float sc = fex2(mr[mt][hh] - mx);
                mr[mt][hh] = mx;
                acc[mt][0][2 * hh] *= sc; acc[mt][0][2 * hh + 1] *= sc;
                acc[mt][1][2 * hh] *= sc; acc[mt][1][2 * hh + 1] *= sc;
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned a[4];
                a[0] = pex2(s[mt][2 * j][0] - mr[mt][0], s[mt][2 * j][1] - mr[mt][0]);
                a[1] = pex2(s[mt][2 * j][2] - mr[mt][1], s[mt][2 * j][3] - mr[mt][1]);
                a[2] = pex2(s[mt][2 * j + 1][0] - mr[mt][0], s[mt][2 * j + 1][1] - mr[mt][0]);
                a[3] = pex2(s[mt][2 * j + 1][2] - mr[mt][1], s[mt][2 * j + 1][3] - mr[mt][1]);
                #pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    unsigned cls = (ct * 8 + g) * 0x10001u;
                    mma16(acc[mt][ct], a, __vcmpeq2(lb[j][0], cls) & 0x3C003C00u, __vcmpeq2(lb[j][1], cls) & 0x3C003C00u);
                }
            }
        }
    }
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int r = row0 + mt * 16 + g + 8 * hh;
            if (r < m) {
                if (tg == 0) MX[(size_t)r * gridDim.y + sp] = mr[mt][hh];
                float* o = ACC + ((size_t)r * gridDim.y + sp) * 16 + 2 * tg;
                *(float2*)o = make_float2(acc[mt][0][2 * hh], acc[mt][0][2 * hh + 1]);
                *(float2*)(o + 8) = make_float2(acc[mt][1][2 * hh], acc[mt][1][2 * hh + 1]);
            }
        }
    }
}
""",
    "vote": r"""
extern "C" __global__ void vote(const float* __restrict__ ACC, const float* __restrict__ MX, long long* __restrict__ out,
                                int m, int S) {
    // thread per (row, split), S a power of two <= 32: undo each split's max offset, sum, argmax
    int t = blockIdx.x * blockDim.x + threadIdx.x, r = t / S, sp = t % S;
    bool ok = r < m;
    float mx = ok ? MX[t] : -1e30f, M = mx;
    for (int o = 1; o < S; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    float w = ok ? fex2(mx - M) : 0.f, s[10];
    const float4* a = (const float4*)(ACC + (size_t)(ok ? t : 0) * 16);
    float4 x = a[0], y = a[1], z = a[2];
    s[0] = x.x; s[1] = x.y; s[2] = x.z; s[3] = x.w; s[4] = y.x; s[5] = y.y; s[6] = y.z; s[7] = y.w; s[8] = z.x; s[9] = z.y;
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        s[c] *= w;
        for (int o = 1; o < S; o <<= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
    if (ok && sp == 0) {
        int b = 0;
        #pragma unroll
        for (int c = 1; c < 10; ++c) if (s[c] > s[b]) b = c;
        out[r] = b;
    }
}
""",
}


def _kernels():
    if not _K:
        # compiled in parallel, and without NVRTC's on-disk cache: a short warm-up that writes no files (the
        # scorer's staging write, timed, slows more often after a long warm-up or one that wrote files)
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
    ws = torch.zeros(45824, **f32)  # zeroed every call: class moments, raw sums, Fisher Gram, sums, counters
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
    rs = R * 11 // 128  # Fisher Gram over 128 segments of rows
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
    if hit:  # the tensors the graph was captured on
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
