"""D5: Zero-Triton NVRTC 384-Wide Fisher-Taught Ladder (readable source).

Regenerates submission.py (20,404 bytes) byte-for-byte via:
    python minify.py readable.py submission.py

Architecture & Lineage:
- Builds on @cyanseek (#158, metric-d5-20261212, and #157): channel-major
  Ladder layout, nested 20/48-neighbor Cholesky-prefix geometry readout,
  lookahead AdamW, and shared gradient-metric teacher.
- Builds on @spartanhaden (#143, #139, #129, #121; retaining the HazyResearch/
  ThunderKittens acknowledgment from #143), @sjbaebae (#140, #135), @brunosag
  (#148 parallel --no-cache NVRTC pattern), @Mizar-107 (#152, #153),
  @sigkillme0 (#125, #127), @islamborghini (#124), @SethTS, @likelytobelaura,
  Rasmus et al. (Ladder Networks), and Vincent & Bengio (2002) HKNN.
- Zero Triton; zero floating-point atomicAdd; 1-warp (32-thread) register-only
  Ladder kernels (ef/eb/df/db); step counter s.j incremented on-stream after ad;
  full per-call state reset.
"""
import gc, math, torch as t, torch.nn.functional as F

from torch import cat as TT, where as TW, addmm as TA, addcmul as TM, bmm as TB, cholesky_solve as CS

from torch.linalg import cholesky_ex as TC, solve_triangular as TS

# Per-device CUDA-graph cache and compiled NVRTC kernel dict.
C_, K_ = {}, {}

DV, HF, FL, LG = "cuda", t.float16, t.float32, t.long

# ---------------------------------------------------------------------------
# All 12 NVRTC CUDA Kernels (compiled once per process with --no-cache)
# ---------------------------------------------------------------------------
CU = r"""
// 16-byte vectorized FP16 load/store helpers and LeakyReLU combinator scale.
#define Q4(a) (*(uint4*)(a))
#define CQ4(a) (*(const uint4*)(a))
#define R2(p,a,b) uint4 a=CQ4(p),b=CQ4((p)+8)
#define W2(p,a,b) Q4(p)=a;Q4((p)+8)=b
#define G1(a) ((unsigned short*)&(a))
#define K1 (1.f/1.1f)

// Scalar FP16 conversion and full-warp butterfly sum reduction.
__device__ __forceinline__ unsigned short f2h(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float h2f(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float ws(float v) {
    #pragma unroll
    for (int i = 0; i < 5; ++i) v += __shfl_xor_sync(~0u, v, 16 >> i);
    return v;
}

// ef: 1-warp (32-thread) Ladder encoder forward (512 elements per warp):
// channel-wise batch norm + Gaussian noise injection + ReLU (or affine head).
extern "C" __global__ void __launch_bounds__(32) ef(
    const unsigned short* __restrict__ X,
    const float* __restrict__ P0,
    float* __restrict__ Ro,
    unsigned short* __restrict__ A,
    unsigned short* __restrict__ Ho,
    unsigned short* __restrict__ D,
    const unsigned short* __restrict__ Bf,
    const int* __restrict__ Cp,
    const float* __restrict__ Sc,
    const long long* __restrict__ J,
    int L, int U0, int N, int M, int li
) {

    int i = blockIdx.x, t = threadIdx.x, k = i / N, c = i - k * N,
        j0 = k * 512 + t * 16, z0 = c * (L + U0) + j0,
        st = (int)J[0], of = Cp[st * 5 + li] & ~7, bi = (of + z0) & 4194303;

    R2(X + z0, x0, x1);
    float x[16], s = 0, ss = 0, ep = Sc[st * 6 + 2], b = P0[c], gm = M ? P0[c + N] : 1;

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        x[e] = h2f(G1(x0)[e]);
        x[e + 8] = h2f(G1(x1)[e]);
        s += x[e] + x[e + 8];
    }

    float mu = ws(s) / 512;
    #pragma unroll
    for (int e = 0; e < 16; ++e) { x[e] -= mu; ss += x[e] * x[e]; }
    float r = rsqrtf(ws(ss) / 512 + 1e-6f);
    if (!t) Ro[i] = r;

    uint4 b0 = CQ4(Bf + bi), b1 = CQ4(Bf + ((bi + 8) & 4194303)), d0, d1, h0, h1, a0, a1;

#define EF(e,x_,b_,d_,h_,a_){float v=(x_)*r,h=v+ep*h2f(G1(b_)[e]),y=h+b;G1(d_)[e]=f2h(v);G1(h_)[e]=f2h(h);G1(a_)[e]=f2h(M?y*gm:fmaxf(y,0.f));}

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        EF(e, x[e], b0, d0, h0, a0)
        EF(e, x[e + 8], b1, d1, h1, a1)
    }

    W2(D + z0, d0, d1);
    W2(A + z0, a0, a1);
    if (j0 >= L) { W2(Ho + c * U0 + j0 - L, h0, h1); }
}

// eb: 1-warp Ladder encoder backward (ReLU/affine + lateral skip + BN backward,
// emitting per-chunk bias/gamma partial gradients into GB).
extern "C" __global__ void __launch_bounds__(32) eb(
    const unsigned short* __restrict__ X,
    const float* __restrict__ P0,
    const float* __restrict__ Ro,
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ Ho,
    const unsigned short* __restrict__ D,
    unsigned short* __restrict__ Zo,
    float* __restrict__ GB,
    int L, int U0, int N, int M, int Bs, int bo
) {

    int i = blockIdx.x, t = threadIdx.x, k = i / N, c = i - k * N,
        j0 = k * 512 + t * 16, z0 = c * (L + U0) + j0;
    float gm = M ? P0[c + N] : 1, ig = M ? 1 / gm : 1, g[16], vv[16], sb = 0, sm = 0, sg = 0, sv = 0;

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 a = CQ4(A + z0 + q * 8), x = CQ4(X + z0 + q * 8), d = CQ4(D + z0 + q * 8), h;
        if (j0 >= L) h = CQ4(Ho + c * U0 + j0 - L + q * 8);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float y = h2f(G1(a)[e]), ge = h2f(G1(x)[e]), ve = h2f(G1(d)[e]);
            if (M) { sm += ge * y * ig; ge *= gm; }
            else ge = y > 0 ? ge : 0;
            sb += ge;
            if (j0 >= L) ge += h2f(G1(h)[e]);
            g[q * 8 + e] = ge;
            vv[q * 8 + e] = ve;
            sg += ge;
            sv += ge * ve;
        }
    }

    if (M) { float tg = ws(sm); if (!t) GB[k * Bs + bo + N + c] = tg; }
    float tb = ws(sb);
    if (!t) GB[k * Bs + bo + c] = tb;
    float mg = ws(sg) / 512, mv = ws(sv) / 512, r = Ro[i];

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 o;
        #pragma unroll
        for (int e = 0; e < 8; ++e) G1(o)[e] = f2h(r * (g[q * 8 + e] - mg - vv[q * 8 + e] * mv));
        Q4(Zo + z0 + q * 8) = o;
    }
}

// df: 1-warp Ladder decoder forward (BN + 8-parameter LeakyReLU-difference combinator).
extern "C" __global__ void __launch_bounds__(32) df(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ Lb,
    const float* __restrict__ P0,
    unsigned short* __restrict__ Y,
    unsigned short* __restrict__ V,
    float* __restrict__ Ro,
    int N, int U0, int ls, int lo
) {

    int i = blockIdx.x, t = threadIdx.x, c = i % N, k = i / N,
        j0 = c * U0 + k * 512 + t * 16, l0 = c * ls + lo + k * 512 + t * 16;
    R2(X + j0, x0, x1);
    R2(Lb + l0, l_0, l_1);
    uint4 v0, v1, y0, y1;

    float x[16], s = 0, ss = 0, p[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        x[e] = h2f(G1(x0)[e]);
        x[e + 8] = h2f(G1(x1)[e]);
        s += x[e] + x[e + 8];
    }

    float mu = ws(s) / 512;
    #pragma unroll
    for (int e = 0; e < 16; ++e) { x[e] -= mu; ss += x[e] * x[e]; }
    float r = rsqrtf(ws(ss) / 512 + 1e-6f);
    if (!t) Ro[i] = r;
    #pragma unroll
    for (int m = 0; m < 8; ++m) p[m] = P0[m * N + c];

#define FO(e,x_,l_,v_,y_){float v=(x_)*r,l=h2f(G1(l_)[e]),w=v*l,a=v*p[0]+l*p[2]+w*p[4]+p[6],b=v*p[1]+l*p[3]+w*p[5]+p[7];G1(v_)[e]=f2h(v);G1(y_)[e]=f2h(((a>0?a:.1f*a)-(b>0?b:.1f*b))*K1);}

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        FO(e, x[e], l_0, v0, y0)
        FO(e, x[e + 8], l_1, v1, y1)
    }

    W2(V + j0, v0, v1);
    W2(Y + j0, y0, y1);
}

// db: 1-warp Ladder decoder backward (L2 reconstruction loss at i0=1 + combinator
// & BN backward, writing per-chunk partial combinator gradients into GP).
extern "C" __global__ void __launch_bounds__(32) db(
    const unsigned short* __restrict__ Gi,
    const float* __restrict__ Tg,
    const unsigned short* __restrict__ Lb,
    const float* __restrict__ P0,
    const unsigned short* __restrict__ V,
    const float* __restrict__ Ro,
    unsigned short* __restrict__ Ho,
    unsigned short* __restrict__ Vo,
    float* __restrict__ GP,
    int N, int U0, int ls, int lo, int Ps, int po, double gs_, int i0
) {

    float gs = gs_, p[8], gr[8] = {}, gg[16], vs[16], sg = 0, sv = 0;
    int i = blockIdx.x, t = threadIdx.x, c = i % N, k = i / N,
        j0 = c * U0 + k * 512 + t * 16, l0 = c * ls + lo + k * 512 + t * 16;
    #pragma unroll
    for (int m = 0; m < 8; ++m) p[m] = P0[m * N + c];

    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 gi = CQ4(Gi + j0 + q * 8), lb = CQ4(Lb + l0 + q * 8), vv = CQ4(V + j0 + q * 8), ho;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int u = q * 8 + e;
            float v = h2f(G1(vv)[e]), l = h2f(G1(lb)[e]),
                  g = i0 ? (c < 60 ? (h2f(G1(gi)[e]) - Tg[j0 + u]) * gs : 0) : h2f(G1(gi)[e]),
                  w = v * l,
                  x1 = v * p[0] + l * p[2] + w * p[4] + p[6],
                  x2 = v * p[1] + l * p[3] + w * p[5] + p[7],
                  h1 = g * K1 * (x1 > 0 ? 1 : .1f),
                  h2 = -g * K1 * (x2 > 0 ? 1 : .1f),
                  h = h1 * p[4] + h2 * p[5],
                  o = h1 * p[0] + h2 * p[1] + h * l;
            vs[u] = v;
            gg[u] = o;
            sg += o;
            sv += o * v;
            if (!i0) G1(ho)[e] = f2h(h1 * p[2] + h2 * p[3] + h * v);
            gr[0] += h1 * v;
            gr[1] += h2 * v;
            gr[2] += h1 * l;
            gr[3] += h2 * l;
            gr[4] += h1 * w;
            gr[5] += h2 * w;
            gr[6] += h1;
            gr[7] += h2;
        }
        if (!i0) Q4(Ho + j0 + q * 8) = ho;
    }

    float mg = ws(sg) / 512, mv = ws(sv) / 512, r = Ro[i];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint4 vo;
        #pragma unroll
        for (int e = 0; e < 8; ++e) G1(vo)[e] = f2h((gg[q * 8 + e] - mg - vs[q * 8 + e] * mv) * r);
        Q4(Vo + j0 + q * 8) = vo;
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = ws(gr[m]);
        if (!t) GP[k * Ps + po + m * N + c] = s;
    }
}

// io: Top-of-Ladder softmax forward (RV=0, updates per-row loss table S via
// deterministic 64-bit packed-step atomicMax and prepares top-down target Ho)
// and backward (RV=1, combines cross-entropy + decoder top-down Jacobian).
extern "C" __global__ void __launch_bounds__(128) io(
    const long long* __restrict__ Ix,
    const long long* __restrict__ Iy,
    const unsigned short* __restrict__ Ph,
    const float* __restrict__ T0,
    const float* __restrict__ Sc,
    float* __restrict__ Z0,
    unsigned long long* __restrict__ S,
    unsigned short* __restrict__ Ho,
    unsigned short* __restrict__ G,
    const unsigned short* __restrict__ D,
    const long long* __restrict__ Ct,
    int L, int U0, int RV
) {

    int st = (int)Ct[0], j = blockIdx.x * 128 + threadIdx.x, Rt = L + U0;
    float xf = Sc[st * 6 + 3];
    if (j >= Rt) return;
    long long lb = j < L ? Ix[j] : Iy[st * U0 + j - L];

    if (!RV) {
        float w[10], mx = -1e30f, sm = 0, dt = 0, e[10], y[10];
        #pragma unroll
        for (int v = 0; v < 10; ++v) { w[v] = h2f(Ph[v * Rt + j]); mx = fmaxf(mx, w[v]); }
        #pragma unroll
        for (int v = 0; v < 10; ++v) { e[v] = __expf(w[v] - mx); sm += e[v]; y[v] = T0[lb * 10 + v]; dt += w[v] * y[v]; }
        float is = 1 / sm;
        #pragma unroll
        for (int v = 0; v < 10; ++v) {
            float p = e[v] * is;
            Z0[v * Rt + j] = p;
            if (j >= L) Ho[v * U0 + j - L] = f2h(lb < 10000 ? y[v] : p + .5f * xf * (y[v] - p));
        }
        if (j >= L)
        #pragma unroll
        for (int v = 0; v < 6; ++v) Ho[(v + 10) * U0 + j - L] = 0;
        if (j < L) atomicMax(S + lb, (((unsigned long long)(st * L + j + 1)) << 32) | (unsigned long long)__float_as_uint(__logf(sm) + mx - dt));
    }

    else {
        float p[10], y[10], dh[10], dp = 0;
        #pragma unroll
        for (int v = 0; v < 10; ++v) {
            p[v] = Z0[v * Rt + j];
            y[v] = T0[lb * 10 + v];
            dh[v] = j >= L ? h2f(D[v * U0 + j - L]) : 0;
            dp += dh[v] * p[v];
        }
        float gs = j < L ? 1.f / L : ((lb < 10000 || xf > 0) ? .5f / U0 : 0);
        #pragma unroll
        for (int v = 0; v < 10; ++v) G[v * Rt + j] = f2h((p[v] - y[v]) * gs + p[v] * (dh[v] - dp));
        #pragma unroll
        for (int v = 0; v < 6; ++v) G[(v + 10) * Rt + j] = 0;
    }
}

// pr: Transpose batch gather + 4-direction tangent jitter on labelled rows +
// input Gaussian corruption (sigma = 0.25) into channel-major FP16 Y[0] and
// clean reconstruction target W.
extern "C" __global__ void __launch_bounds__(256) pr(
    const float* __restrict__ X,
    const float* __restrict__ T0,
    const long long* __restrict__ Ix,
    const long long* __restrict__ Iy,
    const float* __restrict__ Va,
    const unsigned short* __restrict__ Nb,
    const int* __restrict__ Cp,
    const long long* __restrict__ Ct,
    unsigned short* __restrict__ Y,
    float* __restrict__ W,
    int U0, int L
) {

    __shared__ float sx[64][33];
    int st = (int)Ct[0], Rt = L + U0, j0 = blockIdx.x * 32, t = threadIdx.x,
        sj = t >> 4, vg = (t & 15) * 4, mx = max(L, U0);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int si = sj + p * 16, j = j0 + si, o = (int)(j < L ? Ix[j] : Iy[st * U0 + j - L]) * 64 + vg;
        float4 xv = *(const float4*)(X + o);
        float xx[4] = {xv.x, xv.y, xv.z, xv.w};
        if (j < L) {
            float4 jv = *(const float4*)(Va + (st * mx + j) * 4);
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            #pragma unroll
            for (int k = 0; k < 4; ++k) xx[e] += .5f * ((&jv.x)[k]) * T0[(o + e) * 4 + k];
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) sx[vg + e][si] = xx[e];
    }
    __syncthreads();

    int of = Cp[st * 5] & ~7, v = t >> 2, q = (t & 3) * 8;
    uint4 yv;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float val = sx[v][q + e];
        int b = v * Rt + j0 + q + e;
        if (j0 >= L) W[v * U0 + j0 - L + q + e] = val;
        G1(yv)[e] = f2h(val + (v < 60 ? .25f * h2f(Nb[(of + b) & 4194303]) : 0));
    }
    Q4(Y + v * Rt + j0 + q) = yv;
}

// ad: Single-launch flat Nesterov-style decoupled AdamW update over all weights
// (vectorized float4/uint2 path) and chunk-reduced bias/combinator gradients
// (GB, GP). Read-only on Ct[0]; step counter increments after launch on-stream.
extern "C" __global__ void __launch_bounds__(256) ad(
    float* __restrict__ P0,
    unsigned short* __restrict__ W,
    float* __restrict__ M0,
    float* __restrict__ V,
    const float* __restrict__ G,
    const float* __restrict__ GB,
    const float* __restrict__ GP,
    const float* __restrict__ Sc,
    long long* __restrict__ Ct,
    int O, int Bs, int Ps, int F0, int nB, int nD, double a_, double b2_
) {

    float b2 = b2_, a = a_, om = 1 - a, ob = 1 - b2;
    int st = (int)Ct[0], i4 = blockIdx.x * 256 + threadIdx.x;
    float lr = Sc[st * 6], s4 = Sc[st * 6 + 4], s5 = Sc[st * 6 + 5];

    if (i4 * 4 + 4 <= O) {
        float4 p = *(float4*)(P0 + i4 * 4), m = *(float4*)(M0 + i4 * 4),
               v = *(float4*)(V + i4 * 4), g = *(const float4*)(G + i4 * 4);
        uint2 wh;

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float ge = (&g.x)[e],
                  me = a * (&m.x)[e] + om * ge,
                  ve = b2 * (&v.x)[e] + ob * ge * ge,
                  w = (&p.x)[e] * (1 - lr * .74f) - lr * ((me + .8f * om * (ge - me)) * s4) / (sqrtf(ve * s5) + 1e-8f);
            (&p.x)[e] = w;
            (&m.x)[e] = me;
            (&v.x)[e] = ve;
            G1(wh)[e] = f2h(w);
        }

        *(float4*)(P0 + i4 * 4) = p;
        *(float4*)(M0 + i4 * 4) = m;
        *(float4*)(V + i4 * 4) = v;
        *(uint2*)(W + i4 * 4) = wh;
    }

    else
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int i = i4 * 4 + e;
        if (i >= F0) break;
        float g = 0;
        if (i < O) g = G[i];
        else if (i < O + Bs) for (int k = 0; k < nB; ++k) g += GB[k * Bs + i - O];
        else for (int k = 0; k < nD; ++k) g += GP[k * Ps + i - O - Bs];

        float m = a * M0[i] + om * g, v = b2 * V[i] + ob * g * g,
              w = P0[i] * (1 - lr * (i < O ? .74f : 0)) - lr * ((m + .8f * om * (g - m)) * s4) / (sqrtf(v * s5) + 1e-8f);
        P0[i] = w;
        W[i] = f2h(w);
        M0[i] = m;
        V[i] = v;
    }
}

// sb: Loss-weighted + uniform mixture sampling of 32 labelled rows per 512-row
// strided window (32 blocks -> 1,024 rows) via warp-scan CDF + binary search.
extern "C" __global__ void __launch_bounds__(512) sb(
    const float* __restrict__ S,
    const float* __restrict__ V,
    const long long* __restrict__ J,
    const float* __restrict__ Sc,
    long long* __restrict__ I,
    int L
) {

    __shared__ float yc[512], w0[16];
    int st = (int)J[0], r = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
    long long bs = (r * 313LL + st * 851LL) % 10000LL;
    float v = S[((t + bs) % 10000LL) * 2];

    for (int d = 1; d < 32; d <<= 1) {
        float x = __shfl_up_sync(~0u, v, d);
        if (l >= d) v += x;
    }
    if (l == 31) w0[w] = v;
    __syncthreads();

    if (!w) {
        float x = l < 16 ? w0[l] : 0;
        for (int d = 1; d < 16; d <<= 1) {
            float y = __shfl_up_sync(~0u, x, d);
            if (l >= d) x += y;
        }
        if (l < 16) w0[l] = x;
    }
    __syncthreads();

    float b = Sc[st * 6 + 1];
    yc[t] = (v + (w ? w0[w - 1] : 0)) * (b / fmaxf(w0[15], 1e-6f)) + (1 - b) * (t + 1.f) / 512;
    __syncthreads();

    if (t < 32) {
        float z = V[st * L + r * 32 + t];
        int lo = 0, hi = 511;
        #pragma unroll
        for (int it = 0; it < 9; ++it) {
            int m = (lo + hi) >> 1;
            if (yc[m] < z) lo = m + 1;
            else hi = m;
        }
        I[r * 32 + t] = (min(511, lo) + bs) % 10000LL;
    }
}

// rs1: Population mean & inverse-std statistics over N0 rows (readout phase).
extern "C" __global__ void __launch_bounds__(256) rs1(
    const unsigned short* __restrict__ X,
    float* __restrict__ Mu,
    float* __restrict__ Iv,
    int N0, int N
) {

    __shared__ float s0[32][8], s1[32][8];
    int t = threadIdx.x, x = t & 7, y = t >> 3, c = blockIdx.x * 8 + x;
    float s = 0, q = 0;
    if (c < N) for (int r = y; r < N0; r += 32) { float v = h2f(X[(long long)r * N + c]); s += v; q += v * v; }
    s0[y][x] = s;
    s1[y][x] = q;
    __syncthreads();

    if (!y && c < N) {
        float a = 0, b = 0;
        for (int k = 0; k < 32; ++k) { a += s0[k][x]; b += s1[k][x]; }
        float m = a / N0;
        Mu[c] = m;
        Iv[c] = rsqrtf(fmaxf(b / N0 - m * m, 0.f) + 1e-6f);
    }
}

// ra1: Population-normalized encoder activation (or output logits Sm when La=1).
extern "C" __global__ void __launch_bounds__(256) ra1(
    const unsigned short* __restrict__ X,
    const float* __restrict__ Mu,
    const float* __restrict__ Iv,
    const float* __restrict__ B,
    const float* __restrict__ Gm,
    unsigned short* __restrict__ Rw,
    unsigned short* __restrict__ Ho,
    float* __restrict__ Sm,
    int M, int N, int La
) {

    int c = blockIdx.x * 32 + threadIdx.x, y = threadIdx.y;
    if (c >= N) return;
    float mu = Mu[c], iv = Iv[c], b = B[c], gm = La ? Gm[c] : 1;
    int r0 = (int)((long long)blockIdx.y * M / 16), r1 = (int)((long long)(blockIdx.y + 1) * M / 16);

    for (int r = r0 + y; r < r1; r += 8) {
        long long ix = (long long)r * N + c;
        float n = (h2f(X[ix]) - mu) * iv;
        Rw[ix] = f2h(n);
        if (!La) Ho[ix] = f2h(fmaxf(n + b, 0.f));
        else if (c < 10) Sm[(long long)r * 10 + c] = (n + b) * gm;
    }
}

// rc1: Population-normalized decoder combinator for counterfactual top-3 readout.
extern "C" __global__ void __launch_bounds__(256) rc1(
    const unsigned short* __restrict__ X,
    const float* __restrict__ Mu,
    const float* __restrict__ Iv,
    const unsigned short* __restrict__ Rw,
    const long long* __restrict__ Id,
    const float* __restrict__ P0,
    unsigned short* __restrict__ Uh,
    float* __restrict__ Uf,
    int M, int N0, int N, int OF, int hX
) {

    int c = blockIdx.x * 32 + threadIdx.x, y = threadIdx.y;
    if (c >= N) return;
    float mu = hX ? Mu[c] : 0, iv = hX ? Iv[c] : 1, p[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) p[m] = P0[m * N + c];
    int r0 = (int)((long long)blockIdx.y * M / 16), r1 = (int)((long long)(blockIdx.y + 1) * M / 16);

    for (int r = r0 + y; r < r1; r += 8) {
        long long ix = (long long)r * N + c, ri = r < N0 ? r : Id[r - N0];
        float v = hX ? (h2f(X[ix]) - mu) * iv : Uf[ix],
              l = h2f(Rw[ri * N + c]),
              w = v * l,
              a = v * p[0] + l * p[2] + w * p[4] + p[6],
              b = v * p[1] + l * p[3] + w * p[5] + p[7],
              z = ((a > 0 ? a : .1f * a) - (b > 0 ? b : .1f * b)) * K1;
        if (OF) Uf[ix] = z;
        else Uh[ix] = f2h(z);
    }
}

// c48: Batched 48x48 shared-memory Cholesky returning nested 20-neighbor (D2)
// and 48-neighbor (D4) regularized hull log-distances from a single factorization.
extern "C" __global__ void __launch_bounds__(64) c48(
    const float* __restrict__ A,
    float* __restrict__ D2,
    float* __restrict__ D4,
    int B, double rg_
) {

    float rg = rg_;
    __shared__ float L[48][49], u[48];
    int b = blockIdx.x, t = threadIdx.x;
    if (b >= B) return;
    if (t < 48)
    #pragma unroll
    for (int r = 0; r < 48; ++r) L[r][t] = A[(long long)b * 2304 + r * 48 + t] + (r == t ? rg : 0);
    __syncthreads();

    for (int k = 0; k < 48; ++k) {
        if (!t) L[k][k] = sqrtf(fmaxf(L[k][k], 1e-12f));
        __syncthreads();
        float iv = 1 / L[k][k];
        if (t > k && t < 48) L[t][k] *= iv;
        __syncthreads();
        if (t > k && t < 48) {
            float x = L[t][k];
            for (int c = k + 1; c <= t; ++c) L[t][c] -= x * L[c][k];
        }
        __syncthreads();
    }

    if (!t) {
        float s2 = 0, s4 = 0;
        for (int r = 0; r < 48; ++r) {
            float a = 1;
            for (int c = 0; c < r; ++c) a -= L[r][c] * u[c];
            float ur = a / L[r][r];
            u[r] = ur;
            float q = ur * ur;
            if (r < 20) s2 += q;
            s4 += q;
        }
        D2[b] = logf(fmaxf(1 / s2 - rg / 20, 1e-8f));
        D4[b] = logf(fmaxf(1 / s4 - rg / 48, 1e-8f));
    }
}"""


def E(*a, **k):
    return t.empty(*a, device=k.pop("device", DV), **k)


def Z(*a, **k):
    return t.zeros(*a, device=DV, **k)


def AR(n, **k):
    return t.arange(n, device=DV, **k)


def E_(n, s=1.):
    return t.eye(n, device=DV) * s


def ch(m):
    return TC(m)[0]


def pwr(m):
    """Symmetric matrix square root via 10-iteration Denman-Beavers Newton-Schulz."""
    z = m.norm()
    b = e6 = E_(60)
    v = m / z

    for _ in range(10):
        h = 1.5 * e6 - .5 * b @ v
        b = h @ b
        v = v @ h

    return (v + v.T) * (.5 * z.sqrt())


def sq4(m):
    """Coupled 4-step Newton-Schulz matrix square root."""
    c = m.norm()
    n = len(m)
    x = Z(2 * n, 2 * n)
    x[:n, n:] = m / c
    x[n:, :n] = E_(n)
    e = E_(2 * n, 1.5)

    for _ in range(4):
        x = x @ TA(e, x, x, alpha=-.5)

    return x[:n, n:] * c.sqrt()


def met(m):
    return ch(.02 * E_(60) + 58.8 * m / m.trace())


def fv(tx, ty, q):
    """LDA + QDA Fisher natural-gradient initialization metric for the RFM teacher."""
    r = TT((tx, q))
    xx = r * r.square().mean(1, True).clamp(1e-8).pow(-.3)
    x = xx[:10000]
    n, d = x.shape
    oh = F.one_hot(ty, 10).float()
    cn = oh.sum(0).clamp(1)
    ed = E_(d)

    A = (oh.T @ tx).mul_((cn * n).rsqrt()[:, None]).T
    c0 = 1 - 1 / n + 1e-3
    B = TA(ed / c0, A, CS(A.T, ch(TA(E_(10), A.T, A, alpha=-1 / c0))), alpha=3 / c0 ** 2)
    B.mul_(d / B.trace())

    Nm = CS(ed, ch(.5 * ed + .5 * B))
    S = (TT((x, t.ones_like(x[:, :1])), 1).T @ (oh[:, :, None] * x[:, None, :]).view(n, 10 * d)).view(d + 1, 10, d)

    rc = 1 / cn
    mu = S[d] * rc[:, None]
    sg = t.baddbmm(S[:d].transpose(0, 1) * rc[:, None, None], mu[:, :, None], mu[:, None, :], beta=.7, alpha=-.7)

    L = ch(sg.add_(Nm, alpha=.3))
    Li = TS(L, ed.expand(10, d, d), upper=False)
    Dl = x[:2048][None] - mu[:, None]
    J = TB(Dl, Li.mT @ Li)

    p = ((Dl * J).sum(2).add_(L.diagonal(dim1=1, dim2=2).log().sum(1)[:, None], alpha=2) * -.075).T.softmax(1)

    G = J.transpose(0, 1)
    Kv = TB(p[:, None, :], G).squeeze(1)
    df = TB((oh[:2048] - p)[:, None, :], G).squeeze(1)

    Gm = TA((J * p.T[:, :, None]).view(-1, d).T @ J.view(-1, d), Kv.T, Kv, alpha=-1)
    S2 = sq4(Gm)
    H2 = S2 @ sq4(S2)

    U = TM(.196 * B + .02 * ed, H2, 47 / H2.trace())
    Fi = CS(ed, ch(Gm + ed * (.1 * Gm.trace() / d)))
    V = ch(U)
    Kk = Fi @ V

    L0 = (x[:2048].T @ df) @ Kk
    Nv = (x.T @ x) @ V
    L1 = Nv @ (V.T @ Kk)
    Ld = TM(L0, (Nv * L0).sum() / (Nv * L1).sum(), L1, value=-1)

    Nn = TM(V, (V.square().sum() / Ld.square().sum()).sqrt(), Ld, value=-.2)
    return xx, Nn.mul_(((V * Nv).sum() / (Nn * ((x.T @ x) @ Nn)).sum()).sqrt())


def teach(x, y, q, K):
    """2-stage Fisher-initialized matrix-free RFM teacher (FlashAttention PCG, ridge 0.05)."""
    z, V = fv(x, y, q)
    tg = F.pad(F.one_hot(y, 10).float(), (0, 6))

    for st, (n, it) in enumerate(((3072, 10), (10000, 14))):
        h = z[:n] @ V
        k = h * .2
        kn = -.5 * k.square().sum(1, True)
        q1 = kn[:, 0]
        Kf = F.pad(TT((k, kn), 1), (0, 3)).half()[None, None].contiguous()

        Kh = F.pad(k, (0, 4)).half()
        Kh[:, 60] = 1
        Kh = Kh[None, None].contiguous()

        c = h[:256]
        l = -.02 * h.square().sum(1)
        Km = TA(l[:256], h, c.T, alpha=.04).add_(l[:, None]).exp_()

        iv = (.05 + (1 - Km.max(1).values.square() / 1.0001).clamp(0)).reciprocal()
        U = Km * iv[:, None]
        P = TS(ch(Km[:256] + 1e-4 * E_(256) + Km.T @ U), U.T, upper=False)

        pre = lambda r: TA(r * iv[:, None], P.T, P @ r, alpha=-1)

        mv = lambda Q_, qn, v: (
            lambda o, fr: o[0, 0, :, :v.shape[1]].float() * (fr[0, 0] + qn)[:, None].exp()
        )(*t.ops.aten._scaled_dot_product_flash_attention(Q_, Kf, F.pad(v, (0, 64 - v.shape[1])).half()[None, None], scale=1.)[:2])

        r = tg[:n].clone()
        d = pre(r)
        s = (r * d).sum(0).clamp(1e-20)
        w = Z(r.shape)

        for _ in range(it):
            v = mv(Kh, q1, d) + .05 * d
            j = s / (v * d).sum(0).clamp(1e-20)
            w += d * j
            r -= v * j
            a = pre(r)
            u = (r * a).sum(0).clamp(1e-20)
            d = a + d * (u / s)
            s = u

        w = w[:, :10]

        if st:
            qq = (z[10000:] @ V) * .2
            Qq = F.pad(qq, (0, 4)).half()
            Qq[:, 60] = 1
            sc = mv(Qq[None, None], -.5 * qq.square().sum(1), w)

        R1 = (t.mm(k[:1024].half(), k.half().T, out_dtype=FL) + q1[:1024, None] + kn.T).exp().half()

        a = t.mm(R1, TT((w, (w[:, :, None] * h[:, None, :]).flatten(1)), 1).half(), out_dtype=FL)

        j = (a[:, 10:].view(-1, 10, 60) - a[:, :10, None] * h[:1024, None]).reshape(-1, 60) @ V.T
        G = pwr(j.T @ j)
        W = met(G)

        if not st:
            V = W

    return sc, z @ W


def ftan(z, y):
    """Per-class top-8 nearest-neighbor local tangent directions (4 pairs per labelled row)."""
    o = y.argsort()
    cn = F.one_hot(y, 10).sum(0)
    j = AR(1536)
    ix = o[((cn.cumsum(0) - cn)[:, None] + j).clamp_max(9999)]
    v = z[ix].half()

    d = TB(v, v.mT) - v.square().sum(2)[:, None, :] * .5
    d.masked_fill_(~(j < cn[:, None])[:, None, :], -1e4)
    d.diagonal(dim1=1, dim2=2).fill_(-1e4)

    nr = ix.gather(1, d.topk(8, 2).indices.flatten(1)).view(10, -1, 8)
    rk = t.empty_like(y)
    rk[o] = AR(10000)

    nb = nr[y, (rk - (cn.cumsum(0) - cn)[y]).clamp_max(1535)]
    h = z[nb]
    return .5 * (h[:, ::2] - .5 * h[:, 1::2] - .5 * z[:, None]).mT


def smp(n, b, s, g):
    return t.rand((math.ceil(n * b / s), s), device=DV, generator=g).argsort(1).flatten()[:n * b].view(n, b)


def cap(fn):
    """Warm up fn on a side stream and capture it into a CUDA graph."""
    sd = t.cuda.Stream()
    sd.wait_stream(t.cuda.current_stream())

    with t.cuda.stream(sd):
        fn()

    t.cuda.current_stream().wait_stream(sd)
    g = t.cuda.CUDAGraph()

    with t.cuda.graph(g):
        o = fn()

    return g, o


def dn(v):
    return v / (v[:, 0] - v[:, 1]).abs().median().clamp(1e-8)


class Lad:
    """Channel-major 64-384-384-192-16 Ladder with K=8 combinator and nested 20/48-neighbor readout."""

    def __init__(s, K):
        """Pre-allocate persistent training/readout workspaces and deterministic LR/noise schedules."""
        s.K = K
        s.sh = sh = (64, 384, 384, 192, 16)
        s.J, s.L, s.U = J, L, U = 220, 1024, 2048
        s.R = R = L + U
        s.nB, s.nD = R // 512, U // 512

        s.Z = E(20000, 64)
        s.T = E(20000, 10)
        s.TT = E(10000, 64, 4)
        s.ls = E(10000, dtype=LG)
        s.j = E(1, dtype=LG)
        s.nf = E(1)

        s.iy = E(J, U, dtype=LG)
        s.gr = E(J, L)
        s.va = E(J, max(L, U), 4)
        s.cp = E(J, 5, dtype=t.int32)
        s.bf = E(4194304, dtype=HF)

        c = AR(J, dtype=FL) / J

        s.sc = t.stack((
            .028 * ((1 - c) / .45).clamp(max=1) * ((c + .01) / .09).clamp(max=1),
            .5 * ((.9 - c) / .3).clamp(0, 1) * (c >= .1),
            .25 * (1 - c).clamp(.2).sqrt(),
            (c < .5).float(),
            1 / (1 - .865 ** (J * c + 1)),
            1 / (1 - .99 ** (J * c + 1))
        ), 1).contiguous()

        s.sp = list(zip(sh, sh[1:])) + list(zip(sh[1:], sh)) + [(v,) for v in sh[1:-1]] + [(2, 16)] + [(8, n) for n in sh]

        s.sz = [math.prod(x) for x in s.sp]
        s.o = sum(s.sz[:8])
        s.bs = sum(s.sz[8:12])
        s.ps = sum(s.sz[12:])

        s.bo = [0, 384, 768, 960]
        s.po = [0, 512, 3584, 6656, 8192]
        s.GB = E(s.nB, s.bs)
        s.GP = E(s.nD, s.ps)

        s.w, s.mu, s.nu, s.g = (E(sum(s.sz)) for _ in "fmvg")
        s.hm = E(len(s.w), dtype=HF)
        s.sd = t.cuda.Stream()

        s.E, s.D, s.B, s.P = s.un(s.w)
        s.ot = E(10000, dtype=LG)
        b = lambda *q: E(*q, dtype=HF)
        f = E
        B_ = lambda x: [b(n, R) for n in x]

        s.ix = s.iy.new_empty(L)
        s.tg = f(64, U)
        s.p0 = f(16, R)
        s.t0 = b(16, U)
        s.g0 = b(16, R)

        s.Y, s.N, s.H, s.d_, s.X, s.G = B_(sh), B_(sh[1:]), [b(n, U) for n in sh[1:]], B_(sh[1:]), B_(sh[1:]), B_(sh[1:4])

        s.m = [f(s.nB, n) for n in sh[1:]]
        s.r = [f(s.nD, n) for n in sh]

        s.d, s.v, s.l, s.z = ([b(n, U) for n in sh] for _ in "tvlz")
        s.q = [b(n, U) for n in sh[:4]]
        s.u = [b(n, U) for n in sh[1:]]

    def un(s, v):
        """Unpack flat parameter/gradient vector into encoder, decoder, bias, and combinator views."""
        vs = [z.view(q) for z, q in zip(v.split(s.sz), s.sp)]
        return vs[:4], vs[4:8], vs[8:12], vs[12:]

    def rs(s, ss):
        """Full per-call reset of inputs, weights (transpose init), moments, and noise/index banks."""
        z, T, sc, Tg = ss
        s.Z.copy_(F.pad(z, (0, 4)))
        s.T.copy_(T)
        s.TT.copy_(F.pad(Tg, (0, 0, 0, 4)))

        gn = t.Generator(device=DV).manual_seed(11)
        s.w.zero_()
        s.mu.zero_()
        s.nu.zero_()

        for a, b in zip(s.E, s.D):
            a.normal_(std=a.shape[0] ** -.5, generator=gn)
            b.copy_(a.T * math.sqrt(a.shape[0] / a.shape[1]))

        s.B[-1][1].fill_(1.)

        for i, p in enumerate(s.P):
            a = .45 if i == 4 else .1
            p.copy_(t.tensor([a, -a, 1 - a, a - 1, 0, 0, 0, 0], device=DV)[:, None])

        s.hm.copy_(s.w)
        s.j.zero_()
        s.ls.fill_(1065353216)
        hf = s.J // 2
        s.iy[:hf].copy_(smp(hf, s.U, 20000, gn))

        hi = (-sc.topk(2).values.diff()[:, 0]).topk(2000, largest=False).indices + 10000

        rw = TT((AR(20000), hi))
        s.iy[hf:].copy_(rw[smp(s.J - hf, s.U, len(rw), gn)])

        s.bf.normal_(generator=gn)
        s.cp.random_(524288, generator=gn).mul_(8)
        s.gr.uniform_(generator=gn)
        s.va.normal_(generator=gn)

    def stp(s):
        """Single Ladder training step (overlaps dW GEMMs on side stream s.sd; increments s.j after ad)."""
        W, L, U, R, K = s.sh, s.L, s.U, s.R, s.K
        gk = lambda k, g, b, a: K[k]((g, 1, 1), (b, 1, 1), a)

        # s.ls holds packed 64-bit (step<<32)|loss words; view(FL)[::2] shares data_ptr() and sb reads S[idx*2].
        gk("sb", L // 32, 512, [s.ls.view(FL)[::2], s.gr, s.j, s.sc, s.ix, L])

        gk("pr", R // 32, 256, [s.Z, s.TT, s.ix, s.iy, s.va, s.bf, s.cp, s.j, s.Y[0], s.tg, U, L])

        Ew, Dw, _, _ = s.un(s.hm)
        de, dd, _, _ = s.un(s.g)

        for i, w in enumerate(Ew):
            n = W[i + 1]
            gk("ef", s.nB * n, 32, [t.mm(w.T, s.Y[i], out=s.X[i]), s.B[i], s.m[i], s.Y[i + 1], s.H[i], s.N[i], s.bf, s.cp, s.sc, s.j, L, U, n, int(i == 3), i + 1])

        gk("io", (R + 127) // 128, 128, [s.ix, s.iy, s.Y[4], s.T, s.sc, s.p0, s.ls, s.t0, s.g0, s.t0, s.j, L, U, 0])

        tp = s.t0

        for i in range(4, -1, -1):
            n = W[i]
            gk("df", s.nD * n, 32, [tp, s.H[i - 1] if i else s.Y[0], s.P[i], s.d[i], s.v[i], s.r[i], n, U, U if i else R, 0 if i else L])

            if i:
                tp = t.mm(Dw[i - 1].T, s.d[i], out=s.q[i - 1])

        mn = t.cuda.current_stream()

        def pd(a, b, m):
            """Overlap weight-gradient GEMM on side stream s.sd."""
            s.sd.wait_stream(mn)

            with t.cuda.stream(s.sd):
                t.mm(a, b.T, out_dtype=FL, out=m)

        g = s.d[0]
        gs = 2300. / (60 * U)

        for i, n in enumerate(W):
            gk("db", s.nD * n, 32, [g, s.tg if i == 0 else s.nf, s.H[i - 1] if i else s.Y[0], s.P[i], s.v[i], s.r[i], s.l[i], s.z[i], s.GP, n, U, U if i else R, 0 if i else L, s.ps, s.po[i], gs, int(i == 0)])

            if i < 4:
                pd(s.d[i + 1], s.z[i], dd[i])
                g = t.mm(Dw[i], s.z[i], out=s.u[i])

        gk("io", (R + 127) // 128, 128, [s.ix, s.iy, s.Y[4], s.T, s.sc, s.p0, s.ls, s.t0, s.g0, s.z[4], s.j, L, U, 1])

        g = s.g0

        for i in range(3, -1, -1):
            n = W[i + 1]
            gk("eb", s.nB * n, 32, [g, s.B[i], s.m[i], s.Y[i + 1], s.l[i + 1], s.N[i], s.d_[i], s.GB, L, U, n, int(i == 3), s.bs, s.bo[i]])
            pd(s.Y[i], s.d_[i], de[i])

            if i:
                g = t.mm(Ew[i], s.d_[i], out=s.G[i - 1])

        mn.wait_stream(s.sd)
        gk("ad", ((len(s.w) + 3) // 4 + 255) // 256, 256, [s.w, s.hm, s.mu, s.nu, s.g, s.GB, s.GP, s.sc, s.j, s.o, s.bs, s.ps, len(s.w), s.nB, s.nD, .865, .99])
        s.j.add_(1)

    def rd(s):
        """Population-BN encoder readout + counterfactual decoder reconstruction + nested 20/48-neighbor hull geometry (CAP=2432)."""
        n, d0, K = 10000, 2048, s.K
        rw = [s.Z.half()]
        h = rw[0]
        sm = E(20000, 10)

        for i, w in enumerate(s.E):
            N = w.shape[1]
            r = t.mm(h, w.half())
            mu = E(N)
            iv = E(N)
            rh = E(20000, N, dtype=HF)
            hh = E(20000, N, dtype=HF) if i < 3 else rh

            K["rs1"](((N + 7) // 8, 1, 1), (256, 1, 1), [r, mu, iv, n, N])
            b_ = s.B[i]
            K["ra1"](((N + 31) // 32, 16, 1), (32, 8, 1), [r, mu, iv, b_[0] if i == 3 else b_, b_[1] if i == 3 else b_, rh, hh, sm, 20000, N, int(i == 3)])
            rw.append(rh)
            h = hh

        pe = sm[:, :10].softmax(1)
        b = .8 * pe[n:] + .2 * s.T[n:]
        ix = (-b.topk(2).values.diff()[:, 0]).topk(384, largest=False).indices
        cs = b[ix].topk(3).indices

        Md = d0 + 1152
        uh = TT((F.pad(pe[:d0], (0, 6)), F.one_hot(cs.flatten(), 16).float())).half()
        id_ = (ix + n).repeat_interleave(3)
        nh = s.nf.half()

        for i in range(4, -1, -1):
            N = s.sh[i]
            xd = t.mm(uh, s.D[i].half()) if i < 4 else nh
            mu = E(N)
            iv = E(N)

            if i < 4:
                K["rs1"](((N + 7) // 8, 1, 1), (256, 1, 1), [xd, mu, iv, d0, N])

            uo = E(Md, N) if i == 0 else E(Md, N, dtype=HF)
            K["rc1"](((N + 31) // 32, 16, 1), (32, 8, 1), [xd, mu, iv, rw[i], id_, s.P[i], s.nf.half() if i == 0 else uo, uo if i == 0 else (uh.float() if i == 4 else s.nf), Md, d0, N, int(i == 0), int(i < 4)])

            if i:
                uh = uo

            else:
                uf = uo

        dl = uf[d0:, :60].view(-1, 3, 60)
        x = s.Z[n + ix, None, :60]
        rc = .5 * (dn((dl * x).sum(-1)) - dn((dl - x).square().sum(-1)))

        def mx(v, al=.5):
            pr = b.clone()
            pr[ix] *= 1 - al
            pr[ix[:, None], cs] += al * v.softmax(1)
            return pr

        pr = mx(rc)
        lb = TT((s.T[:n].argmax(1), pr.argmax(1)))
        ok = TT((t.ones(n, device=DV), -pr.topk(2).values.diff()[:, 0] > .55))

        kk = TW(ok.bool(), lb, 10).int()
        oo = kk.argsort()
        cn = F.one_hot(kk.long(), 11).sum(0)[:10]
        jj = AR(2432)
        i0 = TW(jj < cn[:, None], oo[((cn.cumsum(0) - cn)[:, None] + jj).clamp_max(19999)], 20000)

        def g1(zh):
            """Nested 20- and 48-neighbor regularized hull distances in feature space zh via c48."""
            zf = zh.float()
            h0 = F.normalize(zf - zf[:n].mean(0), dim=-1).half()
            q = h0[n + ix]
            bk = F.pad(h0, (0, 0, 0, 1))[i0]

            sc = (q @ bk.flatten(0, 1).T).view(len(ix), 10, -1).masked_fill_((i0 == 20000)[None], -3.)

            ri = i0[cs].gather(2, sc.gather(1, cs[:, :, None].expand(-1, -1, 2432)).topk(48, 2, sorted=True).indices)
            ri = TW(ri == 20000, (ix + n)[:, None, None], ri)

            v = h0[ri].view(-1, 48, h0.size(1)) - q.repeat_interleave(3, 0)[:, None]
            A = TB(v, v.mT, out_dtype=FL)
            nb = len(A)
            d2 = E(nb)
            d4 = E(nb)

            K["c48"]((nb, 1, 1), (64, 1, 1), [A, d2, d4, nb, .085])
            return -dn(d2.view(-1, 3)), -dn(d4.view(-1, 3))

        a, bg = g1(rw[0])
        h2, dp = g1(rw[-2])
        cf = (dl - dl.mean(1, True)).square().sum(-1).sqrt().mean(1, True)

        s.ot.copy_(mx(rc + .25 * (bg + dp + a + h2) * (cf / cf.median().clamp(1e-7)).clamp(.3, 3.), .75).argmax(1))
        return s.ot


def d5_s2(train_x, train_y, test_x):
    """Official mnist-a100 D5 entry point."""
    k = train_x.device

    if k not in C_:
        t.set_num_threads(1)
        m = t.backends.cuda.matmul
        m.allow_tf32 = m.allow_fp16_reduced_precision_reduction = False

        t.backends.cuda.preferred_linalg_library("cusolver")

        from torch.cuda._utils import _cuda_load_module as lm, _nvrtc_compile as nc

        K_.update(lm(nc(CU, "ef", None, None, ["--no-cache"])[0], ["ef", "eb", "df", "db", "io", "pr", "ad", "sb", "rs1", "ra1", "rc1", "c48"]))
        K = K_
        x, y, q = bf = [u.clone() for u in (train_x, train_y, test_x)]

        def pp():
            s, z = teach(x, y, q, K)
            z = z * (.6 / z[:10000].std())
            return z, TT((F.one_hot(y, 10), (s / .1).softmax(1))), s, ftan(z[:10000], y)

        pg, dt = cap(pp)
        md = Lad(K)
        md.rs(dt)
        tr, _ = cap(lambda: [md.stp() for _ in range(5)])

        md.rs(dt)
        [tr.replay() for _ in range(44)]
        rd, ot = cap(md.rd)
        C_[k] = bf, md, dt, pg, tr, rd, ot
        gc.collect()
        gc.freeze()

    bf, md, dt, pg, tr, rd, ot = C_[k]

    for u, v in zip(bf, (train_x, train_y, test_x)):
        u.copy_(v)

    pg.replay()
    md.rs(dt)
    [tr.replay() for _ in range(44)]
    rd.replay()
    return ot
