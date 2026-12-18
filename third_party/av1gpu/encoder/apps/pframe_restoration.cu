#include "pframe_restoration.h"

namespace pf {
namespace {

// Loop restoration: luma Wiener filter in 64, 128 or 256-sample units (spec 7.17). The unit of a sample uses the stripe offset:
// unitRow = Min(unitRows - 1, (y + 8) / unitSize). Samples outside the 64-row stripe of the sample being filtered come from
// the deblocked frame (two rows at most), inside it from the CDEF output.
__device__ __forceinline__ int lrSample(const LrArgs &a, int x, int y, int stripeStart, int stripeEnd) {
    x = min(max(x, 0), a.w - 1);
    y = min(max(y, 0), a.h - 1);
    if (y < stripeStart) return a.dbk[max(stripeStart - 2, y) * a.w + x];
    if (y > stripeEnd) return a.dbk[min(stripeEnd + 2, y) * a.w + x];
    return a.cdef[y * a.w + x];
}
__device__ __forceinline__ int lrUnitOf(const LrArgs &a, int x, int y, int *ur, int *uc) {
    *ur = min(a.unitRows - 1, (y + 8) / a.unit);
    *uc = min(a.unitCols - 1, x / a.unit);
    return *ur * a.unitCols + *uc;
}
// Normal equations of one pass for one unit (one CTA per unit, grid-stride over the frame rows of the unit): solve
// the free taps (a, b, c) of the pass `dir` (0 vertical, 1 horizontal) with the other pass fixed, then store them.
__device__ __forceinline__ void solveWiener(LrArgs a, int dir, int u, double *M, double *V) {
    const double reg = 1e-3 * (M[0] + M[4] + M[8]) + 1e-6;
    M[0] += reg; M[4] += reg; M[8] += reg;
    const double det = M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
    float *out = a.coef + u * 6 + (dir ? 3 : 0);
    if (fabs(det) < 1e-12) { out[0] = out[1] = out[2] = 0.f; return; }
    double x[3];
    for (int c = 0; c < 3; c++) {   // Cramer
        double Mc[9];
        for (int k = 0; k < 9; k++) Mc[k] = (k % 3 == c) ? V[k / 3] : M[k];
        x[c] = (Mc[0] * (Mc[4] * Mc[8] - Mc[5] * Mc[7]) - Mc[1] * (Mc[3] * Mc[8] - Mc[5] * Mc[6]) + Mc[2] * (Mc[3] * Mc[7] - Mc[4] * Mc[6])) / det;
    }
    for (int c = 0; c < 3; c++) out[c] = (float)x[c];
}
template <bool Partial>
__global__ void __launch_bounds__(256) lrSolve(LrArgs a, int dir) {
    const int row = Partial ? int(blockIdx.y) : int(blockIdx.x) / a.unitCols;
    const int col = Partial ? int(blockIdx.x) : int(blockIdx.x) % a.unitCols;
    const int unit = Partial ? 64 : a.unit;
    const int ur = min(a.unitRows - 1, row * unit / a.unit);
    const int uc = min(a.unitCols - 1, col * unit / a.unit);
    const int u = ur * a.unitCols + uc;
    const int y0 = max(0, row * unit - 8);
    const int y1 = Partial ? min(a.h, (row + 1) * unit - 8) :
        ur + 1 == a.unitRows ? a.h : (ur + 1) * unit - 8;
    const int x0 = col * unit;
    const int x1 = Partial ? min(a.w, (col + 1) * unit) :
        uc + 1 == a.unitCols ? a.w : (uc + 1) * unit;
    float fixed[7];
    {
        const float *c = a.coef + u * 6 + (dir ? 0 : 3);   // the other pass
        fixed[0] = fixed[6] = c[0]; fixed[1] = fixed[5] = c[1]; fixed[2] = fixed[4] = c[2];
        fixed[3] = 1.f - 2.f * (c[0] + c[1] + c[2]);
    }
    float m[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, v[3] = {0, 0, 0};
    const int W = x1 - x0, n = W * (y1 - y0);
    // For units within one 64-row stripe: its samples (3 of margin) once in shared memory
    constexpr int kTw = 96 + 6, kTh = 104 + 6;   // largest unit: 95 x 103
    __shared__ uint8_t tile[kTh * kTw];
    const int ss0 = -8 + ((y0 + 8) / 64) * 64, se0 = ss0 + 63;
    const bool tiled = W + 6 <= kTw && y1 - y0 + 6 <= kTh && y1 - 1 <= se0;   // the bottom unit row may reach into the next stripe: per-sample stripes then
    if (tiled) {
        const int tw = W + 6, th = y1 - y0 + 6;
        for (int i = threadIdx.x; i < tw * th; i += blockDim.x)
            tile[(i / tw) * kTw + i % tw] = (uint8_t)lrSample(a, x0 + i % tw - 3, y0 + i / tw - 3, ss0, se0);
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int xi = i % W, yi = i / W, x = x0 + xi, y = y0 + yi;
        float t[7];
        if (tiled) {
            const uint8_t *c0 = tile + (yi + 3) * kTw + xi + 3;
            for (int k = 0; k < 7; k++) {   // filtered along the fixed direction, at offset k - 3 along the solved one
                float s = 0.f;
                for (int j = 0; j < 7; j++)
                    s += fixed[j] * (float)(dir ? c0[(j - 3) * kTw + k - 3] : c0[(k - 3) * kTw + j - 3]);
                t[k] = s;
            }
        } else {
            const int sn = (y + 8) / 64, ss = -8 + sn * 64, se = ss + 63;
            for (int k = 0; k < 7; k++) {
                float s = 0.f;
                for (int j = 0; j < 7; j++)
                    s += fixed[j] * (float)(dir ? lrSample(a, x + k - 3, y + j - 3, ss, se) : lrSample(a, x + j - 3, y + k - 3, ss, se));
                t[k] = s;
            }
        }
        const float f[3] = {t[0] + t[6] - 2.f * t[3], t[1] + t[5] - 2.f * t[3], t[2] + t[4] - 2.f * t[3]};
        const float r = (float)a.src[y * a.srcPitch + x] - t[3];
        for (int p = 0; p < 3; p++) {
            v[p] += f[p] * r;
            for (int q = 0; q < 3; q++) m[p * 3 + q] += f[p] * f[q];
        }
    }
    __shared__ float red[12][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = 0; k < 12; k++) {
        float x = k < 9 ? m[k] : v[k - 9];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (!lane) red[k][warp] = x;
    }
    __syncthreads();
    if constexpr (Partial) {
        if (threadIdx.x < 12) {
            float total = 0;
            for (int w = 0; w < 8; ++w) total += red[threadIdx.x][w];
            const int index = blockIdx.y * gridDim.x + blockIdx.x;
            reinterpret_cast<float *>(a.out)[index * 12 + threadIdx.x] = total;
        }
        return;
    }
    if (threadIdx.x) return;
    double M[9], V[3];
    for (int k = 0; k < 12; k++) {
        double x = 0;
        for (int w = 0; w < 8; w++) x += red[k][w];
        if (k < 9) M[k] = x; else V[k - 9] = x;
    }
    solveWiener(a, dir, u, M, V);
}

// One warp solves the three integer taps of one direction for a large
// restoration unit. Lane y owns one legal middle tap. For every outer
// tap x, the best inner tap z is the nearest integer to the conditional
// minimizer of t' M t - 256 V' t, clamped to its coded interval.
__device__ __forceinline__ void solveWienerGrid(LrArgs a, int dir, int u, const double *M, const double *V) {
    const double reg = 1e-3 * (M[0] + M[4] + M[8]) + 1e-6;
    const double m0 = M[0] + reg, m1 = M[4] + reg, m2 = M[8] + reg;
    const int lane = threadIdx.x & 31;
    const double y = lane - 23;
    const double cy = y * (m1 * y - 256.0 * V[1]);
    const double cx = 2.0 * M[1] * y - 256.0 * V[0];
    const double cz = 128.0 * V[2] - M[5] * y;
    double best = 1e300;
    int code = 0;
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
        const double x = i - 5;
        const double d = cz - M[2] * x;
        const double z = fmin(46.0, fmax(-17.0, nearbyint(d / m2)));
        const double cost = cy + x * (m0 * x + cx) + z * (m2 * z - 2.0 * d);
        if (cost < best) {
            best = cost;
            code = ((i * 32 + lane) << 6) + int(z) + 17;
        }
    }
    // Break ties in tap order so the selected triple is deterministic.
    for (int s = 16; s; s >>= 1) {
        const double alt = __shfl_xor_sync(0xffffffffu, best, s);
        const int idx = __shfl_xor_sync(0xffffffffu, code, s);
        if (alt < best || (alt == best && idx < code)) { best = alt; code = idx; }
    }
    if (!lane) {
        float *out = a.coef + u * 6 + (dir ? 3 : 0);
        out[0] = ((code >> 11) - 5) * (1.f / 128.f);
        out[1] = (((code >> 6) & 31) - 23) * (1.f / 128.f);
        out[2] = ((code & 63) - 17) * (1.f / 128.f);
    }
}

// A 256-pixel unit contains up to 36 stripes of 64x64 work. Parallelize
// over those first and then combine in a fixed order. The output plane
// holds the partial equations only until the filtering stage begins.
__global__ void mergeEquationsKernel(LrArgs a, int dir, int cols, int rows) {
    const int u = blockIdx.x, t = threadIdx.x;
    const int ur = u / a.unitCols, uc = u % a.unitCols;
    const int step = a.unit >> 6;
    const int x1 = uc + 1 == a.unitCols ? cols : (uc + 1) * step;
    const int y1 = ur + 1 == a.unitRows ? rows : (ur + 1) * step;
    const auto *partial = reinterpret_cast<const float *>(a.out);
    __shared__ double terms[12];
    if (t < 12) {
        double sum = 0;
        for (int y = ur * step; y < y1; ++y)
            for (int x = uc * step; x < x1; ++x) sum += partial[12 * (y * cols + x) + t];
        terms[t] = sum;
    }
    __syncwarp();
    if (a.unit == 256) solveWienerGrid(a, dir, u, terms, terms + 9);
    else if (!t) solveWiener(a, dir, u, terms, terms + 9);
}
// Quantize the taps to the coded ranges (Wiener_Taps_Min / Max) and clear the SSE accumulators.
__global__ void lrQuantize(LrArgs a) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= a.unitRows * a.unitCols) return;
    const int lo[3] = {-5, -23, -17}, hi[3] = {10, 8, 46};
    for (int p = 0; p < 2; p++)
        for (int j = 0; j < 3; j++)
            a.q[u * 6 + p * 3 + j] = (int8_t)min(max((int)lrintf(a.coef[u * 6 + p * 3 + j] * 128.f), lo[j]), hi[j]);
    a.sse[2 * u] = a.sse[2 * u + 1] = 0;
}
// Exact Wiener filter (spec 7.17.4, 8-bit: InterRound0 3, InterRound1 11) of every luma sample with its unit's
// quantized taps, and the per-unit SSE with and without it. One CTA per 32 x 8 tile: tiles never straddle a 64-row
// stripe (stripes start at -8 + 64 n) or a unit, so the tile shares one set of taps and one stripe; the samples go to
// shared memory once, then a horizontal and a vertical pass, and one SSE atomic per CTA.
constexpr int kLrTw = 32, kLrTh = 8;
__global__ void __launch_bounds__(kLrTw * kLrTh) lrApply(LrArgs a) {
    __shared__ uint8_t smp[kLrTh + 6][kLrTw + 6];
    __shared__ int iv[kLrTh + 6][kLrTw];
    __shared__ unsigned long long red[2][kLrTw * kLrTh / 32];
    const int x0 = blockIdx.x * kLrTw, y0 = blockIdx.y * kLrTh, tid = threadIdx.y * kLrTw + threadIdx.x;
    int ur, uc;
    const int u = lrUnitOf(a, x0, y0, &ur, &uc);
    const int sn = (y0 + 8) / 64, ss = -8 + sn * 64, se = ss + 63;
    for (int i = tid; i < (kLrTh + 6) * (kLrTw + 6); i += kLrTw * kLrTh) {
        const int r = i / (kLrTw + 6), c = i % (kLrTw + 6);
        smp[r][c] = (uint8_t)lrSample(a, x0 + c - 3, y0 + r - 3, ss, se);
    }
    const int8_t *q = a.q + u * 6;
    const int vf[7] = {q[0], q[1], q[2], 128 - 2 * (q[0] + q[1] + q[2]), q[2], q[1], q[0]};
    const int hf[7] = {q[3], q[4], q[5], 128 - 2 * (q[3] + q[4] + q[5]), q[5], q[4], q[3]};
    __syncthreads();
    for (int i = tid; i < (kLrTh + 6) * kLrTw; i += kLrTw * kLrTh) {
        const int r = i / kLrTw, c = i % kLrTw;
        int hs = 0;
#pragma unroll
        for (int t = 0; t < 7; t++) hs += hf[t] * smp[r][c + t];
        iv[r][c] = min(max((hs + 4) >> 3, -2048), 6143);   // Round2(s, 3), Clip3(-offset, limit - offset)
    }
    __syncthreads();
    const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
    unsigned long long e0 = 0, e1 = 0;
    if (x < a.w && y < a.h) {
        int sum = 0;
#pragma unroll
        for (int r = 0; r < 7; r++) sum += vf[r] * iv[threadIdx.y + r][threadIdx.x];
        const int v = min(max((sum + 1024) >> 11, 0), 255);
        a.out[y * a.w + x] = (uint8_t)v;
        const int src = a.src[y * a.srcPitch + x], cd = a.cdef[y * a.w + x];
        e0 = (unsigned long long)((src - cd) * (src - cd));
        e1 = (unsigned long long)((src - v) * (src - v));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) { e0 += __shfl_xor_sync(0xffffffffu, e0, o); e1 += __shfl_xor_sync(0xffffffffu, e1, o); }
    if ((tid & 31) == 0) { red[0][tid >> 5] = e0; red[1][tid >> 5] = e1; }
    __syncthreads();
    if (!tid) {
        unsigned long long s0 = 0, s1 = 0;
        for (int k = 0; k < kLrTw * kLrTh / 32; k++) { s0 += red[0][k]; s1 += red[1][k]; }
        atomicAdd(&a.sse[2 * u], s0);
        atomicAdd(&a.sse[2 * u + 1], s1);
    }
}
// Per unit: keep the filter when its SSE saving pays for its bits; write the decision into the grid (the unit's
// top-left 8x8 entry) and the chosen samples into dst.
__global__ void lrDecide(LrArgs a, float bitCost, BlockInfo *grid, int gcols, uint8_t *dst, int *used) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= a.w || y >= a.h) return;
    int ur, uc;
    const int u = lrUnitOf(a, x, y, &ur, &uc);
    const float gain = (float)a.sse[2 * u] - (float)a.sse[2 * u + 1];
    const bool use = gain > bitCost;
    dst[y * a.w + x] = use ? a.out[y * a.w + x] : a.cdef[y * a.w + x];
    if (x == uc * a.unit && y == ur * a.unit) {
        if (use) atomicExch(used, 1);
        BlockInfo &b = grid[(ur * gcols + uc) * (a.unit >> 3)];
        b.lrUse = use;
        for (int k = 0; k < 6; k++) b.lrCoef[k / 3][k % 3] = use ? a.q[u * 6 + k] : 0;
    }
}

}  // namespace

cudaError_t restoreLuma(LrArgs a, float cost, BlockInfo *grid, int gcols, uint8_t *dst, int *used, cudaStream_t stream) {
    const int n = a.unitRows * a.unitCols;
    auto e = cudaMemsetAsync(a.coef, 0, sizeof(float) * 6 * n, stream);
    if (e != cudaSuccess) return e;
    const int cols = (a.w + 63) >> 6;
    const int rows = (a.h + 8 + 63) >> 6;
    const bool parallel = a.unit > 64 && size_t(cols) * rows * 12 * sizeof(float) <= size_t(a.w) * a.h;
    for (int pass = 0; pass < 3; ++pass) {
        const int dir = 1 - (pass & 1);
        if (parallel) {
            lrSolve<true><<<dim3(cols, rows), 256, 0, stream>>>(a, dir);
            mergeEquationsKernel<<<n, 32, 0, stream>>>(a, dir, cols, rows);
        } else {
            lrSolve<false><<<n, 256, 0, stream>>>(a, dir);
        }
    }
    lrQuantize<<<(n + 127) / 128, 128, 0, stream>>>(a);
    const dim3 tiles((a.w + kLrTw - 1) / kLrTw, (a.h + kLrTh - 1) / kLrTh);
    lrApply<<<tiles, dim3(kLrTw, kLrTh), 0, stream>>>(a);
    lrDecide<<<dim3((a.w + 15) / 16, (a.h + 15) / 16), dim3(16, 16), 0, stream>>>(a, cost, grid, gcols, dst, used);
    return cudaGetLastError();
}

}  // namespace pf
