#include "pframe_quant.h"

namespace pf {
namespace {

__device__ __forceinline__ float sumWarp(float x) {
    for (int n = 16; n; n >>= 1) x += __shfl_down_sync(0xffffffffu, x, n);
    return x;
}

// Quantize the two chroma axes around neutral. The centre cells are
// narrower than the tails to keep weak and strong colours distinct.
__device__ __forceinline__ int colorCell(int u, int v) {
    return min(15, max(0, (u - 60) >> 3)) + 16 * min(15, max(0, (v - 60) >> 3));
}

// Count one chroma pair per 8x8 luma area. The three-bin filter on each
// axis limits sensitivity to changes that just cross a bin boundary.
__global__ void colorFrequencyKernel(Frame f, float *table) {
    __shared__ int counts[256];
    const int t = threadIdx.x;
    counts[t] = 0;
    __syncthreads();
    const int total = f.w8 * f.h8;
    for (int i = t; i < total; i += 256) {
        const int x = (i % f.w8) * 4 + 2, y = (i / f.w8) * 4 + 2;
        const int u = f.src[1][y * f.pitch[1] + x], v = f.src[2][y * f.pitch[2] + x];
        atomicAdd(&counts[colorCell(u, v)], 1);
    }
    __syncthreads();
    const int x = t % 16, y = t / 16;
    int sum = 0;
    for (int i = max(0, y - 1); i <= min(15, y + 1); ++i)
        for (int j = max(0, x - 1); j <= min(15, x + 1); ++j)
            sum += counts[i * 16 + j] * (1 + (x == j)) * (1 + (y == i));
    const float frequency = sum * (.25f / total);
    table[t] = fminf(6.f, fmaxf(0.f, log2f(.03f / (.0001f + frequency))));
}

__device__ __forceinline__ float colorWeight(const Frame &f, int x, int y, const float *table) {
    if (2 * x >= f.w || 2 * y >= f.h) return 0.f;
    auto average = [&](int plane) {
        const int stride = f.pitch[plane];
        const uint8_t *p = f.src[plane] + size_t(y) * stride + x;
        return (int(p[0]) + p[1] + p[stride] + p[stride + 1] + 2) / 4;
    };
    const int u = average(1), v = average(2);
    const float saturation = sqrtf(float((u - 128) * (u - 128) + (v - 128) * (v - 128)));
    return table[colorCell(u, v)] * fminf(1.f, saturation / 12.f);
}


// 16x16 motion-search costs give a proxy for prediction error. Estimate
// spatial texture independently so a stationary textured
// background need not receive the same allocation as a moving foreground.
__global__ void measureQuantKernel(Frame f, const Cand *cand, int stride, LocalQuant *map,
                                   const float *colorTable, float strength) {
    __shared__ float sums[4][8];
    const int t = threadIdx.x;
    const int ox = blockIdx.x * 64, oy = blockIdx.y * 64;
    float error = 0.0f, texture = 0.0f;
    if (t < 16) {
        const int x = ox + (t % 4) * 16, y = oy + (t / 4) * 16;
        if (x < f.w && y < f.h) {
            const Cand &c = cand[(y >> 4) * stride + (x >> 4)];
            error = fminf(256.0f * 64.0f, c.meCost);
        }
    }
    for (int i = t; i < 1024; i += 256) {
        const int x = ox + 2 * (i & 31), y = oy + 2 * (i >> 5);
        if (x < f.w && y < f.h) {
            const auto *p = f.src[0] + size_t(y) * f.pitch[0] + x;
            const int value = p[0];
            texture += abs(value - int(p[1])) + abs(value - int(p[f.pitch[0]]));
        }
    }
    auto collect = [&](int k, float v) {
        const float sum = sumWarp(v);
        if (!(t & 31)) sums[k][t >> 5] = sum;
    };
    collect(0, error);
    collect(1, texture);
    if (colorTable) {
        const int x = ox / 2 + 2 * (t & 15), y = oy / 2 + 2 * (t >> 4);
        const float value = colorWeight(f, x, y, colorTable);
        collect(2, value);
        collect(3, value * value);
    }
    __syncthreads();
    if (!t) {
        float stats[4]{};
        for (int k = 0; k < (colorTable ? 4 : 2); ++k)
            for (int i = 0; i < 8; ++i) stats[k] += sums[k][i];
        const float area = float(min(64, f.w - ox) * min(64, f.h - oy));
        LocalQuant q{};
        q.error = log2f(2.f + stats[0] / area);
        q.texture = log2f(2.f + stats[1] * 2.f / area);
        if (colorTable) {
            // Give small areas of distinctive colour some of the weight
            // otherwise assigned to the larger, highly textured surround.
            const float count = area / 16.f;
            const float score = .2f * stats[2] / count + .8f * sqrtf(stats[3] / count);
            // The multiplier slot holds this adjustment until quantMapKernel.
            q.lambda = -fminf(2.8f * strength, strength * score);
        }
        map[blockIdx.y * gridDim.x + blockIdx.x] = q;
    }
}

// Center the map at the frame's rate-control decision. The deterministic
// reduction avoids scheduling-dependent changes to the chosen Q indices.
__global__ void quantMapKernel(LocalQuant *map, int count, QuantPlan plan) {
    __shared__ float tmp[8];
    const int t = threadIdx.x;
    auto weight = [&](int i) {
        const LocalQuant &v = map[i];
        if (!plan.importance || plan.layer == 3) return v.error * plan.error + v.texture * plan.texture;
        // Preserve regions that can supply many accurate predictions.
        if (plan.coarseGroup) {
            const float reuse = plan.layer == 0 ? 18.f : 12.6f;
            return v.error * 23.f - v.texture * 19.f + v.lambda - plan.importance[i] * reuse;
        }
        const float reuse = plan.layer == 0 ? 16.f : 11.2f;
        return v.error * 20.f - v.texture * 14.f + v.lambda - plan.importance[i] * reuse;
    };
    float sum = 0;
    for (int i = t; i < count; i += 256) sum += weight(i);
    const float warp = sumWarp(sum);
    if (!(t & 31)) tmp[t >> 5] = warp;
    __syncthreads();
    float centre = 0;
    for (float term : tmp) centre += term;
    centre /= count;
    for (int i = t; i < count; i += 256) {
        const float offset = weight(i) - centre;
        const int step = min(6, max(-6, __float2int_rn(offset * 0.25f)));
        const int legal = plan.signalQ ? min((255 - plan.base) / 4, max(-((plan.base - 1) / 4), step)) : 0;
        map[i].qindex = plan.base + 4 * legal;
        map[i].lambda = plan.lambda[6 + legal];
        if (plan.importance) {
            // Preserve the fractional response and compensate for clipping.
            // Without delta Q the local adjustment is entirely rate based.
            const float remainder = fminf(24.f, fmaxf(-24.f, offset)) - 4.f * legal;
            map[i].lambda *= exp2f(remainder / 24.f);
        }
    }
}

// ReadDeltas is set at the start of each superblock. A skipped unsplit
// superblock transmits nothing and leaves CurrentQIndex unchanged. Each
// warp follows a tile in raster order, passing Q across skipped runs.
__global__ void quantDeltasKernel(BlockInfo *grid, int pitch, int rows, const LocalQuant *map,
                                   int base, int tileWidth, int tileHeight) {
    const int lane = threadIdx.x;
    const int cols = pitch / 8;
    const int x0 = blockIdx.x * tileWidth, y0 = blockIdx.y * tileHeight;
    const int w = min(tileWidth, cols - x0), h = min(tileHeight, rows - y0);
    int last = base;
    for (int first = 0; first < w * h; first += 32) {
        const int k = first + lane;
        const int x = x0 + k % w, y = y0 + k / w;
        const int index = (y * pitch + x) * 8;
        bool coded = false;
        int q = base;
        if (k < w * h) {
            const BlockInfo &b = grid[index];
            coded = !(b.skip && b.log2 == 6 && !b.part && !b.ab);
            q = map[y * cols + x].qindex;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, coded);
        const unsigned before = mask & ((1u << lane) - 1u);
        const int prev = __shfl_sync(0xffffffffu, q, before ? 31 - __clz(before) : 0);
        if (coded) grid[index].qDelta = int8_t((q - (before ? prev : last)) / 4);
        if (mask) last = __shfl_sync(0xffffffffu, q, 31 - __clz(mask));
    }
}
}  // namespace

cudaError_t makeQuantMap(const Frame &f, const Cand *cand16, int stride, LocalQuant *map,
                         const QuantPlan &plan, cudaStream_t stream) {
    const dim3 dim(f.aw / 64, f.ah / 64);
    if (plan.colorTable) {
        colorFrequencyKernel<<<1, 256, 0, stream>>>(f, plan.colorTable);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    measureQuantKernel<<<dim, 256, 0, stream>>>(f, cand16, stride, map, plan.colorTable, plan.colorStrength);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    quantMapKernel<<<1, 256, 0, stream>>>(map, int(dim.x * dim.y), plan);
    return cudaGetLastError();
}

cudaError_t writeQuantDeltas(BlockInfo *grid, int pitch, int rows, const LocalQuant *map,
                            int base, int logCols, int logRows, cudaStream_t stream) {
    const int cols = pitch / 8;
    const int w = (cols + (1 << logCols) - 1) >> logCols;
    const int h = (rows + (1 << logRows) - 1) >> logRows;
    const dim3 tiles((cols + w - 1) / w, (rows + h - 1) / h);
    quantDeltasKernel<<<tiles, 32, 0, stream>>>(grid, pitch, rows, map, base, w, h);
    return cudaGetLastError();
}
}  // namespace pf
