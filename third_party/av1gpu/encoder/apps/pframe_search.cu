#include "pframe_search.h"
#include "pframe_packed.cuh"

namespace pf {
namespace {

__device__ __forceinline__ int reduceSad(int sum) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, sum);
#else
    for (int shift = 16; shift; shift >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, shift);
    return sum;
#endif
}

__device__ __forceinline__ Mv opposite(Mv m, int num, int den) {
    auto scale = [&](int x) {
        const int q = (abs(x) * num + den) / (2 * den);
        return int16_t((x < 0 ? 2 : -2) * min(8191, q));
    };
    return {scale(m.row), scale(m.col)};
}

// Test both directions of the same moving surface. Two independently
// optimized single-reference vectors need not minimize the error of the
// compound prediction. Evaluate each pair against the actual current block.
__global__ void jointMotionKernel(Frame f, JointSearch j, int mode, int count) {
    const int lane = threadIdx.x & 31;
    // Keep the expensive 64x64 blocks out of the final wave.
    int i = count - 1 - ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (i < 0) return;
    int k = 0;
    while (k < 4 && i >= j.counts[k]) i -= j.counts[k++];
    if (k == 4) return;
    const int size = 8 << k;
    const int ox = (i % j.cols[k]) * size, oy = (i / j.cols[k]) * size;
    if (ox >= f.w || oy >= f.h) return;
    Cand &c = j.blocks[k][i];
    if (c.costR[0] > 1.e35f || c.costR[1] > 1.e35f) return;
    const Mv past = c.mvR[0], future = c.mvR[1];
    Mv first = past, second = future;
    float best = c.meCost;
    const float bits = c.bitsR[0] + c.bitsR[1] + j.bias;
    bool change = false;
    auto test = [&](Mv a, Mv b) {
        if (a == past && b == future) return;
        const auto plane = [&](const uint8_t *base, Mv v) {
            const int phase = ((v.row & 6) << 1) + ((v.col & 6) >> 1);
            return base + size_t(phase) * f.w * f.h;
        };
        const uint8_t *p0 = plane(j.phases[0], a), *p1 = plane(j.phases[1], b);
        int sad = 0;
        for (int z = lane; z < size * size / 4; z += 32) {
            const int x = ox + ((z * 4) & (size - 1)), y = oy + (z >> (1 + k));
            if (x >= f.w || y >= f.h) continue;
            const auto x0 = packed::fourSamples(p0, f.w, f.h, x + (a.col >> 3), y + (a.row >> 3));
            const auto x1 = packed::fourSamples(p1, f.w, f.h, x + (b.col >> 3), y + (b.row >> 3));
            const auto src = packed::sourceWord(f.src[0] + size_t(y) * f.pitch[0] + x);
            sad += __vsadu4(src, __vavgu4(x0, x1));
        }
        const float cost = float(reduceSad(sad)) + j.lambda * bits;
        if (cost < best) {
            best = cost;
            first = a;
            second = b;
            change = true;
        }
    };
    if (mode & 1) {
        test(past, opposite(past, j.future, j.past));
        test(opposite(future, j.past, j.future), future);
    }
    if ((mode & 2) && (change || c.ref == 2)) {
        for (int side = 0; side < 2; ++side) {
            const Mv origin = side ? second : first;
            for (int d = 0; d < 4; ++d) {
                const int step = (d & 1) ? -2 : 2;
                Mv m = origin;
                if (d < 2) m.row = int16_t(max(-16382, min(16382, int(m.row) + step)));
                else m.col = int16_t(max(-16382, min(16382, int(m.col) + step)));
                test(side ? first : m, side ? m : second);
            }
        }
    }
    if ((mode & 4) && (change || c.ref == 2)) {
        const Mv a = first, b = second;
        for (int d = 0; d < 4; ++d) {
            const int x = d == 0 ? 2 : d == 1 ? -2 : 0;
            const int y = d == 2 ? 2 : d == 3 ? -2 : 0;
            if (abs(int(a.row) + y) > 16382 || abs(int(a.col) + x) > 16382 ||
                abs(int(b.row) - y) > 16382 || abs(int(b.col) - x) > 16382) continue;
            test({int16_t(a.row + y), int16_t(a.col + x)}, {int16_t(b.row - y), int16_t(b.col - x)});
        }
    }
    if (!lane && change) {
        c.ref = 2;
        c.mv = first;
        c.mv2 = second;
        c.mvBits = bits;
        c.meCost = best;
    }
}

}  // namespace

cudaError_t refineCompound(const Frame &f, const JointSearch &search, int mode, cudaStream_t stream) {
    const int count = search.counts[0] + search.counts[1] + search.counts[2] + search.counts[3];
    jointMotionKernel<<<(count + 3) / 4, 128, 0, stream>>>(f, search, mode, count);
    return cudaGetLastError();
}

namespace {

// Refine a chosen single reference or each side of a compound pair in turn.
// A warp scores the nine positions of a square block, reusing the same nine
// quarter-pixel reads for all midpoint candidates. Ties preserve the centre.
__global__ void eighthPelKernel(Frame f, JointSearch j, int count) {
    const int lane = threadIdx.x & 31;
    // Keep the expensive 64x64 blocks out of the final wave.
    int i = count - 1 - ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (i < 0) return;
    int k = 0;
    while (k < 4 && i >= j.counts[k]) i -= j.counts[k++];
    if (k == 4 || k == 0) return;  // at 8x8 the extra displacement bits rarely pay
    constexpr float cost = 2.f;
    const int side = 8 << k;
    const int ox = (i % j.cols[k]) * side, oy = (i / j.cols[k]) * side;
    if (ox >= f.w || oy >= f.h) return;
    Cand &c = j.blocks[k][i];
    if (c.meCost > 1.e35f) return;
    const bool compound = c.ref == 2;
    Mv mv[2] = {c.mv, compound ? c.mv2 : Mv{0, 0}};
    const int ref = c.ref == 3 ? 2 : c.ref == 1 ? 1 : 0;
    float extra = 0;
    for (int list = 0; list < (compound ? 2 : 1); ++list) {
        const Mv origin = mv[list];
        const uint8_t *base = j.phases[list ? 1 : ref];
        int sad[9]{};
        for (int z = lane; z < side * side / 4; z += 32) {
            const int x = ox + ((z * 4) & (side - 1)), y = oy + (z >> (k + 1));
            if (x >= f.w || y >= f.h) continue;
            const auto src = packed::sourceWord(f.src[0] + size_t(y) * f.pitch[0] + x);
            const Mv fixed = mv[1 - list];
            const auto other = compound ? packed::phaseWord(j.phases[1 - list], f.w, f.h, x, y, fixed) : 0u;
            uint32_t q[9];
#pragma unroll
            for (int n = 0; n < 9; ++n)
                q[n] = packed::quarterWord(base, f.w, f.h, x, y,
                                           origin.row + 2 * (n / 3 - 1), origin.col + 2 * (n % 3 - 1));
#pragma unroll
            for (int n = 0; n < 9; ++n) {
                const auto p = n == 4 ? q[4] : (n & 1) ? __vavgu4(q[4], q[n])
                                                     : packed::average4(q[4], q[3 + n % 3], q[1 + 3 * (n / 3)], q[n]);
                const auto pred = compound ? __vavgu4(p, other) : p;
                sad[n] += __vsadu4(src, pred);
            }
        }
        int best = 4;
        float score = float(reduceSad(sad[4]));
#pragma unroll
        for (int n = 0; n < 9; ++n) {
            if (n == 4) continue;
            const float trial = float(reduceSad(sad[n])) + cost * j.lambda;
            if (trial < score) {
                score = trial;
                best = n;
            }
        }
        if (best != 4) {
            mv[list].row = int16_t(origin.row + best / 3 - 1);
            mv[list].col = int16_t(origin.col + best % 3 - 1);
            extra += cost;
        }
    }
    if (!lane) {
        c.mv = mv[0];
        if (compound) c.mv2 = mv[1];
        c.mvBits += extra;
    }
}

}  // namespace

cudaError_t refinePrecision(const Frame &f, const JointSearch &search, cudaStream_t stream) {
    const int count = search.counts[0] + search.counts[1] + search.counts[2] + search.counts[3];
    const int active = count - search.counts[0];
    if (!active) return cudaSuccess;
    eighthPelKernel<<<(active + 3) / 4, 128, 0, stream>>>(f, search, count);
    return cudaGetLastError();
}


}  // namespace pf
