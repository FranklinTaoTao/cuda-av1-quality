#include "pframe_key.h"

namespace pf {
namespace {

__device__ __forceinline__ float sumGroup(float x) {
    for (int shift = 16; shift; shift >>= 1) x += __shfl_down_sync(0xffffffffu, x, shift);
    return x;
}

// One thread per 4x4 tile. Comparing tile means tolerates small shifts in
// textured backgrounds that would produce large per-pixel differences.
__global__ void keyScoreKernel(const uint8_t *center, const uint8_t *later, const uint8_t *last,
                               int w, int h, int pitch, const float *importance, float *scores) {
    const int t = threadIdx.x, ox = blockIdx.x * 64, oy = blockIdx.y * 64;
    const int x = ox + 4 * (t & 15), y = oy + 4 * (t >> 4);
    __shared__ float2 totals[8];
    int detail = 0;
    float stable = 0;
    if (x < w && y < h) {
        // DependencyMap requires both dimensions to be multiples of eight.
        int da = 0, db = 0;
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                const int at = (y + j) * pitch + x + i, v = center[at];
                da += v - int(later[at]);
                db += v - int(last[at]);
                if (!((i | j) & 1))
                    detail += abs(v - int(center[at + 1])) + abs(v - int(center[at + pitch]));
            }
        }
        // Half weight for a 16-level difference in the tile mean.
        constexpr float half = (16.f * 16.f) * (16.f * 16.f);
        stable = .5f * (half / (half + da * da) + half / (half + db * db));
    }
    stable = sumGroup(stable);
    const float activity = sumGroup(float(detail));
    if (!(t & 31)) totals[t >> 5] = make_float2(stable, activity);
    __syncthreads();
    if (t) return;
    float sum = 0, gradient = 0;
    for (int i = 0; i < 8; ++i) {
        sum += totals[i].x;
        gradient += totals[i].y;
    }
    const int tiles = min(64, w - ox) * min(64, h - oy) / 16;
    const float persistence = sum / tiles;
    const float texture = log2f(1.f + gradient / (8.f * tiles));
    const int index = blockIdx.y * gridDim.x + blockIdx.x;
    // Texture matters most where a key can carry it across many frames.
    // At low persistence, discount texture that will soon need replacing.
    const float support = persistence * persistence;
    scores[index] = importance[index] + (support - .25f) * texture;
    scores[index + gridDim.x * gridDim.y] = support;
}

__global__ void keyQuantKernel(const float *scores, int n, int base, uint8_t *q) {
    __shared__ float3 sums[8];
    const int t = threadIdx.x;
    float sum = 0, square = 0, total = 0;
    for (int i = t; i < n; i += 256) {
        const float v = scores[i];
        sum += v;
        square += v * v;
        total += scores[i + n];
    }
    sum = sumGroup(sum);
    square = sumGroup(square);
    total = sumGroup(total);
    if (!(t & 31)) sums[t >> 5] = make_float3(sum, square, total);
    __syncthreads();
    float mean = 0, power = 0, support = 0;
    for (int i = 0; i < 8; ++i) {
        mean += sums[i].x;
        power += sums[i].y;
        support += sums[i].z;
    }
    mean /= n;
    const float spread = sqrtf(fmaxf(0.f, power / n - mean * mean));
    // Save bits for inter pictures on pans and rapidly changing content.
    const float active = __saturatef(4.f * (support / n - 1.f / 6.f));
    const float scale = (16.f + 16.f * active) / fmaxf(.24f, spread);
    const float offset = 2.f - 11.f * active;
    for (int i = t; i < n; i += 256) {
        const float shift = fminf(56.f, fmaxf(-56.f, (mean - scores[i]) * scale));
        const int target = max(1, min(255, base + __float2int_rn(shift + offset)));
        int delta = target - base;
        // Near the top of the Q scale, a given index change has a
        // larger effect on the quantizer step and the cost of detail.
        if (base >= 180 && delta > 0) delta = (delta + 1) / 2;
        q[i] = uint8_t(base + delta);
    }
}

}  // namespace

KeyAllocation::~KeyAllocation() {
    if (scores_) cudaFree(scores_);
}

cudaError_t KeyAllocation::plan(DependencyMap &dependency, const uint8_t *const *pictures, int n,
                                int w, int h, int pitch, int qindex, cudaStream_t stream, std::vector<uint8_t> &q) {
    if (!pictures || n < 2 || n > 32 || qindex < 1 || qindex > 255) return cudaErrorInvalidValue;
    const uint8_t *reverse[33]{};
    for (int k = 0; k <= n; ++k) reverse[k] = pictures[n - k];
    auto e = dependency.analyze(reverse, n, n, w, h, pitch, stream);
    if (e != cudaSuccess) return e;
    const dim3 dim((w + 63) / 64, (h + 63) / 64);
    const int count = dim.x * dim.y;
    if (!scores_) {
        e = cudaMalloc(&scores_, count * (2 * sizeof(float) + sizeof(uint8_t)));
        if (e != cudaSuccess) return e;
        count_ = count;
    }
    if (count_ != size_t(count)) return cudaErrorInvalidValue;
    auto *targets = reinterpret_cast<uint8_t *>(scores_ + 2 * count);
    keyScoreKernel<<<dim, 256, 0, stream>>>(pictures[0], pictures[n / 2], pictures[n], w, h, pitch,
                                           dependency.at(n - 1), scores_);
    keyQuantKernel<<<1, 256, 0, stream>>>(scores_, count, qindex, targets);
    e = cudaGetLastError();
    if (e == cudaSuccess) {
        q.resize(count);
        e = cudaMemcpyAsync(q.data(), targets, count, cudaMemcpyDeviceToHost, stream);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    dependency.reset();
    return e;
}

}  // namespace pf
