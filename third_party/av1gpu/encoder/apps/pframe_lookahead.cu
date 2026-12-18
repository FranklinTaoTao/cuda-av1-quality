#include "pframe_lookahead.h"

#include <climits>
#include <cstddef>

namespace pf {
namespace {
// A warp processes an 8x8 block. Pairing adjacent samples gives an edge
// measurement without another pass over the picture.
__global__ void lumaSketchKernel(const uint8_t *src, const uint8_t *future, int pitch,
                                 int cols, int cells, uint8_t *means, unsigned *totals) {
    const int lane = threadIdx.x;
    const int i = 8 * blockIdx.x + threadIdx.y;
    if (i >= cells) return;
    const int x = (i % cols) * 8 + (lane & 3) * 2, y = (i / cols) * 8 + lane / 4;
    const size_t p = size_t(y) * pitch + x;
    unsigned a = src[p] + src[p + 1], b = future[p] + future[p + 1];
    unsigned detail = abs(int(src[p]) - int(src[p + 1]));
    for (int shift = 16; shift; shift >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, shift);
        b += __shfl_down_sync(0xffffffffu, b, shift);
        detail += __shfl_down_sync(0xffffffffu, detail, shift);
    }
    if (!lane) {
        means[i] = uint8_t((a + 32) / 64);
        means[cells + i] = uint8_t((b + 32) / 64);
        atomicAdd(totals + 3, detail);
    }
}

// One CTA per 64x64 luma region. Compare the first sketch against the
// second at +/-32 pixels, including the co-located position. Incomplete
// regions near the frame boundary only contribute their visible samples.
__global__ void localChangeKernel(const uint8_t *means, int cols, int rows, unsigned *totals) {
    __shared__ uint8_t tile[64], search[256];
    __shared__ unsigned costs[4];
    const int t = threadIdx.x;
    const int ox = blockIdx.x * 8, oy = blockIdx.y * 8;
    const int nx = min(8, cols - ox), ny = min(8, rows - oy);
    if (t < 64) {
        const int x = min(ox + (t & 7), cols - 1), y = min(oy + t / 8, rows - 1);
        tile[t] = means[y * cols + x];
    }
    for (int i = t; i < 256; i += 128) {
        const int x = min(max(ox + (i & 15) - 4, 0), cols - 1);
        const int y = min(max(oy + i / 16 - 4, 0), rows - 1);
        search[i] = means[(rows + y) * cols + x];
    }
    __syncthreads();
    unsigned cost = 0xffffffffu;
    if (t < 81) {
        cost = 0;
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x)
                cost += abs(int(tile[y * 8 + x]) - int(search[(t / 9 + y) * 16 + t % 9 + x]));
        if (t == 40) atomicAdd(totals, cost);
    }
    for (int i = 16; i; i >>= 1) cost = min(cost, __shfl_down_sync(0xffffffffu, cost, i));
    if ((t & 31) == 0) costs[t / 32] = cost;
    __syncthreads();
    if (!t) {
        const unsigned best = min(min(costs[0], costs[1]), min(costs[2], costs[3]));
        atomicAdd(totals + 1, best);
        if (best > 10u * nx * ny) atomicAdd(totals + 2, unsigned(nx * ny));
    }
}
}  // namespace

Lookahead::~Lookahead() {
    if (totals_) cudaFree(totals_);
    if (means_) cudaFree(means_);
}

cudaError_t Lookahead::measure(const uint8_t *src, const uint8_t *future, int w, int h, int pitch,
                               cudaStream_t stream, Activity &out) {
    // Worst case detail is 255 for every pair. Keep all counters exact.
    if (!src || !future || w < 8 || h < 8 || (w | h) & 7 || pitch < w ||
        size_t(w) * h / 2 > UINT_MAX / 255u) return cudaErrorInvalidValue;
    const int cols = w / 8, rows = h / 8, n = cols * rows;
    if (!means_) {
        auto error = cudaMalloc(&means_, 2 * size_t(n));
        if (error == cudaSuccess) error = cudaMalloc(&totals_, 4 * sizeof(unsigned));
        if (error != cudaSuccess) return error;
        cells_ = n;
    }
    if (cells_ != size_t(n)) return cudaErrorInvalidValue;
    unsigned counts[4];
    auto e = cudaMemsetAsync(totals_, 0, sizeof(counts), stream);
    if (e != cudaSuccess) return e;
    lumaSketchKernel<<<(n + 7) / 8, dim3(32, 8), 0, stream>>>(src, future, pitch, cols, n, means_, totals_);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    localChangeKernel<<<dim3((cols + 7) / 8, (rows + 7) / 8), 128, 0, stream>>>(means_, cols, rows, totals_);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpyAsync(counts, totals_, sizeof(counts), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess) {
        out.change = double(counts[0]) / n;
        out.residual = double(counts[1]) / n;
        out.busy = double(counts[2]) / n;
        out.detail = double(counts[3]) / (32 * n);
    }
    return e;
}

}  // namespace pf
