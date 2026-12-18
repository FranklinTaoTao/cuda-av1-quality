#include "pframe_forecast.h"

#include <cmath>

namespace pf {
namespace {

using Counter = unsigned long long;

__global__ void averageKernel(const uint8_t *src, int width, int height, uint8_t *small) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int w = width / 4, h = height / 4;
    if (x >= w || y >= h) return;
    const uint8_t *at = src + size_t(blockIdx.z) * width * height + 4 * (y * width + x);
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p = *reinterpret_cast<const uint32_t *>(at + j * width);
        sum += __vsadu4(p, 0);
    }
    small[(blockIdx.z * h + y) * w + x] = uint8_t((sum + 8) >> 4);
}

__device__ __forceinline__ unsigned minimum(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, value);
#else
    for (int i = 16; i; i >>= 1) value = min(value, __shfl_xor_sync(0xffffffffu, value, i));
    return value;
#endif
}

__device__ __forceinline__ unsigned bestOffset(unsigned value) {
    __shared__ unsigned group[8], winner;
    const int t = threadIdx.x;
    const unsigned v = minimum(value);
    if (!(t & 31)) group[t / 32] = v;
    __syncthreads();
    if (t < 32) {
        const unsigned result = minimum(t < 8 ? group[t] : 0xffffffffu);
        if (!t) winner = result;
    }
    __syncthreads();
    return winner;
}

__device__ __forceinline__ void accumulate(Counter *sums, int key, unsigned value) {
#if __CUDA_ARCH__ >= 800
    value = __reduce_add_sync(0xffffffffu, value);
#else
    for (int i = 16; i; i >>= 1) value += __shfl_down_sync(0xffffffffu, value, i);
#endif
    if (!(threadIdx.x & 31)) atomicAdd(sums + key, Counter(value));
}

// Match one 32x32 region per CTA on a downsampled grid, followed by a
// full-resolution refinement. The coarse and refined errors measure how
// much large-scale structure and fine detail a future reference can reuse.
__global__ void predictCostKernel(const uint8_t *src, const uint8_t *small, int width, int height,
                                  Counter *sums) {
    __shared__ uint8_t tile[64], area[40 * 40];
    const int t = threadIdx.x;
    const int x0 = blockIdx.x * 32, y0 = blockIdx.y * 32;
    const int w = width / 4, h = height / 4;
    const int cols = min(8, w - x0 / 4), rows = min(8, h - y0 / 4);
    const uint8_t *target = src + size_t(width) * height;
    const uint8_t *tx = small + size_t(w) * h;
    if (t < 64) tile[t] = tx[min(h - 1, y0 / 4 + t / 8) * w + min(w - 1, x0 / 4 + t % 8)];
    for (int j = t; j < 40 * 40; j += 256) {
        const int x = min(max(x0 / 4 + j % 40 - 16, 0), w - 1);
        const int y = min(max(y0 / 4 + j / 40 - 16, 0), h - 1);
        area[j] = small[y * w + x];
    }
    __syncthreads();
    unsigned best = 0xffffffffu;
    for (int i = t; i < 33 * 33; i += 256) {
        unsigned sad = 0;
        for (int j = 0; j < rows; ++j)
            for (int k = 0; k < cols; ++k)
                sad += abs(int(tile[j * 8 + k]) - int(area[(i / 33 + j) * 40 + i % 33 + k]));
        if (i == 544) atomicAdd(sums + 6, Counter(sad));
        best = min(best, (sad << 18) | (unsigned(abs(i % 33 - 16) + abs(i / 33 - 16)) << 11) | unsigned(i));
    }
    const unsigned coarse = bestOffset(best);
    const int which = coarse & 2047;
    const int mx = (which % 33 - 16) * 4, my = (which / 33 - 16) * 4;
    if (!t) atomicAdd(sums + 2, Counter(coarse >> 18));
    unsigned rank = 0xffffffffu;
    if (t < 49) {
        const int dx = mx + t % 7 - 3, dy = my + t / 7 - 3;
        unsigned sad = 0;
        for (int y = y0; y < min(height, y0 + 32); y += 2) {
            const uint8_t *row = src + min(max(y + dy, 0), height - 1) * width;
            for (int x = x0; x < min(width, x0 + 32); x += 2)
                sad += abs(int(target[y * width + x]) - int(row[min(max(x + dx, 0), width - 1)]));
        }
        // Up to 67 samples per axis. Keep all eight tie-break bits
        // separate from the 16-bit SAD and the six-bit trial index.
        rank = (sad << 14) | (unsigned(abs(dx) + abs(dy)) << 6) | unsigned(t);
    }
    const int chosen = bestOffset(rank) & 63;
    const int dx = mx + chosen % 7 - 3, dy = my + chosen / 7 - 3;
    const int x = x0 + 2 * (t & 15), y = y0 + 2 * (t >> 4);
    unsigned error = 0, gradient = 0, motion = 0, edges = 0;
    if (x < width && y < height) {
        const uint8_t *p = target + y * width + x;
        const int sx = min(max(x + dx, 0), width - 1);
        const int sy = min(max(y + dy, 0), height - 1);
        error = abs(int(p[0]) - int(src[sy * width + sx]));
        gradient = abs(int(p[0]) - int(p[1])) + abs(int(p[0]) - int(p[width]));
        motion = abs(dx) + abs(dy);
        edges = gradient > 24;
    }
    accumulate(sums, 0, gradient);
    accumulate(sums, 1, error);
    accumulate(sums, 3, motion);
    accumulate(sums, 4, error * error);
    accumulate(sums, 5, edges);
}

}  // namespace

Forecast::~Forecast() {
    if (data_) cudaFree(data_);
    if (sums_) cudaFree(sums_);
}

cudaError_t Forecast::measure(const uint8_t *earlier, const uint8_t *later, int w, int h,
                              cudaStream_t stream, ForecastSample &out) {
    if (!earlier || !later || w < 8 || h < 8 || ((w | h) & 7) || size_t(w) * h > 0x3fffffffu)
        return cudaErrorInvalidValue;
    const size_t pixels = size_t(w) * h;
    Counter counts[7];
    if (!data_) {
        auto status = cudaMalloc(&data_, 2 * pixels + pixels / 8);
        if (status == cudaSuccess) status = cudaMalloc(&sums_, sizeof(counts));
        if (status != cudaSuccess) return status;
        bytes_ = pixels;
    }
    if (bytes_ != pixels) return cudaErrorInvalidValue;
    auto e = cudaMemcpyAsync(data_, earlier, pixels, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(data_ + pixels, later, pixels, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = cudaMemsetAsync(sums_, 0, sizeof(counts), stream);
    if (e != cudaSuccess) return e;
    auto *small = data_ + 2 * pixels;
    averageKernel<<<dim3((w + 127) / 128, (h + 31) / 32, 2), dim3(32, 8), 0, stream>>>(data_, w, h, small);
    predictCostKernel<<<dim3((w + 31) / 32, (h + 31) / 32), 256, 0, stream>>>(data_, small, w, h, sums_);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpyAsync(counts, sums_, sizeof(counts), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess) {
        const double n = double(pixels / 4);
        out.detail = counts[0] / (n * 2);
        out.residual = counts[1] / n;
        out.coarse = counts[2] * 4. / n;
        out.motion = counts[3] / n;
        out.rms = std::sqrt(counts[4] / n);
        out.texture = counts[5] / n;
        out.change = counts[6] * 4. / n;
    }
    return e;
}

}  // namespace pf
