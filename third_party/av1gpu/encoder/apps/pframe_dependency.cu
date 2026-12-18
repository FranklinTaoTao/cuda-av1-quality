#include "pframe_dependency.h"

#include <algorithm>
#include <climits>

namespace pf {
namespace {

using Mass = unsigned long long;
constexpr float kUnit = 4096.0f;

struct Layout {
    int width, height, cols, rows;
    size_t pixels, cells;
    const uint8_t *half;
    Mass *flow;
};

__device__ __forceinline__ int sumWarp(int value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, value);
#else
    for (int s = 16; s > 0; s >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, s);
    return value;
#endif
}

__global__ void reduceLumaKernel(const uint8_t *in, int pitch, uint8_t *out,
                                  int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const uint8_t *p = in + (2 * y) * pitch + 2 * x;
    out[y * width + x] = uint8_t((2 + int(p[0]) + p[1] + p[pitch] + p[pitch + 1]) >> 2);
}

struct Match {
    int dx, dy, sad, first, second;
};

// Two half-resolution samples per lane represent a 16x16 luma block.
// First sample the broader motion range, then refine in progressively
// smaller rings. A slight displacement penalty disambiguates flat areas.
__device__ __forceinline__ Match match(const Layout &g, int index, int distance, int x, int y,
                                       int a, int b, int span) {
    const uint8_t *src = g.half + g.pixels * index;
    int bestScore = INT_MAX;
    Match best{};
    auto test = [&](int dx, int dy) {
        const int row = min(g.height - 1, max(0, y + dy)) * g.width;
        const int p = src[row + min(g.width - 1, max(0, x + dx))];
        const int q = src[row + min(g.width - 1, max(0, x + dx + 1))];
        const int sad = sumWarp(abs(p - a) + abs(q - b));
        const int score = 2 * sad + abs(dx) + abs(dy);
        if (score < bestScore) {
            bestScore = score;
            best = {dx, dy, sad, p, q};
        }
    };
    int step = distance <= 2 ? 2 : distance <= 4 ? 4 : distance <= 8 ? 8 : 16;
    for (int j = -span; j <= span; ++j)
        for (int i = -span; i <= span; ++i)
            test(i * step, j * step);
    for (step >>= 1; step; step >>= 1) {
        const int dx = best.dx, dy = best.dy;
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i)
                if (i || j) test(dx + i * step, dy + j * step);
    }
    return best;
}

__device__ __forceinline__ float warpTotal(float x) {
#pragma unroll
    for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffffu, x, s);
    return x;
}

// An orthonormal 8x8 Walsh transform, two coefficients per lane.
__device__ __forceinline__ float2 spectralPair(int a, int b) {
    const int t = threadIdx.x;
    int u = a + b, v = a - b;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        u = __shfl_xor_sync(0xffffffffu, u, s) + ((t & s) ? -u : u);
        v = __shfl_xor_sync(0xffffffffu, v, s) + ((t & s) ? -v : v);
    }
    return make_float2(t == 0 ? 0.f : 0.125f * u, 0.125f * v);
}

// Proxy for coding distortion after a residual can cancel a badly
// predicted transform coefficient. The reference has a separate
// quantization floor, so prediction gets less credit when that floor
// barely changes the child's error.
__device__ __forceinline__ float degradation(int a, int b, Match p, Match q, int average) {
    int u = p.first, v = p.second;
    if (average < INT_MAX) {
        if (average <= min(p.sad, q.sad)) {
            u = (u + q.first + 1) >> 1;
            v = (v + q.second + 1) >> 1;
        } else if (q.sad < p.sad) {
            u = q.first;
            v = q.second;
        }
    }
    const float2 x = spectralPair(a, b);
    const float2 pred = spectralPair(u, v);
    // Effective uncertainty on half-resolution coefficients. The child
    // typically has a coarser quantizer than the reference.
    constexpr float parent = 11.f * 11.f;
    constexpr float child = parent * 1.8f * 1.8f;
    auto loss = [&](float val, float ref) {
        const float residual = val - ref;
        const float e = residual * residual;
        const float energy = ref * ref;
        const float noise = energy * parent / (energy + parent);
        const float degraded = e + noise;
        auto cost = [&](float d) { return child * d / (child + d); };
        const float raw = cost(e);
        const float rec = cost(degraded);
        return make_float3(raw, rec, cost(val * val));
    };
    const float3 m = loss(x.x, pred.x), n = loss(x.y, pred.y);
    const float raw = warpTotal(m.x + n.x);
    const float rec = warpTotal(m.y + n.y);
    const float signal = warpTotal(m.z + n.z);
    const float vulnerability = fmaxf(0.f, rec - raw) / (rec + 64.f);
    const float predictable = fmaxf(0.f, signal - raw) / (signal + 64.f);
    return vulnerability * fminf(1.f, 2.f * predictable);
}

// One full-resolution pixel is half a sample on the analysis planes.
// Keep the coarse offset for overlap and refine its matching cost.
__device__ __forceinline__ Match refineSubpixel(const Layout &g, int index, int x, int y, int a, int b, Match start) {
    const uint8_t *src = g.half + g.pixels * index;
    Match best = start;
    const int cx = x + start.dx, cy = y + start.dy;
    auto sample = [&](int x0, int y0) {
        return int(src[min(g.height - 1, max(0, y0)) * g.width + min(g.width - 1, max(0, x0))]);
    };
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            auto avg = [&](int i, int mid) {
                return (mid + sample(i, cy + dy) + sample(i + dx, cy) + sample(i + dx, cy + dy) + 2) >> 2;
            };
            const int p = avg(cx, start.first), q = avg(cx + 1, start.second);
            const int sad = sumWarp(abs(a - p) + abs(b - q));
            if (sad < best.sad) best = {start.dx, start.dy, sad, p, q};
        }
    }
    return best;
}

// Accumulate the overlap with up to four reference cells. Integer
// accumulation keeps results independent of CTA and warp scheduling.
__device__ __forceinline__ void distribute(const Layout &g, int index, int x, int y,
                                            const Match &mv, float amount) {
    if (index <= 0 || amount <= 0.f) return;
    Mass *plane = g.flow + size_t(index) * g.cells;
    const int px = max(0, min(8 * (g.cols - 1), x + mv.dx));
    const int py = max(0, min(8 * (g.rows - 1), y + mv.dy));
    const int base = (py >> 3) * g.cols + (px >> 3);
    const int ux = px & 7, uy = py & 7;
    const float unit = (kUnit / 64.f) * amount;
    for (int j = 0; j <= (uy > 0); ++j) {
        for (int i = 0; i <= (ux > 0); ++i) {
            const int overlap = (j ? uy : 8 - uy) * (i ? ux : 8 - ux);
            const Mass value = __float2ull_rn(unit * overlap);
            if (value) atomicAdd(plane + base + j * g.cols + i, value);
        }
    }
}

__global__ void propagateKernel(Layout g, int frame, int left, int right) {
    const int lane = threadIdx.x, i = blockIdx.x * blockDim.y + threadIdx.y;
    if (i >= g.cells) return;
    const int bx = (i % g.cols) * 8, by = (i / g.cols) * 8;
    const int x = min(g.width - 2, bx + 2 * (lane & 3));
    const int y = min(g.height - 1, by + (lane >> 2));
    const uint8_t *src = g.half + g.pixels * frame;
    const int a = src[y * g.width + x], b = src[y * g.width + x + 1];
    const int dc = (sumWarp(a + b) + 32) >> 6;
    const int intra = sumWarp(abs(a - dc) + abs(b - dc));
    if (!intra) return;
    const auto l = refineSubpixel(g, left, x, y, a, b, match(g, left, frame - left, x, y, a, b, 5));
    Match r{};
    int average = INT_MAX;
    if (right >= 0) {
        r = refineSubpixel(g, right, x, y, a, b, match(g, right, right - frame, x, y, a, b, 5));
        average = sumWarp(abs(a - ((l.first + r.first + 1) >> 1)) +
                          abs(b - ((l.second + r.second + 1) >> 1)));
    }
    const float confidence = degradation(a, b, l, r, average);
    if (lane || confidence <= 0.f) return;
    float fraction = 1.f;
    const float floor = 4.f * 64.f;
    if (right >= 0) {
        const float scoreL = l.sad + floor, scoreR = r.sad + floor;
        fraction = (scoreR * scoreR) / (scoreL * scoreL + scoreR * scoreR);
        if (average < min(l.sad, r.sad)) fraction = 0.5f + 0.5f * (fraction - 0.5f);
    }
    const float fromChildren = float(g.flow[g.cells * frame + i]) / kUnit;
    const float visible = min(8, g.width - bx) * min(8, g.height - by) / 64.f;
    const float amount = confidence * (visible + fromChildren);
    distribute(g, left, bx, by, l, fraction * amount);
    if (right >= 0) distribute(g, right, bx, by, r, (1.f - fraction) * amount);
}

__global__ void summarizeKernel(Layout g, int stride, int cols, int count, float *map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * stride) return;
    const int frame = 1 + i / stride;
    const int ox = ((i % stride) % cols) * 4, oy = ((i % stride) / cols) * 4;
    const Mass *plane = g.flow + size_t(frame) * g.cells;
    Mass total = 0;
    for (int y = oy; y < min(g.rows, oy + 4); ++y)
        for (int x = ox; x < min(g.cols, ox + 4); ++x)
            total += plane[y * g.cols + x];
    const float area = min(32, g.width - 8 * ox) * min(32, g.height - 8 * oy) / 64.f;
    map[i] = log2f(1.f + float(total) / (kUnit * area));
}

}  // namespace

DependencyMap::~DependencyMap() {
    if (half_) cudaFree(half_);
}

cudaError_t DependencyMap::analyze(const uint8_t *const *src, int n, int last, int width,
                                   int height, int pitch, cudaStream_t stream, uint64_t first) {
    reset();
    const uint64_t next = previous_.next;
    previous_.next = 0;
    if (n < 2 || n > 32 || last < n || last > 64 || !src || width < 8 || height < 8 ||
        (width | height) & 7 || pitch < width || size_t(pitch) * height > INT_MAX) return cudaErrorInvalidValue;
    for (int i = 0; i <= last; ++i) if (!src[i]) return cudaErrorInvalidValue;
    // The previous extra group is precisely the new current group. Its
    // votes have not been modified by later kernels, which only write to
    // earlier references. A cut, short horizon, slot change or new stream
    // forces a complete walk.
    const bool reuse = first && first == next && last == 2 * n && n == previous_.n &&
                       width == previous_.width && height == previous_.height && pitch == previous_.pitch &&
                       stream == previous_.stream && std::equal(src, src + n + 1, previous_.frames);
    const int cols = (width + 15) / 16, rows = (height + 15) / 16;
    const int sbCols = (width + 63) / 64, sbRows = (height + 63) / 64;
    const int stride = sbCols * sbRows;
    const size_t pixels = size_t(width) * height / 4, cells = size_t(cols) * rows;
    const size_t halfBytes = pixels * (last + 1);
    const size_t flowBytes = cells * (last + 1) * sizeof(Mass);
    const size_t size = halfBytes + flowBytes + size_t(stride) * n * sizeof(float);
    if (size > bytes_) {
        if (half_) {
            const auto e = cudaFree(half_);
            half_ = nullptr;
            bytes_ = 0;
            if (e != cudaSuccess) return e;
        }
        const auto e = cudaMalloc(&half_, size);
        if (e != cudaSuccess) return e;
        bytes_ = size;
    }
    flow_ = reinterpret_cast<Mass *>(half_ + halfBytes);
    map_ = reinterpret_cast<float *>(half_ + halfBytes + flowBytes);
    cudaError_t e = cudaSuccess;
    if (reuse) {
        const size_t bytes = n * cells * sizeof(Mass);
        Mass *extra = flow_ + (n + 1) * cells;
        e = cudaMemcpyAsync(flow_ + cells, extra, bytes, cudaMemcpyDeviceToDevice, stream);
        if (e == cudaSuccess) e = cudaMemsetAsync(extra, 0, bytes, stream);
    } else {
        e = cudaMemsetAsync(flow_, 0, flowBytes, stream);
    }
    if (e != cudaSuccess) return e;
    const Layout g{width / 2, height / 2, cols, rows, pixels, cells, half_, flow_};
    const dim3 blocks((g.width + 31) / 32, (g.height + 7) / 8);
    for (int i = reuse ? n : 0; i <= last; ++i) {
        reduceLumaKernel<<<blocks, dim3(32, 8), 0, stream>>>(
            src[i], pitch, half_ + pixels * i, g.width, g.height);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }

    // Walk in reverse prediction order. A child contributes to its
    // parent after all descendants of that child have contributed.
    auto propagate = [&](int frame, int left, int right) {
        if (e != cudaSuccess) return;
        propagateKernel<<<(cells + 3) / 4, dim3(32, 4), 0, stream>>>(g, frame, left, right);
        e = cudaGetLastError();
    };
    auto walk = [&](auto &self, int left, int right) -> void {
        if (right <= left + 1) return;
        const int mid = (left + right) / 2;
        self(self, left, mid);
        self(self, mid, right);
        propagate(mid, left, right);
    };
    if (last > n) {
        walk(walk, n, last);
        propagate(last, n, -1);
    }
    if (!reuse) walk(walk, 0, n);
    if (e != cudaSuccess) return e;
    summarizeKernel<<<(n * stride + 127) / 128, 128, 0, stream>>>(g, stride, sbCols, n, map_);
    e = cudaGetLastError();
    if (e == cudaSuccess) {
        if (first && last == 2 * n) {
            previous_ = {first + n, n, width, height, pitch, stream};
            std::copy_n(src + n, n + 1, previous_.frames);
        }
        count_ = n;
        stride_ = stride;
    }
    return e;
}

}  // namespace pf
