#include "pframe_motion.h"
#include "pframe_mf.h"

#include <algorithm>
#include <climits>

namespace pf {

// Store the original vector and positive reference distance. Hints remain fixed
// for the lifetime of a reference slot. A zero distance denotes an unusable cell.
struct Cell {
    Mv mv;
    int distance;
};

namespace {

constexpr int kThreads = 256;
struct SaveArgs {
    int distance[4];  // LAST, ALTREF, LAST+ALTREF, ALTREF2
};

__global__ void saveMotionKernel(Cell *dst, const BlockInfo *grid, int pitch, int cols,
                                  int cells, SaveArgs save) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const BlockInfo &b = grid[(i / cols) * pitch + (i % cols)];
    Cell c{};
    if (!b.intra) {
        // For compound blocks the last eligible list wins. A valid past
        // reference beyond 31 supersedes the other list but cannot be projected.
        if (save.distance[b.ref] > 0 && abs(int(b.mv.row)) < 4096 && abs(int(b.mv.col)) < 4096)
            c = {b.mv, save.distance[b.ref]};
        if (b.ref == 2 && save.distance[1] > 0 && abs(int(b.mv2.row)) < 4096 && abs(int(b.mv2.col)) < 4096)
            c = {b.mv2, save.distance[1]};
    }
    dst[i] = c;
}

__device__ __constant__ int divMult[32] = {
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638,
    1489, 1365, 1260, 1170, 1092, 1024, 963, 910, 862, 819, 780,
    744, 712, 682, 655, 630, 606, 585, 564, 546, 528
};

__device__ __forceinline__ int16_t scaleMv(int mv, int multiplier) {
    // |mv| <= 4095, |multiplier| <= 31 * 16384. Signed 32-bit including rounding.
    const int v = mv * multiplier;
    const int mag = min((abs(v) + 8192) >> 14, 16383);
    return int16_t(v < 0 ? -mag : mag);
}

struct Projection {
    const Cell *sources[5];
    int sign[5], numerator[5], target[8];
    int cols, rows, cells;
    unsigned mask;
};

// The projection location and collision order do not depend on which destination
// reference is being queried. One atomic maximum picks the final writer in the
// spec's source order, then raster order. Zero is reserved for an empty cell.
__global__ void scatterMotionKernel(Projection a, unsigned *winner) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.cells) return;
    const int k = blockIdx.y;
    const Cell c = a.sources[k][i];
    if (!c.distance || c.distance > 31) return;
    const int mul = a.numerator[k] * divMult[c.distance];
    const int y = i / a.cols, x = i % a.cols;
    const int py = y + a.sign[k] * (scaleMv(c.mv.row, mul) / 64);
    const int px = x + a.sign[k] * (scaleMv(c.mv.col, mul) / 64);
    if (py < 0 || py >= a.rows || (py >> 3) != (y >> 3)) return;
    if (px < 0 || px >= a.cols || abs((px >> 3) - (x >> 3)) > 1) return;
    atomicMax(winner + py * a.cols + px, unsigned(k * a.cells + i + 1));
}

__global__ void gatherMotionKernel(Projection a, const unsigned *winner, Mv *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.cells) return;
    const unsigned rank = winner[i];
    Cell c{};
    if (rank) c = a.sources[(rank - 1) / a.cells][(rank - 1) % a.cells];
    const int recip = divMult[c.distance];
    for (int dst = 0; dst < 8; ++dst) {
        Mv v{pfm::kInvalid, pfm::kInvalid};
        if (rank && (a.mask & (1u << dst))) {
            const int mul = a.target[dst] * recip;
            v = {scaleMv(c.mv.row, mul), scaleMv(c.mv.col, mul)};
        }
        out[dst * a.cells + i] = v;
    }
}
}  // namespace

DeviceMotion::~DeviceMotion() {
    if (winner_) cudaFree(winner_);
    if (cells_) cudaFree(cells_);
}

void DeviceMotion::reset() {
    for (auto &slot : slots_) slot.inter = false;
}

cudaError_t DeviceMotion::project(const MotionPlan &p, int cols, int rows, unsigned usedMask,
                                  Mv *out, cudaStream_t stream) {
    if (cols <= 0 || rows <= 0 || size_t(cols) * rows > INT_MAX / 8) return cudaErrorInvalidValue;
    const int count = cols * rows;
    if (!cells_) {
        cudaError_t e = cudaMalloc(&cells_, 8 * size_t(count) * sizeof(Cell));
        if (e == cudaSuccess) e = cudaMalloc(&winner_, count * sizeof(unsigned));
        if (e != cudaSuccess) return e;
        cols_ = cols;
        rows_ = rows;
    }
    if (cols_ != cols || rows_ != rows) return cudaErrorInvalidValue;
    const auto src = pfm::sourceOrder(slots_, p.refSlot, p.orderHints, p.hint, p.bits);
    Projection a{};
    a.cols = cols; a.rows = rows; a.cells = count; a.mask = usedMask;
    int n = 0;
    for (int k = 0; k < src.count; k++) {
        const int r = src.names[k];
        const int d = pfw::relDist(p.orderHints[r], p.hint, p.bits);
        if (std::abs(d) > 31) continue;
        a.sources[n] = cells_ + count * p.refSlot[r - 1];
        a.numerator[n] = d * src.signs[k];
        a.sign[n++] = src.signs[k];
    }
    for (int d = 1; d < 8; ++d)
        a.target[d] = std::clamp(pfw::relDist(p.hint, p.orderHints[d], p.bits), -31, 31);
    const int blocks = (count + kThreads - 1) / kThreads;
    cudaError_t e = cudaMemsetAsync(winner_, 0, count * sizeof(unsigned), stream);
    if (e != cudaSuccess) return e;
    if (n) {
        scatterMotionKernel<<<dim3(blocks, n), kThreads, 0, stream>>>(a, winner_);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    gatherMotionKernel<<<blocks, kThreads, 0, stream>>>(a, winner_, out);
    return cudaGetLastError();
}

cudaError_t DeviceMotion::store(const MotionPlan &p, const int names[3], const BlockInfo *grid,
                                int pitch, cudaStream_t stream) {
    if (!cells_ || p.outSlot < 0 || p.outSlot >= 8) return cudaErrorInvalidValue;
    Slot &s = slots_[p.outSlot];
    s.inter = true;
    std::copy_n(p.orderHints, 8, s.savedHint);
    SaveArgs a{};
    for (int k = 0; k < 4; k++) {
        const int ref = names[k == 3 ? 2 : k == 1 ? 1 : 0];
        a.distance[k] = -pfw::relDist(p.orderHints[ref], p.hint, p.bits);
    }
    const int count = cols_ * rows_;
    saveMotionKernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        cells_ + count * p.outSlot, grid, pitch, cols_, count, a);
    return cudaGetLastError();
}
}  // namespace pf
