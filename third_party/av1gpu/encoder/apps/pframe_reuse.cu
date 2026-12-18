// AV1 skip_mode on intact, skipped 64x64 superblocks. A change of
// predictor can reduce the header to one symbol. It also changes the
// predictions available to later neighbours. Re-evaluate in causal order
// with the actual rounded, clipped compound prediction on all three planes.
#include "pframe_search.h"
#include "dev_common.cuh"
#include "gpu_coeff_payload.cuh"
#include "inter_tables.h"
#include "pframe_job.cuh"
#include "pframe_predict.cuh"
#include <cuda/atomic>

namespace pf {
namespace {

// The intra selections are final, but their reconstruction follows this
// pass. Represent them as intra in the spatial motion stack already.
__global__ void prepareReuseKernel(TileJob j, const uint32_t *intra) {
    const int sb = blockIdx.x, k = threadIdx.x;
    if (k >= j.entryCount[sb]) return;
    const auto &e = j.entries[sb * 64 + k];
    pft2::TileCoder t;
    t.fs = &j.fs;
    t.mi = j.mi;
    t.curOrder = e.order;
    const int pos = (e.r >> 1) * j.fs.gcols + (e.c >> 1);
    BlockInfo b = j.grid[pos];
    if (intra && intra[pos]) b.intra = 1;
    t.fillModeInfo(e.r, e.c, e.lw, e.lh, b);
}

struct ReusePass {
    TileJob j;
    Frame f;
    pft2::InterCdfs *defaults;
    BlockInfo *grid;
    const uint32_t *intra;
    const LocalQuant *q;
    uint8_t *recon;
    float lambda;
    int *progress;
};

// One lane walks the neighbouring modes. The other lanes then price
// up to eight AV1 inter modes and four reference indices in parallel.
// The final entropy pass will use its own contexts to choose the mode.
__device__ __noinline__ void makeStack(const TileJob &j, int sb, const BlockInfo &b,
                                       pft2::TileCoder::Stack &stack) {
    pft2::TileCoder t;
    setupMotionCoder(t, j, sb);
    const auto e = j.entries[sb * 64];
    t.curOrder = e.order;
    t.findMvStack(stack, e.r, e.c, 16, 16, t.blockRefs(b));
    t.setParallelMvCtx(stack);
}

__device__ __forceinline__ float warpMotionBits(const TileJob &j, int sb, const BlockInfo &b,
                                               pft2::InterCdfs *defaults, pft2::TileCoder::Stack &stack) {
    using namespace pft2;
    const int lane = threadIdx.x & 31;
    if (!lane) makeStack(j, sb, b, stack);
    __syncwarp();
    TileCoder t;
    t.fs = &j.fs;
    t.ic = defaults;
    const bool pair = b.ref == 2;
    const int mode = (pair ? NEAREST_NEARESTMV : NEARESTMV) + (lane >> 2);
    const int k = lane & 3;
    float rate = 100.f;
    if (mode <= (pair ? NEW_NEWMV : NEWMV) && k >= t.firstMvIdx(mode) && k <= t.lastMvIdx(stack, mode)) {
        const Mv target[2] = {b.mv, b.mv2};
        Mv pred[2];
        const float bits = t.modeCost(stack, pair, mode, k, target, pred);
        if (bits >= 0.f) rate = bits;
    }
    for (int step = 16; step; step >>= 1)
        rate = fminf(rate, __shfl_down_sync(0xffffffffu, rate, step));
    return rate;
}

__device__ __noinline__ void nearestPair(const TileJob &j, int sb, Mv &past, Mv &future) {
    pft2::TileCoder t;
    setupMotionCoder(t, j, sb);
    const auto e = j.entries[sb * 64];
    t.curOrder = e.order;
    pft2::TileCoder::Stack stack;
    BlockInfo pair{};
    pair.ref = 2;
    t.findMvStack(stack, e.r, e.c, 16, 16, t.blockRefs(pair));
    past = stack.mv[0][0];
    future = stack.mv[0][1];
}

struct ReuseWork {
    pft2::TileCoder::Stack current;
    int16_t tmp[8][(8 + 7) * 64], hp[8][8 * 64];
    uint8_t pred[64 * 64 + 2 * 32 * 32];
    int error[8], accept;
    float bits;
    Mv past, future;
};

__device__ __forceinline__ int pixelOffset(int plane, int luma) {
    return plane ? luma + (plane - 1) * (luma / 4) : 0;
}

__device__ __forceinline__ bool canReuse(const ReusePass &a, int x, int y) {
    const int sb = y * a.j.sbCols + x;
    if (a.j.entryCount[sb] != 1) return false;
    const int pos = 8 * (x + y * a.j.fs.gcols);
    const auto &b = a.grid[pos];
    return b.skip && !b.intra && b.log2 == 6 && !b.part && (!a.intra || !a.intra[pos]);
}

// Each warp predicts one stripe. Pass the full plane block height to
// select the eight-tap filter even on the four-row chroma stripes.
__device__ __forceinline__ void tryReuse(const ReusePass &a, int x, int y, ReuseWork &work) {
    const auto &j = a.j;
    const int sb = y * j.sbCols + x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos = 8 * (x + y * j.fs.gcols);
    const BlockInfo b = a.grid[pos];
    if (!t) nearestPair(j, sb, work.past, work.future);
    if (warp == 1) {
        const float rate = warpMotionBits(j, sb, b, a.defaults, work.current);
        if (!lane) work.bits = rate;
    }
    __syncthreads();
    const Mv past = work.past, future = work.future;
    if (!b.filter && b.ref == 2 && b.mv == past && b.mv2 == future) return;
    const Frame &f = a.f;
    const int luma = f.w * f.h;
    int delta = 0;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int sub = p > 0, w = f.w >> sub, h = f.h >> sub, side = 64 >> sub, rows = 8 >> sub;
        const int x0 = x * side, y0 = y * side + warp * rows;
        const int offset = pixelOffset(p, luma);
        auto *out = work.pred + pixelOffset(p, 4096) + warp * rows * side;
        warpPredictCompound(f.ref[0] + offset, f.ref[1] + offset, w, h, x0, y0, side, rows,
                            past, future, sub, work.tmp[warp], work.hp[warp], out, 0, side);
        for (int k = lane; k < rows * side; k += 32) {
            const int sx = x0 + (k & (side - 1)), sy = y0 + (k >> (6 - sub));
            if (sx >= w || sy >= h) continue;
            const int v = f.src[p][size_t(sy) * f.pitch[p] + sx];
            const int r = v - int(out[k]), s = v - int(a.recon[offset + sy * w + sx]);
            delta += r * r - s * s;
        }
    }
    const int sum = warp_sumi(delta);
    if (!lane) work.error[warp] = sum;
    __syncthreads();
    if (!t) {
        int diff = 0;
        for (int k = 0; k < 8; ++k) diff += work.error[k];
        // Credit the reference and skip syntax conservatively. Limiting
        // the trade protects fine moving edges when lambda is high.
        const float lambda = a.q ? a.q[sb].lambda : a.lambda;
        work.accept = diff < lambda * .45f * (work.bits + 2.f);
    }
    __syncthreads();
    if (!work.accept) return;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int sub = p > 0, w = f.w >> sub, h = f.h >> sub, side = 64 >> sub;
        for (int k = t; k < side * side; k += 256) {
            const int sx = x * side + (k & (side - 1)), sy = y * side + (k >> (6 - sub));
            if (sx < w && sy < h)
                a.recon[pixelOffset(p, luma) + sy * w + sx] = work.pred[pixelOffset(p, 4096) + k];
        }
    }
    BlockInfo next = b;
    next.ref = 2;
    next.mv = past;
    next.mv2 = future;
    next.filter = 0;
    if (t < 64 && x * 8 + (t & 7) < f.w8 && y * 8 + t / 8 < f.h8)
        a.grid[pos + (t >> 3) * j.fs.gcols + (t & 7)] = next;
    // No residual, partition or transform changed. Publish just the
    // predictor-related fields to the following spatial stacks.
    const int r = y * 16 + (t >> 4), c = x * 16 + (t & 15);
    if (r < j.fs.miRows && c < j.fs.miCols) {
        auto &s = j.mi[r * j.fs.miCols + c];
        s.ref[0] = int8_t(j.fs.refName[0]);
        s.ref[1] = int8_t(j.fs.refName[1]);
        s.mv[0] = past;
        s.mv[1] = future;
        s.filter = 0;
    }
}

using Progress = cuda::atomic_ref<int, cuda::thread_scope_device>;

// Rows take a ticket after admission to an SM. Consequently a blocked
// row never depends on a thread block still waiting to be scheduled.
// The preceding row must have finished the above-right superblock.
// The two CTA barriers extend acquire/release to all participating lanes.
__global__ void __launch_bounds__(256) reuseKernel(ReusePass a) {
    __shared__ ReuseWork work;
    __shared__ int row, run;
    const int t = threadIdx.x;
    if (!t) row = atomicAdd(a.progress, 1);
    __syncthreads();
    const int y = row;
    for (int x = 0; x < a.j.sbCols; ++x) {
        if (!t) {
            run = canReuse(a, x, y);
            if (run && y > 0) {
                const int need = min(x + 2, a.j.sbCols);
                Progress above(a.progress[y]);
                while (above.load(cuda::memory_order_acquire) < need) {
#if __CUDA_ARCH__ >= 700
                    __nanosleep(64);
#endif
                }
            }
        }
        __syncthreads();
        if (run) tryReuse(a, x, y, work);
        __syncthreads();
        if (!t) Progress(a.progress[y + 1]).store(x + 1, cuda::memory_order_release);
    }
}

}  // namespace

cudaError_t initReuseFilters() {
    return cudaMemcpyToSymbol(c_filter, pft::Subpel_Filters, sizeof(pft::Subpel_Filters));
}

cudaError_t reuseMotion(const TileJob &j, const Frame &f, pft2::InterCdfs *ic,
                        BlockInfo *grid, const uint32_t *intra, const LocalQuant *q, uint8_t *recon,
                        float lambda, void *scratch, size_t bytes, cudaStream_t stream) {
    const size_t required = (size_t(j.sbRows) + 1) * sizeof(int);
    if (!scratch || bytes < required) return cudaErrorInvalidValue;
    auto *progress = static_cast<int *>(scratch);
    auto status = cudaMemsetAsync(progress, 0, required, stream);
    if (status != cudaSuccess) return status;
    ReusePass a{j, f, ic, grid, intra, q, recon, lambda, progress};
    prepareReuseKernel<<<j.sbCols * j.sbRows, 64, 0, stream>>>(j, intra);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    reuseKernel<<<j.sbRows, 256, 0, stream>>>(a);
    return cudaGetLastError();
}

}  // namespace pf
