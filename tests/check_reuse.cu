// Exercise the production prediction and price code in two schedules.
// Include the implementation in this test target only, so the serial path
// never becomes a user-facing encoder option.
#include "pframe_reuse.cu"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace pf {
namespace {

void requireReuse(bool condition, int line) {
    if (!condition) {
        std::fprintf(stderr, "Motion reuse check failed at line %d\n", line);
        std::exit(1);
    }
}

#define CHECK_REUSE(v) requireReuse((v), __LINE__)

void checkCuda(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "Motion reuse check failed: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

struct DeviceMemory {
    std::vector<void *> allocated;

    template<class T>
    T *copy(const std::vector<T> &v) {
        T *p = nullptr;
        const size_t bytes = v.size() * sizeof(T);
        checkCuda(cudaMalloc(&p, bytes));
        allocated.push_back(p);
        checkCuda(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice));
        return p;
    }

    ~DeviceMemory() {
        for (void *p : allocated) checkCuda(cudaFree(p));
    }
};

// No tickets, atomics, cross-block waits or concurrent writes in this
// reference. Whole rows complete in the decoder's raster order.
__global__ void __launch_bounds__(256) rasterKernel(ReusePass a) {
    __shared__ ReuseWork work;
    __shared__ int run;
    for (int y = 0; y < a.j.sbRows; ++y) {
        for (int x = 0; x < a.j.sbCols; ++x) {
            if (!threadIdx.x) run = canReuse(a, x, y);
            __syncthreads();
            if (run) tryReuse(a, x, y, work);
            __syncthreads();
        }
    }
}

void checkSchedule(int w, int h, bool tiles, bool temporal) {
    const int cols = (w + 63) / 64, rows = (h + 63) / 64;
    const int count = cols * rows, pitch = cols * 8;
    const size_t samples = size_t(w) * h * 3 / 2;
    std::vector<uint8_t> src(samples), past(samples), future(samples), recon(samples);
    for (size_t i = 0; i < samples; ++i) {
        src[i] = uint8_t(36 + (i * 11 + i / 19) % 143);
        past[i] = src[i] - 11;
        future[i] = src[i] + 11;
        recon[i] = src[i] + 49;
    }
    std::vector<BlockInfo> grid(pitch * rows * 8);
    std::vector<uint32_t> intra(grid.size()), entries(count, 1);
    std::vector<pft2::BlockEntry> blocks(count * 64);
    std::vector<LocalQuant> quant(count);
    for (int sb = 0; sb < count; ++sb) {
        const int gx = 8 * (sb % cols), gy = 8 * (sb / cols);
        quant[sb].lambda = 260.f + 19.f * sb;
        const bool split = sb % 11 == 4;
        entries[sb] += split;
        if (sb % 7 == 3) intra[gy * pitch + gx] = 1;
        for (int k = 0; k < int(entries[sb]); ++k) {
            auto &e = blocks[sb * 64 + k];
            e.r = int16_t(gy * 2);
            e.c = int16_t(gx * 2 + 8 * k);
            e.lw = split ? 5 : 6;
            e.lh = 6;
            e.order = unsigned(sb * 64 + k);
        }
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                auto &b = grid[(gy + y) * pitch + gx + x];
                b.log2 = 6;
                b.part = split ? 2 : 0;
                b.skip = sb % 9 != 1;
                b.ref = uint8_t(sb % 4);
                b.filter = uint8_t(sb % 3);
                b.mv = {int16_t(2 * (sb % 9 - 4)), int16_t(2 * (sb % 7 + 1))};
                b.mv2 = {int16_t(-b.mv.row), int16_t(-b.mv.col)};
            }
        }
    }
    DeviceMemory mem;
    Frame f{};
    f.w = w; f.h = h; f.w8 = w / 8; f.h8 = h / 8;
    f.aw = cols * 64; f.ah = rows * 64;
    f.src[0] = mem.copy(src);
    f.src[1] = f.src[0] + w * h;
    f.src[2] = f.src[1] + w * h / 4;
    f.pitch[0] = w;
    f.pitch[1] = f.pitch[2] = w / 2;
    f.ref[0] = mem.copy(past);
    f.ref[1] = mem.copy(future);
    TileJob j{};
    j.sbCols = cols; j.sbRows = rows;
    j.fs.width = w; j.fs.height = h;
    j.fs.aw = f.aw; j.fs.ah = f.ah;
    j.fs.gcols = pitch;
    j.fs.miCols = w / 4; j.fs.miRows = h / 4;
    j.fs.skipMode = j.fs.referenceSelect = 1;
    j.fs.refName[0] = pft2::LAST_FRAME;
    j.fs.refName[1] = pft2::ALTREF_FRAME;
    j.fs.refName[2] = pft2::ALTREF2_FRAME;
    j.fs.signBias[pft2::ALTREF_FRAME] = 1;
    j.fs.useTmvp = temporal;
    if (temporal) {
        std::vector<Mv> field(8 * f.w8 * f.h8);
        for (size_t i = 0; i < field.size(); ++i)
            field[i] = {int16_t(2 * (int(i % 7) - 3)), int16_t(2 * (int(i % 11) - 5))};
        j.mf = mem.copy(field);
    }
    j.tileCols = j.tileRows = tiles ? 2 : 1;
    if (tiles) {
        j.colStart[1] = (cols / 2) * 16;
        j.rowStart[1] = (rows / 2) * 16;
    }
    j.colStart[j.tileCols] = j.fs.miCols;
    j.rowStart[j.tileRows] = j.fs.miRows;
    j.mi = mem.copy(std::vector<pft2::MiInfo>(j.fs.miCols * j.fs.miRows));
    j.entries = mem.copy(blocks);
    j.entryCount = mem.copy(entries);
    auto *decisions = mem.copy(grid);
    j.grid = decisions;
    auto *selection = mem.copy(intra);
    auto *dst = mem.copy(recon);
    auto *weights = mem.copy(quant);
    // Constant synthetic symbol prices exercise every legal rate lookup.
    auto *cdf = mem.copy(std::vector<pft2::InterCdfs>(1));
    auto *scratch = mem.copy(std::vector<int>(rows + 1));
    const size_t bytes = sizeof(int) * (rows + 1);
    CHECK_REUSE(reuseMotion(j, f, cdf, decisions, selection, weights, dst, 1.f,
                            scratch, bytes - 1, nullptr) == cudaErrorInvalidValue);
    std::vector<BlockInfo> reference(grid.size()), current(grid.size());
    std::vector<uint8_t> expected(samples), output(samples);
    for (int pass = 0; pass < 4; ++pass) {
        checkCuda(cudaMemcpy(decisions, grid.data(), grid.size() * sizeof(BlockInfo), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(dst, recon.data(), samples, cudaMemcpyHostToDevice));
        if (pass == 0) {
            prepareReuseKernel<<<count, 64>>>(j, selection);
            checkCuda(cudaGetLastError());
            rasterKernel<<<1, 256>>>(ReusePass{j, f, cdf, decisions, selection, weights, dst, 1.f, scratch});
            checkCuda(cudaGetLastError());
        } else {
            checkCuda(reuseMotion(j, f, cdf, decisions, selection, weights, dst, 1.f, scratch, bytes, nullptr));
        }
        checkCuda(cudaMemcpy(current.data(), decisions, grid.size() * sizeof(BlockInfo), cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(output.data(), dst, samples, cudaMemcpyDeviceToHost));
        if (pass == 0) {
            reference = current;
            expected = output;
            CHECK_REUSE(output != recon);
            if (!temporal) {
                CHECK_REUSE(current[0].ref == 2 && current[0].mv == Mv{} && current[0].mv2 == Mv{});
                for (int p = 0; p < 3; ++p) {
                    const int sub = p > 0;
                    const int offset = p ? w * h + (p - 1) * w * h / 4 : 0;
                    for (int y = 0; y < (64 >> sub); ++y)
                        for (int x = 0; x < (64 >> sub); ++x) {
                            const int i = offset + y * (w >> sub) + x;
                            CHECK_REUSE(output[i] == src[i]);
                        }
                }
            }
            CHECK_REUSE(output[64] == recon[64]); // second block has a residual
            continue;
        }
        CHECK_REUSE(output == expected);
        for (size_t i = 0; i < grid.size(); ++i) {
            const auto &r = reference[i], &b = current[i];
            CHECK_REUSE(r.ref == b.ref && r.filter == b.filter && r.mv == b.mv && r.mv2 == b.mv2);
        }
    }
    std::printf("Motion reuse %dx%d, %dx%d tiles, temporal %d passed\n",
                w, h, j.tileCols, j.tileRows, int(temporal));
}
#undef CHECK_REUSE
}  // namespace
}  // namespace pf

void checkMotionReuse() {
    pf::checkCuda(pf::initReuseFilters());
    pf::checkSchedule(256, 192, false, false);
    pf::checkSchedule(504, 304, true, false);
    pf::checkSchedule(752, 504, true, true);
}
