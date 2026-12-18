// Exercise the same host/device code that guards the final motion grid.
// No external media or debug-only assertions are needed.
#include "pframe_search.h"
#include "dev_common.cuh"
#include "gpu_coeff_payload.cuh"
#include "pframe_tile.cuh"
#include "pframe_job.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace pf {
namespace {
#include "pframe_mv_guard.cuh"

void requireMotion(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "Motion guard failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK_MOTION(v) requireMotion((v), __LINE__)

// The smallest transforms maximize per-transform overhead. Fill every
// coefficient, including DC, with extreme signed levels to force all BR
// symbols and the longest supported Golomb and sign runs.
void checkRecordCapacity() {
    for (int size = 0; size < 19; ++size) {
        const int adj = AV1G_T(Adjusted_Tx_Size)[size];
        const int area = AV1G_T(Tx_Width)[adj] * AV1G_T(Tx_Height)[adj];
        CHECK_MOTION(area >= 16 && area <= 1024);
        const uint32_t cap = uint32_t(area * 10);
        std::vector<int16_t> levels(area);
        std::vector<pft2::SymRec> records(cap + 1);
        for (int i = 0; i < area; ++i) levels[i] = int16_t(i % 2 ? 32767 : -32768);
        for (int plane = 0; plane < 2; ++plane) {
            uint32_t count = 0;
            int run = 0;
            pft2::CoeffSinkT sink{records.data(), &count, cap, &run};
            sink.sym(0, 0, 2);  // skip
            if (!plane) sink.sym(1, 0, 2);  // transform type
            emitCoeffPayload(sink, levels.data(), area, size, AV1G_DCT_DCT, 0, plane, 0);
            CHECK_MOTION(count <= cap && count >= uint32_t(8 * area));
            CHECK_MOTION(records[cap].kind == 0);
        }
    }
    CHECK_MOTION(pft2::kRecordsPerPixel * 2 >= 3 * 10 && pft2::kBlockRecords >= 192);
    std::puts("Symbol bounds passed at all 19 transform sizes on both plane types");
}

void checkTileStorage() {
    for (const int width : {8, 64, 150, 208, 512, 720, 1024}) {
        for (const int height : {8, 120, 208, 270, 540}) {
            for (int cl = 0; cl <= 5; ++cl) {
                for (int rl = 0; rl <= 5 - cl; ++rl) {
                    TileJob j{};
                    j.sbCols = (width + 15) / 16;
                    j.sbRows = (height + 15) / 16;
                    j.ecCapPerSb = 12288;
                    const int w = (j.sbCols + (1 << cl) - 1) >> cl;
                    const int h = (j.sbRows + (1 << rl) - 1) >> rl;
                    for (int x = 0; x < j.sbCols; x += w) j.colStart[j.tileCols++] = 16 * x;
                    for (int y = 0; y < j.sbRows; y += h) j.rowStart[j.tileRows++] = 16 * y;
                    j.colStart[j.tileCols] = width;
                    j.rowStart[j.tileRows] = height;
                    size_t written = 0;
                    for (int tile = 0; tile < j.tileCols * j.tileRows; ++tile) {
                        const auto region = tileStorage(j, tile);
                        const int x = tile % j.tileCols, y = tile / j.tileCols;
                        const int cols = std::min(w, j.sbCols - x * w), rows = std::min(h, j.sbRows - y * h);
                        CHECK_MOTION(region.offset == written && region.bytes == rows * cols * j.ecCapPerSb);
                        written += region.bytes;
                    }
                    CHECK_MOTION(written == j.sbRows * j.sbCols * j.ecCapPerSb);
                }
            }
        }
    }
    std::puts("Range coder tile storage covers uneven layouts without overlap");
}

void guardCases() {
    constexpr int w = 2312, h = 64, aw = 2368;
    constexpr int cells = (w / 8) * (h / 8), pitch = aw / 8;
    std::vector<pft2::MiInfo> modes((w / 4) * (h / 4));
    std::vector<Mv> temporal(8 * cells);
    std::vector<BlockInfo> grid(pitch * (h / 8));
    std::vector<uint32_t> intra(grid.size());
    std::vector<uint8_t> last(w * h * 3 / 2, 97), recon(last.size());
    std::vector<int16_t> levels(aw * h * 3 / 2, 7);

    pft2::FrameSyntax fs{};
    fs.width = w;
    fs.height = h;
    fs.gcols = pitch;
    fs.miRows = h / 4;
    fs.miCols = w / 4;
    fs.refName[0] = pft2::LAST_FRAME;
    fs.refName[1] = pft2::ALTREF_FRAME;
    fs.refName[2] = pft2::ALTREF2_FRAME;
    pft2::InterCdfs cdf{};
    pft2::TileCoder t{};
    t.fs = &fs;
    t.ic = &cdf;
    t.grid = grid.data();
    t.mi = modes.data();
    t.mf = temporal.data();
    t.rowEnd = fs.miRows;
    t.colEnd = fs.miCols;

    for (int sign : {-1, 1}) {
        for (int delta = 16380; delta <= 16388; ++delta) {
            const int x = sign * 8192, y = x - sign * delta;
            CHECK_MOTION(t.fitsMvDiff({int16_t(x), 0}, {int16_t(y), 0}) == (delta <= 16384));
            CHECK_MOTION(t.fitsMvDiff({0, int16_t(x)}, {0, int16_t(y)}) == (delta <= 16384));
        }
    }
    // The second predictor is too far from the target. The first is legal.
    pft2::TileCoder::Stack s{};
    s.num = 2;
    s.mv[0][0] = {-46, 1962};
    s.mv[1][0] = {962, 7920};
    Mv pred[2], target[2] = {{602, -8496}, {0, 0}};
    for (int hp : {0, 1}) {
        fs.highPrecision = hp;
        CHECK_MOTION(t.modeCost(s, false, pft2::NEWMV, 0, target, pred) >= 0.f);
        CHECK_MOTION(t.modeCost(s, false, pft2::NEWMV, 1, target, pred) < 0.f);
        s.mv[0][1] = {0, 9000};
        target[1] = {0, -8000};
        CHECK_MOTION(t.modeCost(s, true, pft2::NEW_NEWMV, 0, target, pred) < 0.f);
        target[1] = {0, 16};
        CHECK_MOTION(t.modeCost(s, true, pft2::NEW_NEWMV, 0, target, pred) >= 0.f);
    }
    // A small target can still be illegal if every temporal predictor
    // points far in the other direction. Test both pre-reconstruction exits.
    fs.useTmvp = 1;
    for (int i = 0; i < int(temporal.size()); ++i)
        temporal[i] = {0, int16_t(16320 + (i & 31))};
    pft2::BlockEntry e{};
    e.lw = e.lh = 6;
    MotionRepair r{};
    r.grid = grid.data();
    r.f.w = w;
    r.f.h = r.f.ah = h;
    r.f.aw = aw;
    r.f.ref[0] = last.data();
    r.recon = recon.data();
    r.levels = levels.data();
    for (int ref = 0; ref < kMaxRefs + 1; ++ref) {
        BlockInfo &b = grid[0];
        b = {};
        b.log2 = 6;
        b.ref = uint8_t(ref);
        b.mv = b.mv2 = {0, -128};
        CHECK_MOTION(!canSignalMotion(t, e, b));
        r.intra = intra.data();
        repairMotion(t, e, r);
        CHECK_MOTION(intra[0] && !modes[0].isInter && b.mv.col == -128);
        r.intra = nullptr;
        repairMotion(t, e, r);
        CHECK_MOTION(b.skip && !b.intra && b.ref == 0 && b.mv == Mv{} && b.mv2 == Mv{});
        CHECK_MOTION(canSignalMotion(t, e, b));
    }
    size_t dst = 0, coeff = 0;
    for (int p = 0; p < 3; ++p) {
        const int sub = p > 0;
        for (int y = 0; y < (h >> sub); ++y) {
            for (int x = 0; x < (w >> sub); ++x)
                CHECK_MOTION(recon[dst++] == (x < (64 >> sub) ? 97 : 0));
            for (int x = 0; x < (aw >> sub); ++x)
                CHECK_MOTION(levels[coeff++] == (x < (64 >> sub) ? 0 : 7));
        }
    }
    // Inter coding permits a 64x64 block whose centre is in bounds but
    // whose right or bottom edge crosses the frame. Intra is enabled, yet
    // these repairs must clip the copy to every plane's visible extent.
    constexpr int x0 = 35 * 64;
    e.c = x0 / 4;
    for (int edge : {1, 2, 3}) {
        const int width = x0 + (edge & 1 ? 56 : 64);
        const int height = edge & 2 ? 56 : 64;
        fs.width = r.f.w = width;
        fs.height = r.f.h = height;
        t.rowEnd = fs.miRows = height / 4;
        t.colEnd = fs.miCols = width / 4;
        r.intra = intra.data();
        std::fill(intra.begin(), intra.end(), 0);
        std::fill(recon.begin(), recon.end(), 0);
        std::fill(levels.begin(), levels.end(), 7);
        auto &b = grid[x0 / 8];
        b.log2 = 6;
        b.ref = 2;
        b.skip = 0;
        b.mv = b.mv2 = {0, -128};
        repairMotion(t, e, r);
        CHECK_MOTION(!intra[x0 / 8] && b.skip && !b.intra && !b.ref && b.mv == Mv{});
        CHECK_MOTION(modes[e.c].isInter && modes[e.c].ref[0] == pft2::LAST_FRAME);
        dst = coeff = 0;
        for (int p = 0; p < 3; ++p) {
            const int sub = p > 0;
            for (int y = 0; y < (height >> sub); ++y)
                for (int x = 0; x < (width >> sub); ++x)
                    CHECK_MOTION(recon[dst++] == (x < (x0 >> sub) ? 0 : 97));
            for (int y = 0; y < (h >> sub); ++y)
                for (int x = 0; x < (aw >> sub); ++x) {
                    const bool inside = x >= (x0 >> sub) && x < (width >> sub) && y < (height >> sub);
                    CHECK_MOTION(levels[coeff++] == (inside ? 0 : 7));
                }
        }
        while (dst < recon.size()) CHECK_MOTION(recon[dst++] == 0);
    }
    std::puts("Motion range, alternate predictors, projected references and clipped fallback passed");
}
#undef CHECK_MOTION
}  // namespace
}  // namespace pf

void checkMotionGuard() {
    pf::checkRecordCapacity();
    pf::checkTileStorage();
    pf::guardCases();
}
