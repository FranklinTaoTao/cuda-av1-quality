#pragma once
#include "pframe_quant.h"
#include "pframe_tile.cuh"

namespace pf {

// The coding-order block list and its mode-info grid are shared by
// entropy coding, motion refinement and the final implicit-motion pass.
struct TileJob {
    pft2::FrameSyntax fs;
    const BlockInfo *grid;
    const pf::Mv *mf;
    const int16_t *levels;
    pft2::MiInfo *mi;
    pft2::EntropyState *frameInit;       // default CDFs: symbol cdf ids and mode-choice costs
    pft2::EntropyState *coderInit;       // CDFs the range coder starts from (primary slot or defaults)
    uint32_t *packOff, *tileCount;       // records-only mode: per-block destination, per-tile record counts
    pft2::SymRec *packed;
    pft2::EntropyState *save;            // receives the frame-end CDFs of tile contextTile, or null
    int contextTile;
    int tileCols, tileRows;
    int colStart[65], rowStart[65];
    int sbCols, sbRows;
    uint8_t *ctxLevel[3], *ctxDc[3];
    int ctxStride[3];
    uint32_t *sbCount, *sbOffset;   // per block-list slot (superblock * 64 + index): record count and offset
    pft2::BlockEntry *entries;      // 64 per superblock
    uint32_t *entryCount;           // per superblock
    pft2::SymRec *recs;
    uint32_t recCap;
    int *error;
    uint16_t *ecBuf;
    size_t ecCapPerSb;
    uint8_t *out;
    int *sizes;
};

// A short final row or column makes equal shares too small for interior
// tiles. Assign contiguous regions in tile order by covered superblocks.
struct TileStorage {
    size_t offset, bytes;
};

__device__ __host__ inline TileStorage tileStorage(const TileJob &j, int tile) {
    const int row = tile / j.tileCols, col = tile % j.tileCols;
    const int x = j.colStart[col] / 16, y = j.rowStart[row] / 16;
    const int width = (j.colStart[col + 1] + 15) / 16 - x;
    const int height = (j.rowStart[row + 1] + 15) / 16 - y;
    const size_t first = size_t(y) * j.sbCols + size_t(height) * x;
    return {first * j.ecCapPerSb, size_t(width) * height * j.ecCapPerSb};
}

__device__ __host__ inline void tileOfSb(const TileJob &j, int miRow, int miCol, int &tr, int &tc) {
    tc = 0;
    while (tc + 1 < j.tileCols && j.colStart[tc + 1] <= miCol) ++tc;
    tr = 0;
    while (tr + 1 < j.tileRows && j.rowStart[tr + 1] <= miRow) ++tr;
}

__device__ __host__ inline void setupMotionCoder(pft2::TileCoder &t, const TileJob &j, int sb) {
    const int miRow = (sb / j.sbCols) * 16, miCol = (sb % j.sbCols) * 16;
    int tr, tc;
    tileOfSb(j, miRow, miCol, tr, tc);
    t.fs = &j.fs;
    t.grid = j.grid;
    t.mf = j.mf;
    t.mi = j.mi;
    t.rowStart = j.rowStart[tr]; t.rowEnd = j.rowStart[tr + 1];
    t.colStart = j.colStart[tc]; t.colEnd = j.colStart[tc + 1];
}

cudaError_t initReuseFilters();
cudaError_t reuseMotion(const TileJob &j, const Frame &f, pft2::InterCdfs *ic,
                        BlockInfo *grid, const uint32_t *intra, const LocalQuant *q, uint8_t *recon,
                        float lambda, void *scratch, size_t bytes, cudaStream_t stream);

}  // namespace pf
