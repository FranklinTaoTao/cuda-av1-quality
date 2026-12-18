#pragma once
#include "pframe.h"

namespace pf {
constexpr int kMaxRefs = 3;

struct Cand {
    Mv mvR[kMaxRefs];     // best vector per reference (search)
    float costR[kMaxRefs], bitsR[kMaxRefs];
    Mv mv, mv2;           // chosen prediction
    uint8_t ref;          // 0, 1: single reference; 2: compound
    uint8_t nz;           // coded option has nonzero levels
    uint8_t txSplit;      // luma of the coded option uses four half-size transforms
    uint8_t filter;       // interp_filter: 0 EIGHTTAP, 1 SMOOTH, 2 SHARP
    uint8_t pruned;       // rectangular block of a node whose square evaluation chose skip: not searched
    // split-external evaluation of square blocks (evaluate<.., true> -> evalSplit -> evalFinal)
    float lumaD, lumaBits, dSkipAll;
    uint8_t nzWhole, wholeType;
    float mvBits;         // estimated bits of the chosen vectors
    float costSkip, costCoded;
    float meCost;            // motion-search cost of the chosen prediction (SAD + lambda * bits), for the pre-screen
    uint8_t prePruned;       // pruned by the partition pre-screen (squares)
    uint8_t skipModeTrial;   // mode-refinement trial of skip_mode: EIGHTTAP prediction (no filter search)
    uint8_t trialDepth;      // mode-refinement trial: luma transform depth to keep (0..2), 255 = search
};

struct Frame {
    const uint8_t *src[3];
    int pitch[3];
    const uint8_t *ref[kMaxRefs];
    int w, h, aw, ah;
    const Mv *tmv[kMaxRefs];   // projected motion field of each reference (8x8 cells, w8 per row), or null
    int w8, h8;
};

struct JointSearch {
    Cand *blocks[4];
    int cols[4], counts[4];
    int past, future;
    float lambda, bias;
    const uint8_t *phases[3];
};

// Search only. Exact reconstruction uses AV1's full interpolation filters.
// A midpoint of adjacent quarter-pixel samples approximates the eighth-pixel
// value without storing 64 full-resolution phase planes per reference.
__device__ __forceinline__ int quarterSample(const uint8_t *base, int w, int h, int x, int y, int row, int col) {
    const int phase = ((row & 6) << 1) + ((col & 6) >> 1);
    const int xx = min(max(x + (col >> 3), 0), w - 1);
    const int yy = min(max(y + (row >> 3), 0), h - 1);
    return base[(size_t(phase) * h + yy) * w + xx];
}

__device__ __forceinline__ int phaseSample(const uint8_t *base, int w, int h, int x, int y, int row, int col) {
    const int a = quarterSample(base, w, h, x, y, row, col);
    if (!((row | col) & 1)) return a;
    if (!(row & 1)) return (a + quarterSample(base, w, h, x, y, row, col + 1) + 1) >> 1;
    if (!(col & 1)) return (a + quarterSample(base, w, h, x, y, row + 1, col) + 1) >> 1;
    return (a + quarterSample(base, w, h, x, y, row + 1, col) +
            quarterSample(base, w, h, x, y, row, col + 1) +
            quarterSample(base, w, h, x, y, row + 1, col + 1) + 2) >> 2;
}

cudaError_t refinePrecision(const Frame &f, const JointSearch &search, cudaStream_t stream);
cudaError_t refineCompound(const Frame &f, const JointSearch &search, int mode, cudaStream_t stream);
}  // namespace pf
