#pragma once
#include "pframe.h"

namespace pf {

struct LrArgs {
    const uint8_t *dbk, *cdef;   // luma planes (w x h, pitch w)
    const uint8_t *src;
    int srcPitch;
    int w, h, unitRows, unitCols, unit;
    float *coef;                 // per unit: [pass][3] filter taps / 128 (pass 0 vertical, 1 horizontal)
    int8_t *q;                   // per unit: quantized taps [2][3]
    unsigned long long *sse;     // per unit: [0] unfiltered, [1] filtered
    uint8_t *out;                // filtered luma
};

cudaError_t restoreLuma(LrArgs a, float cost, BlockInfo *grid, int gcols, uint8_t *dst, int *used, cudaStream_t stream);

}  // namespace pf
