#pragma once
#include "pframe.h"

namespace pf {

constexpr int kTfMax = 16;
struct TfArgs {
    const uint8_t *center[3];
    const uint8_t *nb[kTfMax][3];
    const Mv *coarse[kTfMax];
    int count, w, h, aw, ccols, crows;
    const unsigned long long *noise;   // luma noise estimate: sum of |Laplacian| over flat pixels, pixel count
    float qDecay, strength;
    TemporalConfig config;
    float *filtered;   // unrounded luma at pitch w, or null
    uint8_t *out[3];
};

cudaError_t initTemporalFilter();
cudaError_t runTemporalFilter(const TfArgs &args, cudaStream_t stream);

}  // namespace pf
