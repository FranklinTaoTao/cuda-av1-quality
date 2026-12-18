#pragma once
#include "pframe_quant.h"

namespace pf {

// One final transform search on the chosen inter prediction. The commit
// step saves predictors separately because rejected vector trials reuse
// the original per-shape buffers. No temporaries survive the filter stage.
struct ResidualPass {
    Frame f;
    const LocalQuant *quant;
    const uint8_t *pred;
    uint8_t *recon;
    int16_t *levels;
    BlockInfo *grid;
    const uint32_t *intra;
    int qindex, qctx, uvAcDelta;
    float lambda, scale;
    bool reduced;
};

cudaError_t polishResidual(const ResidualPass &pass, cudaStream_t stream);

}  // namespace pf
