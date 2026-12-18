#pragma once
#include "pframe_quant.h"

namespace pf {

// The expensive search runs only in Quality. Derive rates from a snapshot
// of neighbours so CTA scheduling cannot affect the result.
struct RdSearch {
    int refs;
    bool skipMode;
    float lambda, mvWeight, modeBase;
    const LocalQuant *quant;
    const BlockInfo *grid;
    int gridCols;
    Cand *cand[14];
    int cols[14], rows[14];
    const uint8_t *phases[3];
    int past, future;
    Cand *scratch;
};

cudaError_t searchMotion(const Frame &f, const RdSearch &rd, const Settings &st, cudaStream_t stream);
cudaError_t pricePartition(const Frame &f, const RdSearch &rd, const Settings &st, cudaStream_t stream);

}  // namespace pf
