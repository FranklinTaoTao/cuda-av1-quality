#pragma once
#include "pframe_search.h"

namespace pf {

// Device metadata for a 64x64 luma superblock. Statistics become read-only
// after the map is produced. Each block and its trials use the same Q.
struct LocalQuant {
    float error, texture, lambda;
    int qindex;
};

struct QuantPlan {
    int base;
    float error, texture;
    const float *importance;  // non-null on pictures with a temporal allocation map
    int layer;
    bool signalQ;
    bool coarseGroup = false;
    float lambda[13];    // -24..+24, in steps of four
    float *colorTable = nullptr;   // 256 temporary scores for a reference picture
    float colorStrength = 0.f;
};

cudaError_t makeQuantMap(const Frame &f, const Cand *cand16, int stride, LocalQuant *map,
                         const QuantPlan &plan, cudaStream_t stream);
cudaError_t writeQuantDeltas(BlockInfo *grid, int pitch, int rows, const LocalQuant *map,
                            int base, int logCols, int logRows, cudaStream_t stream);

}  // namespace pf
