#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace pf {

// A coarse 8x8 luma sketch is enough to distinguish predictable camera motion
// from changes within the picture. No decisions here enter the AV1 bitstream.
struct Activity {
    double change = 0;       // 8x8 mean difference without alignment
    double residual = 0;     // mean difference after local alignment
    double busy = 0;         // fraction of 64x64 regions with appreciable residual
    double detail = 0;       // mean absolute horizontal luma difference
};

class Lookahead {
public:
    Lookahead() = default;
    Lookahead(const Lookahead &) = delete;
    Lookahead &operator=(const Lookahead &) = delete;
    ~Lookahead();

    cudaError_t measure(const uint8_t *src, const uint8_t *future, int w, int h, int pitch,
                        cudaStream_t stream, Activity &out);

private:
    unsigned *totals_ = nullptr;
    uint8_t *means_ = nullptr;
    size_t cells_ = 0;
};

}  // namespace pf
