#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace pf {

// Motion-compensated scene statistics for the average-rate controller.
// This pass uses original luma only. Its vectors never enter the bitstream.
struct ForecastSample {
    double detail = 0, residual = 0, coarse = 0;
    double motion = 0, rms = 0, texture = 0, change = 0;
};

class Forecast {
public:
    Forecast() = default;
    Forecast(const Forecast &) = delete;
    Forecast &operator=(const Forecast &) = delete;
    ~Forecast();

    cudaError_t measure(const uint8_t *earlier, const uint8_t *later, int w, int h,
                        cudaStream_t stream, ForecastSample &out);
private:
    uint8_t *data_ = nullptr;
    unsigned long long *sums_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace pf
