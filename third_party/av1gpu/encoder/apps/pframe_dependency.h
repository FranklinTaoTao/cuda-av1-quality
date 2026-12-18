#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace pf {

// Compact reverse prediction graph for one mini-GOP and optionally a
// following one. The source pictures stay in the existing upload ring.
class DependencyMap {
public:
    DependencyMap() = default;
    ~DependencyMap();
    DependencyMap(const DependencyMap &) = delete;
    DependencyMap &operator=(const DependencyMap &) = delete;

    // src[0] is the preceding displayed anchor. src[1..n] are the
    // pictures to encode and src[n+1..last] are extra lookahead. first
    // identifies src[1] in display order; zero disables lookahead reuse.
    cudaError_t analyze(const uint8_t *const *src, int n, int last, int width,
                        int height, int pitch, cudaStream_t stream, uint64_t first = 0);
    void reset() { count_ = 0; }
    // One score per 64x64 superblock in raster order.
    const float *at(int input) const {
        return input >= 0 && input < count_ ? map_ + size_t(input) * stride_ : nullptr;
    }

private:
    uint8_t *half_ = nullptr;
    unsigned long long *flow_ = nullptr;
    float *map_ = nullptr;
    size_t bytes_ = 0;
    int stride_ = 0, count_ = 0;
    struct Window {
        uint64_t next = 0;
        int n = 0, width = 0, height = 0, pitch = 0;
        cudaStream_t stream = nullptr;
        const uint8_t *frames[33]{};
    } previous_;
};

}  // namespace pf
