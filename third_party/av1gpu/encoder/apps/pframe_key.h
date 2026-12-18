#pragma once

#include "pframe_dependency.h"

#include <vector>

namespace pf {

// Compare the upcoming pictures with a key at the root of a reversed
// reference pyramid, so both the key and the other anchors can use the
// same temporal dependency model.
class KeyAllocation {
public:
    KeyAllocation() = default;
    KeyAllocation(const KeyAllocation &) = delete;
    KeyAllocation &operator=(const KeyAllocation &) = delete;
    ~KeyAllocation();

    cudaError_t plan(DependencyMap &dependency, const uint8_t *const *pictures, int n, int w, int h, int pitch,
                     int qindex, cudaStream_t stream, std::vector<uint8_t> &q);
private:
    float *scores_ = nullptr;
    size_t count_ = 0;
};

}  // namespace pf
