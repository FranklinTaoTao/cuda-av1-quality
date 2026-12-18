// CUDA-resident temporal motion fields, AV1 sections 7.19 and 7.9.
#pragma once

#include "pframe.h"

namespace pf {

class DeviceMotion {
public:
    DeviceMotion() = default;
    DeviceMotion(const DeviceMotion &) = delete;
    DeviceMotion &operator=(const DeviceMotion &) = delete;
    ~DeviceMotion();
    void reset();
    cudaError_t project(const MotionPlan &plan, int cols, int rows, unsigned usedMask,
                        Mv *out, cudaStream_t stream);
    cudaError_t store(const MotionPlan &plan, const int names[3], const BlockInfo *grid,
                      int pitch, cudaStream_t stream);

private:
    struct Slot {
        bool inter = false;
        int savedHint[8] = {};
    } slots_[8];
    struct Cell *cells_ = nullptr;
    unsigned *winner_ = nullptr;
    int cols_ = 0, rows_ = 0;
};

}  // namespace pf
