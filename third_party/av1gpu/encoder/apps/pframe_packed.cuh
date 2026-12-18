#pragma once
#include "pframe_search.h"

namespace pf {
namespace packed {

// Callers may supply a pitched or unaligned crop of the original frame.
__device__ __forceinline__ uint32_t sourceWord(const uint8_t *p) {
    if (!(reinterpret_cast<uintptr_t>(p) & 3)) return *reinterpret_cast<const uint32_t *>(p);
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Phase planes have a pitch divisible by 8. Load four adjacent
// samples in little-endian order, replicating the frame border as needed.
__device__ __forceinline__ uint32_t fourSamples(const uint8_t *image, int width, int height, int x, int y) {
    const auto *row = image + size_t(min(max(y, 0), height - 1)) * width;
    if (unsigned(x) <= unsigned(width - 4)) {
        const uint32_t *words = reinterpret_cast<const uint32_t *>(row) + (x >> 2);
        // At an aligned right edge, there is no following word.
        if (!(x & 3)) return words[0];
        return __funnelshift_r(words[0], words[1], (x & 3) * 8);
    }
    uint32_t samples = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        samples |= uint32_t(row[min(max(x + j, 0), width - 1)]) << (8 * j);
    return samples;
}

// Four lanes cover a 4x4 Hadamard. Pair columns 0 and 2 as a + b * 65536
// and likewise columns 1 and 3. The butterflies sum at most 16 residuals,
// so both signed fields stay within +/-4080. Rounding the upper half on
// extraction accounts for the sign of the lower half.
__device__ __forceinline__ int2 hadamardRow(uint32_t src, uint32_t pred, int row) {
    const int a = int(src & 0x00ff00ffu) - int(pred & 0x00ff00ffu);
    const int b = int((src >> 8) & 0x00ff00ffu) - int((pred >> 8) & 0x00ff00ffu);
    int p = a + b, q = a - b;
#pragma unroll
    for (int k = 1; k < 4; k <<= 1) {
        const int x = __shfl_xor_sync(0xffffffffu, p, k);
        const int y = __shfl_xor_sync(0xffffffffu, q, k);
        p = x + ((row & k) ? -p : p);
        q = y + ((row & k) ? -q : q);
    }
    return make_int2(p, q);
}

__device__ __forceinline__ uint32_t quarterWord(const uint8_t *planes, int w, int h, int x, int y, int row, int col) {
    const int phase = ((row & 6) << 1) + ((col & 6) >> 1);
    return fourSamples(planes + size_t(phase) * w * h, w, h, x + (col >> 3), y + (row >> 3));
}

// Round a sum of four unsigned bytes exactly once. The sum of the low
// two-bit fields is at most 12 per byte, so no carry crosses a byte.
__device__ __forceinline__ uint32_t average4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    constexpr uint32_t mask = 0x03030303u;
    const uint32_t low = (a & mask) + (b & mask) + (c & mask) + (d & mask) + 0x02020202u;
    const uint32_t high = ((a & ~mask) >> 2) + ((b & ~mask) >> 2) + ((c & ~mask) >> 2) + ((d & ~mask) >> 2);
    return high + ((low >> 2) & 0x3f3f3f3fu);
}

__device__ __forceinline__ uint32_t phaseWord(const uint8_t *planes, int w, int h, int x, int y, Mv mv) {
    auto load = [&](int r, int c) { return quarterWord(planes, w, h, x, y, mv.row + r, mv.col + c); };
    const uint32_t a = load(0, 0);
    if (!((mv.row | mv.col) & 1)) return a;
    if (!(mv.row & 1)) return __vavgu4(a, load(0, 1));
    if (!(mv.col & 1)) return __vavgu4(a, load(1, 0));
    return average4(a, load(0, 1), load(1, 0), load(1, 1));
}

}  // namespace packed
}  // namespace pf
