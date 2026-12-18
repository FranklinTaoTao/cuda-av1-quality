#pragma once
#include "pframe.h"

// Inter prediction shared by block search and final motion reuse.
// Each CUDA translation unit uploads the same normative filter table.
namespace pf {
namespace {

__constant__ int16_t c_filter[6][16][8];

__device__ __forceinline__ int round2(int x, int n) { return (x + (1 << (n - 1))) >> n; }

// Four bytes at any address (two aligned loads and a funnel shift; may read up to 3 bytes past a + 3: the phase planes
// carry 16 bytes of padding).
__device__ __forceinline__ uint32_t ldu32(const uint8_t *a) {
    const uintptr_t ad = reinterpret_cast<uintptr_t>(a);
    const uint32_t *b = reinterpret_cast<const uint32_t *>(ad & ~uintptr_t(3));
    return __funnelshift_r(__ldg(b), __ldg(b + 1), unsigned(ad & 3) * 8);
}
// Horizontal eight-tap pass of an inter prediction (rows iy - 3 .. iy + h + 3, Round2(sum, 3) into tmp, row stride w).
// Blocks whose taps stay inside the plane (with 12 samples of margin on the right for the word loads) take four outputs
// per lane step from three word loads; others clamp every tap.
__device__ __forceinline__ void interpH(const uint8_t *ref, int pw, int ph, int ix, int iy, int w, int lw, int h,
                                        const int16_t *filt, int16_t *tmp) {
    const int lane = threadIdx.x & 31, ih = h + 7;
    int f[8];
#pragma unroll
    for (int t = 0; t < 8; t++) f[t] = filt[t];
    if (ix >= 3 && ix + w + 12 <= pw && iy >= 3 && iy + h + 4 <= ph) {
        const int lq = lw - 2, qw = 1 << lq;
        for (int u = lane; u < ih << lq; u += 32) {
            const int r = u >> lq, c = (u & (qw - 1)) << 2;
            const uint8_t *sp = ref + (iy + r - 3) * pw + ix + c - 3;
            const uint32_t w0 = ldu32(sp), w1 = ldu32(sp + 4), w2 = ldu32(sp + 8);
            int b[11];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                b[k] = (w0 >> (8 * k)) & 255;
                b[4 + k] = (w1 >> (8 * k)) & 255;
                if (k < 3) b[8 + k] = (w2 >> (8 * k)) & 255;
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                int sum = 0;
#pragma unroll
                for (int t = 0; t < 8; t++) sum += f[t] * b[k + t];
                tmp[r * w + c + k] = (int16_t)round2(sum, 3);
            }
        }
    } else {
        const int lastX = pw - 1, lastY = ph - 1;
        for (int i = lane; i < ih * w; i += 32) {
            const int r = i >> lw, c = i & (w - 1);
            const uint8_t *row = ref + min(max(iy + r - 3, 0), lastY) * pw;
            int sum = 0;
#pragma unroll
            for (int t = 0; t < 8; t++) sum += f[t] * row[min(max(ix + c + t - 3, 0), lastX)];
            tmp[i] = (int16_t)round2(sum, 3);
        }
    }
    __syncwarp();
}
// Vertical eight-tap pass: four output rows per lane step from eleven intermediate rows; emit(i, sum) per output.
template <class Emit>
__device__ __forceinline__ void interpV(const int16_t *tmp, int w, int lw, int h, const int16_t *filt, Emit emit) {
    const int lane = threadIdx.x & 31;
    int f[8];
#pragma unroll
    for (int t = 0; t < 8; t++) f[t] = filt[t];
    for (int u = lane; u < (w * h) >> 2; u += 32) {
        const int c = u & (w - 1), r0 = (u >> lw) << 2;
        int v[11];
#pragma unroll
        for (int k = 0; k < 11; k++) v[k] = tmp[(r0 + k) * w + c];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int sum = 0;
#pragma unroll
            for (int t = 0; t < 8; t++) sum += f[t] * v[k + t];
            emit((r0 + k) * w + c, sum);
        }
    }
    __syncwarp();
}
// Out-of-line copies for the 64-wide evaluations (inlined there they push the kernels past 255 registers).
__device__ __noinline__ void interpHCall(const uint8_t *ref, int pw, int ph, int ix, int iy, int w, int lw, int h,
                                         const int16_t *filt, int16_t *tmp) {
    interpH(ref, pw, ph, ix, iy, w, lw, h, filt, tmp);
}
template <class Emit>
__device__ __noinline__ void interpVCall(const int16_t *tmp, int w, int lw, int h, const int16_t *filt, Emit emit) {
    interpV(tmp, w, lw, h, filt, emit);
}
template <bool outOfLine>
__device__ __forceinline__ void interpHSel(const uint8_t *ref, int pw, int ph, int ix, int iy, int w, int lw, int h,
                                           const int16_t *filt, int16_t *tmp) {
    if constexpr (outOfLine) interpHCall(ref, pw, ph, ix, iy, w, lw, h, filt, tmp);
    else interpH(ref, pw, ph, ix, iy, w, lw, h, filt, tmp);
}
template <bool outOfLine, class Emit>
__device__ __forceinline__ void interpVSel(const int16_t *tmp, int w, int lw, int h, const int16_t *filt, Emit emit) {
    if constexpr (outOfLine) interpVCall(tmp, w, lw, h, filt, emit);
    else interpV(tmp, w, lw, h, filt, emit);
}

// ------------------------------------------------------------------------------------------------
// Exact AV1 single-reference inter prediction (spec 7.11.3.3 / 7.11.3.4, unscaled reference, regular
// eight-tap filter; blocks of width or height 4 use the four-tap variant). One warp predicts a w x h block.
// tmp holds (h + 7) * w intermediate values.
// Subpel_Filters row of interp_filter f (0 EIGHTTAP, 1 SMOOTH, 2 SHARP) for a block side of n samples: sides of 4 use
// the four-tap rows (4: regular and sharp, 5: smooth), spec 7.11.3.4.
__device__ __forceinline__ int filterRow(int f, int n) { return n <= 4 ? (f == 1 ? 5 : 4) : f; }
template <bool outOfLine = false>
__device__ void warpPredict(const uint8_t *ref, int pw, int ph, int x0, int y0, int w, int h, Mv mv, int sub,
                            int16_t *tmp, uint8_t *out, int filt = 0, int hf = -1) {
    const int lane = threadIdx.x & 31;
    const int lw = 31 - __clz(w);   // block widths are powers of two
    const int X = (x0 << 4) + ((2 * mv.col) >> sub);
    const int Y = (y0 << 4) + ((2 * mv.row) >> sub);
    const int ix = X >> 4, fx = X & 15, iy = Y >> 4, fy = Y & 15;
    const int fh = filterRow(filt, w), fv = filterRow(filt, hf < 0 ? h : hf);   // hf: height of the whole block (stripes)
    const int lastX = pw - 1, lastY = ph - 1;
    if (!fx && !fy) {
        for (int i = lane; i < w * h; i += 32) {
            const int r = i >> lw, c = i & (w - 1);
            out[i] = ref[min(max(iy + r, 0), lastY) * pw + min(max(ix + c, 0), lastX)];
        }
        __syncwarp();
        return;
    }
    interpHSel<outOfLine>(ref, pw, ph, ix, iy, w, lw, h, c_filter[fh][fx], tmp);
    interpVSel<outOfLine>(tmp, w, lw, h, c_filter[fv][fy], [&](int i, int sum) { out[i] = (uint8_t)min(max(round2(sum, 11), 0), 255); });
}

// Exact AV1 compound-average prediction (spec 7.11.3.1 with InterRound1 = 7 and InterPostRound = 4):
// Clip1(Round2(p0 + p1, 5)). hp holds w * h int16 values.
template <bool outOfLine = false>
__device__ void warpPredictCompound(const uint8_t *ref0, const uint8_t *ref1, int pw, int ph, int x0, int y0, int w,
                                    int h, Mv mv0, Mv mv1, int sub, int16_t *tmp, int16_t *hp, uint8_t *out, int filt = 0,
                                    int hf = -1) {
    const int lw = 31 - __clz(w);   // block widths are powers of two
    const int fh = filterRow(filt, w), fv = filterRow(filt, hf < 0 ? h : hf);
    for (int k = 0; k < 2; k++) {
        const uint8_t *ref = k ? ref1 : ref0;
        const Mv mv = k ? mv1 : mv0;
        const int X = (x0 << 4) + ((2 * mv.col) >> sub);
        const int Y = (y0 << 4) + ((2 * mv.row) >> sub);
        const int ix = X >> 4, fx = X & 15, iy = Y >> 4, fy = Y & 15;
        interpHSel<outOfLine>(ref, pw, ph, ix, iy, w, lw, h, c_filter[fh][fx], tmp);
        if (!k) interpVSel<outOfLine>(tmp, w, lw, h, c_filter[fv][fy], [&](int i, int sum) { hp[i] = (int16_t)round2(sum, 7); });
        else interpVSel<outOfLine>(tmp, w, lw, h, c_filter[fv][fy], [&](int i, int sum) {
            out[i] = (uint8_t)min(max(round2(hp[i] + round2(sum, 7), 5), 0), 255);
        });
    }
}


}  // namespace
}  // namespace pf
