#include "pframe_temporal.h"
#include "inter_tables.h"

namespace pf {
namespace {

__constant__ int16_t tfFilter[2][16][8];

// Temporal filter (ALTREF source denoising). One CTA per 16x16 luma block: for every neighbour frame, a full-pel search
// of +-kTfRange around the coarse vector refined to quarter-pel (8-tap regular filter; integer alignment blurs fine
// texture), then the motion-compensated samples are blended with non-local-means weights
// as in libaom: exp(-(5 * window error + block error) / 120 / decay), the window error being the mean squared
// difference over the 5x5 window of the pixel (inside the block), decay = (0.5 + ln(2 sigma + 5)) * q decay * strength
// with sigma the estimated noise of the centre frame and the q decay from the inter-frame quantizer.
constexpr int kTfRange = 6, kTfPad = 4, kTfWin = 16 + 2 * (kTfRange + kTfPad);
__device__ __forceinline__ unsigned warpMin(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, value);
#else
    for (int i = 16; i; i >>= 1)
        value = min(value, __shfl_xor_sync(0xffffffffu, value, i));
    return value;
#endif
}

__device__ __forceinline__ int warpSum(int value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, value);
#else
    for (int i = 16; i; i >>= 1) value += __shfl_xor_sync(0xffffffffu, value, i);
    return value;
#endif
}

// For predictable scenes the central picture can be reused many times.
// Avoid repeatedly paying for noise specific to that one observation.
struct SteadyFilter {
    float centerWeight = 1.f;
    float noiseFloor = 0.f;
    float low = 0.f, band = 0.f, edge = 1.f, fine = 0.f;
};

__global__ void __launch_bounds__(256) temporalFilterKernel(TfArgs a, SteadyFilter steady, float amount,
                                                           bool preserveColor, int phase) {
    __shared__ __align__(16) uint8_t cur[256];
    __shared__ __align__(16) uint8_t win[kTfWin * kTfWin];
    __shared__ int hsumS[3][24][16];   // horizontal pass of the three column phases of a quarter-pel step
    __shared__ unsigned bestWarp[8];
    __shared__ int d2[256];
    __shared__ float cw[2][64], cacc[2][64];
    __shared__ int ccen[2][64], cpred[2][64], cd2[2][64];
    __shared__ int bestOff, bestSub;
    __shared__ float blockMse;
    __shared__ int subSad[8][9];
    __shared__ int warpE[8];
    const int t = threadIdx.x;
    // An unsplit pass (phase -1) includes all taps and the full center.
    const int shift = phase == 1 ? 8 : 0;
    const int bx = int(blockIdx.x) * 16 - shift, by = int(blockIdx.y) * 16 - shift;
    const int px = bx + (t & 15), py = by + (t >> 4);
    const int cx = min(max(0, px), a.w - 1), cy = min(max(0, py), a.h - 1);
    cur[t] = a.center[0][cy * a.aw + cx];
    const float prior = phase < 0 ? 1.f : 0.5f;
    float wsum = steady.centerWeight * prior, acc = cur[t] * wsum;
    const int caw = a.aw / 2, cw2 = a.w / 2, ch2 = a.h / 2;
    if (t < 64) {
        const int ux = min(max(0, bx / 2 + (t & 7)), cw2 - 1);
        const int uy = min(max(0, by / 2 + (t >> 3)), ch2 - 1);
        for (int p = 0; p < 2; p++) {
            cw[p][t] = prior;
            ccen[p][t] = a.center[1 + p][uy * caw + ux];
            cacc[p][t] = prior * ccen[p][t];
        }
    }
    float decay, floor;
    {
        const double sum = (double)a.noise[0], cnt = (double)a.noise[1];
        const float sigma = cnt >= 16 ? (float)(sum / (6.0 * cnt) * 1.25331413731550025) : 0.f;   // sqrt(pi / 2)
        decay = (0.5f + logf(2.f * sigma + 5.f)) * a.qDecay * a.strength;
        // Independent noise contributes 2*sigma^2 to a squared difference.
        // Each pixel's likelihood combines five local terms and one block term.
        floor = steady.noiseFloor * 12.f * sigma * sigma;
    }
    const float inv = 1.f / (120.f * decay);
    __syncthreads();
    const int side = 2 * kTfRange + 1;
    for (int j = max(0, phase); j < a.count; j += phase < 0 ? 1 : 2) {
        const Mv cm = a.coarse[j][min((by + 8) / 32, a.crows - 1) * a.ccols + min((bx + 8) / 32, a.ccols - 1)];
        const int mx = cm.col >> 3, my = cm.row >> 3;
        const uint8_t *ny = a.nb[j][0];
        for (int i = t; i < kTfWin * kTfWin; i += 256) {
            const int r = i / kTfWin, c = i % kTfWin;
            const int x = min(max(bx + mx - kTfRange - kTfPad + c, 0), a.w - 1);
            const int y = min(max(by + my - kTfRange - kTfPad + r, 0), a.h - 1);
            win[i] = ny[y * a.aw + x];
        }
        __syncthreads();
        static_assert(kTfWin % 4 == 0, "word rows");
        static_assert(side * side <= 256, "rank fits in eight bits");
        unsigned rank = 0xffffffffu;
        if (t < side * side) {   // four samples per step: aligned words of the window, funnel-shifted to the offset
            const int oy = t / side, ox = t % side;
            const int c0 = kTfPad + ox, sh = (c0 & 3) * 8;
            const uint32_t *cw32 = reinterpret_cast<const uint32_t *>(cur);
            int s = 0;
            for (int r = 0; r < 16; r++) {
                const uint32_t *wr = reinterpret_cast<const uint32_t *>(win + (kTfPad + oy + r) * kTfWin) + (c0 >> 2);
                uint32_t w0 = wr[0];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t w1 = wr[k + 1];
                    s = __vsadu4(cw32[r * 4 + k], __funnelshift_r(w0, w1, sh)) + s;
                    w0 = w1;
                }
            }
            // Lexicographic minimum of SAD (<= 65280), distance from
            // centre in scan order, then the original raster position.
            rank = (unsigned(s) << 16) | (unsigned(abs(t - side * side / 2)) << 8) | unsigned(t);
        }
        const unsigned local = warpMin(rank);
        if (!(t & 31)) bestWarp[t >> 5] = local;
        __syncthreads();
        if (t < 32) {
            const unsigned winner = warpMin(t < 8 ? bestWarp[t] : 0xffffffffu);
            if (!t) bestOff = int(winner & 255);
        }
        __syncthreads();
        const int oy = bestOff / side, ox = bestOff % side;
        // quarter-pel refinement: half-pel ring, then quarter-pel ring around the best (1/16 units)
        const int r0p = t >> 4, c0p = t & 15;
        int nv = 0;
        int by16 = (kTfPad + oy) * 16, bx16 = (kTfPad + ox) * 16;
        for (int step = 8; step >= (a.config.eighthPel ? 2 : 4); step >>= 1) {
            // A row of three 8-bit predictions fits in one register. Reuse
            // the winning value instead of interpolating the pixel a third time.
            unsigned pixels[3]{};
            // the horizontal pass (full precision) of the three column phases over the rows of all three row phases,
            // then each position's vertical pass: full-precision separable convolution
            const int rowBase = ((by16 - step) >> 4) - 3;
            for (int i = t; i < 3 * 24 * 16; i += 256) {
                const int dxi = i / (24 * 16), r = (i / 16) % 24, c = i % 16;
                const int x16 = bx16 + (dxi - 1) * step, fx = x16 & 15, ix = (x16 >> 4) + c;
                const uint8_t *row = win + min(rowBase + r, kTfWin - 1) * kTfWin + ix - 3;   // (an unused 24th row may lie past the window)
                int hsum = 128 * row[3];
                if (fx) {
                    hsum = 0;
#pragma unroll
                    for (int k = 0; k < 8; k++) hsum += tfFilter[a.config.sharp][fx][k] * row[k];
                }
                hsumS[dxi][r][c] = hsum;
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k <= 8; k++) {
                const int dy = (k / 3 - 1) * step;
                const int y16 = by16 + dy, fy = y16 & 15, iy = (y16 >> 4) + r0p - 3 - rowBase;
                int v = 128 * hsumS[k % 3][iy + 3][c0p];
                if (fy) {
                    v = 0;
#pragma unroll
                    for (int r = 0; r < 8; r++) v += tfFilter[a.config.sharp][fy][r] * hsumS[k % 3][iy + r][c0p];
                }
                const int pv = min(max((v + 8192) >> 14, 0), 255);
                const int e = warpSum(abs(int(cur[t]) - pv));
                if (!(t & 31)) subSad[t >> 5][k] = e;
                pixels[k / 3] |= unsigned(pv) << (8 * (k % 3));
            }
            // Reduce all nine candidates together. A tie goes to the
            // first position, matching the original scalar comparison.
            __syncthreads();
            if (t < 32) {
                unsigned key = 0xffffffffu;
                if (t < 9) {
                    int sad = 0;
                    for (int i = 0; i < 8; ++i) sad += subSad[i][t];
                    key = (unsigned(sad) << 4) | unsigned(t);
                }
                const unsigned best = warpMin(key);
                if (!t) bestSub = int(best & 15);
            }
            __syncthreads();
            const int best = bestSub;
            const unsigned row = best < 3 ? pixels[0] : best < 6 ? pixels[1] : pixels[2];
            nv = int(row >> (8 * (best % 3))) & 255;
            by16 += (best / 3 - 1) * step;
            bx16 += (best % 3 - 1) * step;
        }
        const int d = (int)cur[t] - nv;
        d2[t] = d * d;
        const int e = warpSum(d * d);
        if ((t & 31) == 0) warpE[t >> 5] = e;
        __syncthreads();
        if (t == 0) {
            int tot = 0;
            for (int k = 0; k < 8; k++) tot += warpE[k];
            blockMse = tot / 256.f;
        }
        __syncthreads();
        // 5x5 window error inside the block
        const int r0 = t >> 4, c0 = t & 15;
        const int y0 = max(r0 - 2, 0), y1 = min(r0 + 2, 15);
        const int x0 = max(c0 - 2, 0), x1 = min(c0 + 2, 15);
        int rowSum = 0;
        for (int c = x0; c <= x1; ++c) rowSum += d2[r0 * 16 + c];
        hsumS[0][r0][c0] = rowSum;
        __syncthreads();
        int we = 0;
        for (int r = y0; r <= y1; ++r) we += hsumS[0][r][c0];
        const int wn = (y1 - y0 + 1) * (x1 - x0 + 1);
        const float residual = fmaxf(0.f, 5.f * (float)we / (float)wn + blockMse - floor);
        const float wpix = __expf(-fminf(7.f, residual * inv));
        acc += wpix * (float)nv;
        wsum += wpix;
        __syncthreads();
        // The 8x8 chroma predictions share a 15x8 horizontal pass per
        // plane. Reuse the luma search scratch, retaining full precision
        // until the same two-dimensional rounding as the scalar version.
        const int dy16 = (my - kTfRange - kTfPad) * 16 + by16;
        const int dx16 = (mx - kTfRange - kTfPad) * 16 + bx16;
        const int cy16 = dy16 >> 1, cx16 = dx16 >> 1;
        const int fy = cy16 & 15, fx = cx16 & 15;
        if (t < 240) {
            const int plane = t / 120, r = t / 8 - plane * 15, c = t & 7;
            const int y = min(max(by / 2 + (cy16 >> 4) + r - 3, 0), ch2 - 1);
            const int x = bx / 2 + (cx16 >> 4) + c;
            const uint8_t *row = a.nb[j][1 + plane] + y * caw;
            int sum = 0;
            if (!fx) sum = 128 * row[min(max(x, 0), cw2 - 1)];
            else {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    sum += tfFilter[a.config.sharp][fx][i] * row[min(max(x + i - 3, 0), cw2 - 1)];
            }
            hsumS[plane][r][c] = sum;
        }
        __syncthreads();
        if (t < 128) {
            const int p = t / 64, index = t & 63;
            const int r = index / 8, c = index & 7;
            int sum = 0;
            if (!fy) sum = 128 * hsumS[p][r + 3][c];
            else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sum += tfFilter[a.config.sharp][fy][i] * hsumS[p][r + i][c];
            }
            const int v = min(max((sum + 8192) >> 14, 0), 255);
            cpred[p][index] = v;
            const int residual = ccen[p][index] - v;
            cd2[p][index] = residual * residual;
        }
        __syncthreads();
        if (t < 64) {
            // chroma weights from the plane's own 3x3 window error plus the colocated 2x2 luma errors (as libaom
            // adds luma to the chroma window): a colour change over unchanged luma must not be averaged
            const int cr = t >> 3, cc = t & 7, l = cr * 32 + cc * 2;
            const int lumaSse = d2[l] + d2[l + 1] + d2[l + 16] + d2[l + 17];
            // A luma match can pair two objects of different colors. Give
            // both chroma samples half weight at a joint error of twelve
            // code values. This keeps the hue stable near moving edges.
            const float colorError = float(cd2[0][t] + cd2[1][t]);
            const float confidence = 1.f - amount * colorError / (colorError + 12.f * 12.f);
            for (int p = 0; p < 2; p++) {
                int sse = lumaSse, n = 4;
                for (int r = max(cr - 1, 0); r <= min(cr + 1, 7); r++)
                    for (int c = max(cc - 1, 0); c <= min(cc + 1, 7); c++) { sse += cd2[p][r * 8 + c]; n++; }
                const float wc = confidence * __expf(-fminf(7.f, (5.f * (float)sse / (float)n + blockMse) * inv));
                cacc[p][t] += wc * (float)cpred[p][t];
                cw[p][t] += wc;
            }
        }
        __syncthreads();
    }
    if (px >= 0 && py >= 0 && px < a.w && py < a.h) {
        const int i = py * a.w + px;
        float value = acc / wsum;
        if (phase == 0) {
            // Keep the mean with 8 fractional bits and its weight with 9.
            // Both fit into the existing 32-bit scratch slot.
            const unsigned m = unsigned(wsum * 512.f + 0.5f);
            value = __uint_as_float((m << 16) | unsigned(value * 256.f + 0.5f));
        } else if (phase == 1) {
            const unsigned bits = __float_as_uint(a.filtered[i]);
            const float first = float(bits & 65535) * (1.f / 256.f);
            const float m = float(bits >> 16) * (1.f / 512.f);
            value += (first - value) * m / (m + wsum);
        }
        if (a.filtered) a.filtered[i] = value;
        else a.out[0][py * a.aw + px] = uint8_t(min(max(int(value + 0.5f), 0), 255));
    }
    if (t < 64) {
        const int ux = bx / 2 + (t & 7), uy = by / 2 + (t >> 3);
        if (ux >= 0 && uy >= 0 && ux < (preserveColor ? cw2 : caw) && uy < ch2) {
            for (int p = 0; p < 2; ++p) {
                float sample = cacc[p][t] / cw[p][t];
                if (preserveColor) {
                    // Y is still in the float scratch. Its output plane can
                    // hold both 4:2:0 color planes with 8 fractional bits.
                    const int i = (uy + p * ch2) * cw2 + ux;
                    if (phase == 0) {
                        // The first pass has at most eight unit weights and
                        // half the center. At 30 counts per unit this fits in a byte.
                        static_assert(kTfMax <= 16);
                        a.out[1 + p][uy * caw + ux] = uint8_t(cw[p][t] * 30.f + 0.5f);
                    } else if (phase == 1) {
                        const float first = a.out[0][i + 2 * cw2 * ch2] + a.out[0][i] * (1.f / 256.f);
                        const float m = a.out[1 + p][uy * caw + ux] * (1.f / 30.f);
                        sample += (first - sample) * m / (m + cw[p][t]);
                    }
                    const unsigned v = unsigned(sample * 256.f + 0.5f);
                    a.out[0][i] = uint8_t(v);
                    a.out[0][i + 2 * cw2 * ch2] = uint8_t(v >> 8);
                } else {
                    a.out[1 + p][uy * caw + ux] = uint8_t(min(max(int(sample + 0.5f), 0), 255));
                }
            }
        }
    }
}

// Quantization and temporal averaging can attenuate the same color edges.
// Keep the contrast shared by aligned pictures, and ease off the finest
// texture. Use the same confidence and contrast gain for both planes.
__global__ void restoreColorKernel(TfArgs a, float strength, float gain, float fine, float limit) {
    constexpr int R = 4, W = 32, H = 8, cols = W + 2 * R, rows = H + 2 * R;
    __shared__ float4 tile[rows][cols];     // current U, V and temporal U, V
    __shared__ float4 smooth[rows][W];
    const int bx = blockIdx.x * W, by = blockIdx.y * H;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int w = a.w / 2, h = a.h / 2, pitch = a.aw / 2, area = w * h;
    for (int i = ty * W + tx; i < cols * rows; i += W * H) {
        const int x = min(w - 1, max(0, bx + i % cols - R));
        const int y = min(h - 1, max(0, by + i / cols - R));
        const int at = y * pitch + x;
        const uint8_t *p = a.out[0] + y * w + x;
        const float u = p[2 * area] + p[0] * (1.f / 256.f);
        const float v = p[3 * area] + p[area] * (1.f / 256.f);
        tile[i / cols][i % cols] = make_float4(a.center[1][at], a.center[2][at], u, v);
    }
    __syncthreads();
    for (int row = ty; row < rows; row += H) {
        float4 sum{};
#pragma unroll
        for (int i = -R; i <= R; ++i) {
            const float4 q = tile[row][tx + R + i];
            const float k = float(R + 1 - abs(i)) / 25.f;
            sum.x += k * q.x; sum.y += k * q.y;
            sum.z += k * q.z; sum.w += k * q.w;
        }
        smooth[row][tx] = sum;
    }
    __syncthreads();
    if (bx + tx >= w || by + ty >= h) return;
    float4 wide{}, local{};
#pragma unroll
    for (int i = -R; i <= R; ++i) {
        const float4 q = smooth[ty + R + i][tx];
        const float k = float(R + 1 - abs(i)) / 25.f;
        wide.x += k * q.x; wide.y += k * q.y;
        wide.z += k * q.z; wide.w += k * q.w;
    }
    const float4 s = tile[ty + R][tx + R];
    float minU = s.z, maxU = s.z, minV = s.w, maxV = s.w;
#pragma unroll
    for (int y = -1; y <= 1; ++y) {
#pragma unroll
        for (int x = -1; x <= 1; ++x) {
            const float4 q = tile[ty + R + y][tx + R + x];
            const float k = float((2 - abs(x)) * (2 - abs(y))) / 16.f;
            local.x += k * q.x; local.y += k * q.y;
            local.z += k * q.z; local.w += k * q.w;
            minU = fminf(minU, q.x); maxU = fmaxf(maxU, q.x);
            minV = fminf(minV, q.y); maxV = fmaxf(maxV, q.y);
        }
    }
    const float u = local.z - wide.z, v = local.w - wide.w;
    const float energy = u * u + v * v;
    const float dot = u * (local.x - wide.x) + v * (local.y - wide.y);
    const float match = strength * fminf(1.f, fmaxf(0.f, dot / (energy + 4.f)));
    const float scale = gain * rsqrtf(1.f + energy * (gain * gain) / (limit * limit));
    const float outU = s.z + match * (scale * u - fine * (s.z - local.z));
    const float outV = s.w + match * (scale * v - fine * (s.w - local.w));
    const int at = (by + ty) * pitch + bx + tx;
    a.out[1][at] = uint8_t(fminf(maxU, fmaxf(minU, outU)) + 0.5f);
    a.out[2][at] = uint8_t(fminf(maxV, fmaxf(minV, outV)) + 0.5f);
}

// Temporal averaging attenuates fine luma detail. Apply a bounded correction
// across the *whole* frame, not separately inside each search block. Work on
// the unrounded estimate to avoid quantizing twice. At the default gain the
// correction is less than three code values, even at a hard transition.
__global__ void restoreDetailKernel(TfArgs a) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= a.w || y >= a.h) return;
    const int i = y * a.w + x;
    const float *src = a.filtered;
    const float l = src[i - (x > 0)], r = src[i + (x + 1 < a.w)];
    const float u = src[i - (y > 0 ? a.w : 0)], d = src[i + (y + 1 < a.h ? a.w : 0)];
    const float edge = src[i] - 0.25f * (l + r + u + d);
    const float correction = a.config.detail * edge / (1.0f + 0.125f * fabsf(edge));
    const float value = src[i] + correction;
    a.out[0][y * a.aw + x] = uint8_t(min(max(int(value + 0.5f), 0), 255));
}

// Temporal averaging can remove real slowly varying detail along with noise.
// Separate three scales before rounding. Two triangular filters measure the
// broad change from the original and the local detail that survives motion
// compensation. The moving-scene path also bounds output by the local range.
template <bool retainBand>
__global__ void restoreBandsKernel(TfArgs a, float strength, SteadyFilter steady, float amount) {
    constexpr int R = 6;
    constexpr int kW = 32, kH = 8;
    constexpr int kCols = kW + 2 * R, kRows = kH + 2 * R;
    constexpr float norm = 1.f / float((R + 1) * (R + 1));
    __shared__ float2 samples[kRows][kCols];  // temporal signal and original minus temporal
    // Two separable binomial filters isolate detail at the scale where
    // temporal averaging starts to soften edges on coarse references.
    constexpr float small[] = {6.f, 4.f, 1.f, 0.f, 0.f, 0.f, 0.f};
    constexpr float large[] = {70.f, 56.f, 28.f, 8.f, 1.f, 0.f, 0.f};
    __shared__ float2 smooth[kRows][kW];
    __shared__ float3 rows[kRows][kW];        // smooth signal, residual and residual power
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int bx = blockIdx.x * kW, by = blockIdx.y * kH;
    for (int i = ty * kW + tx; i < kCols * kRows; i += kW * kH) {
        const int x = min(max(bx + i % kCols - R, 0), a.w - 1);
        const int y = min(max(by + i / kCols - R, 0), a.h - 1);
        const float signal = a.filtered[y * a.w + x];
        samples[i / kCols][i % kCols] = make_float2(signal, a.center[0][y * a.aw + x] - signal);
    }
    __syncthreads();
    for (int r = ty; r < kRows; r += kH) {
        float v = 0.f, d = 0.f, e = 0.f, nearSum = 0.f, farSum = 0.f;
#pragma unroll
        for (int dx = -R; dx <= R; ++dx) {
            const float2 p = samples[r][tx + R + dx];
            const float w = float(R + 1 - abs(dx));
            v += w * p.x;
            d += w * p.y;
            e += w * p.y * p.y;
            if (retainBand) {
                nearSum += p.x * small[abs(dx)];
                farSum += p.x * large[abs(dx)];
            }
        }
        rows[r][tx] = make_float3(v * norm, d * norm, e * norm);
        if (retainBand) smooth[r][tx] = make_float2(nearSum * (1.f / 16.f), farSum * (1.f / 256.f));
    }
    __syncthreads();
    if (bx + tx >= a.w || by + ty >= a.h) return;
    float broad = 0.f, restore = 0.f, power = 0.f, nearSum = 0.f, farSum = 0.f;
#pragma unroll
    for (int dy = -R; dy <= R; ++dy) {
        const float3 h = rows[ty + R + dy][tx];
        const float w = float(R + 1 - abs(dy));
        broad += w * h.x;
        restore += w * h.y;
        power += w * h.z;
        if (retainBand) {
            const float2 s = smooth[ty + R + dy][tx];
            nearSum += s.x * small[abs(dy)] * (1.f / 16.f);
            farSum += s.y * large[abs(dy)] * (1.f / 256.f);
        }
    }
    broad *= norm;
    restore *= norm;
    power = fmaxf(0.f, power * norm - restore * restore);

    // Center the small-window moments at the actual pixel. This preserves
    // numerical precision even in a flat area near the top of the range.
    const float center = samples[ty + R][tx + R].x;
    float offset = 0.f, difference = 0.f, variance = 0.f, cross = 0.f;
    float lo = 255.f, hi = 0.f;
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const float2 p = samples[ty + R + dy][tx + R + dx];
            const float w = float((2 - abs(dx)) * (2 - abs(dy))) * (1.f / 16.f);
            const float diff = p.x - center;
            offset += w * diff;
            difference += w * p.y;
            variance += w * diff * diff;
            if (abs(dx) + abs(dy) == 1) cross += diff;
            lo = fminf(lo, p.x + p.y);
            hi = fmaxf(hi, p.x + p.y);
        }
    }
    variance = fmaxf(0.f, variance - offset * offset);
    const float sigma = a.noise[1] >= 16 ? float(a.noise[0]) * 1.25331414f / float(a.noise[1] * 6) : 0.f;
    const float noise = sigma * sigma;

    // Restore local contrast only where the center and aligned neighbours
    // agree on its direction. Suppress weak responses at the noise floor.
    const float band = center + offset - broad;
    const float original = band + difference - restore;
    const float agreement = fminf(1.f, fmaxf(0.f, original * band / (band * band + 0.5f * noise + 0.01f)));
    // Saturation bounds this contribution to six luma levels at full strength.
    const float detail = 0.20f * agreement * band / (1.f + fabsf(band) / 30.f);

    // At the finest scale, noise and disagreement are less reliable than
    // coherent structure. Limit shrinkage even when a match was very poor.
    const float uncertainty = 8.f * noise + 0.60f * power;
    const float shrink = fminf(0.60f, uncertainty / (variance + uncertainty + 50.f));
    const float edge = -0.25f * cross;
    const float correction = a.config.detail * edge / (1.f + 0.125f * fabsf(edge));
    if (steady.noiseFloor > 0.f) {
        // Reliable alignment leaves a smaller contrast deficit. Bound the
        // middle-band correction below two luma levels at maximum weight.
        const float local = steady.band * agreement * band / (1.f + 0.0333f * fabsf(band));
        const float value = center + steady.low * restore + local + steady.fine * shrink * offset +
                            steady.edge * correction;
        a.out[0][(by + ty) * a.aw + bx + tx] = uint8_t(fminf(255.f, fmaxf(0.f, value)) + 0.5f);
        return;
    }
    float result;
    if (retainBand) {
        // Keep the additional contrast within five luma levels. Reduce
        // the existing fine correction as this wider band takes over.
        const float contrast = 0.55f * (nearSum - farSum);
        const float confidence = 1.f + 0.5f * (agreement - 1.f);
        constexpr float bound = 5.f;
        const float lift = contrast * rsqrtf(1.f + contrast * contrast / (bound * bound));
        result = center + 0.90f * restore + strength *
                     (detail + (1.f - 0.15f * amount) * shrink * offset + amount * confidence * lift) +
                 (1.f - 0.30f * amount) * (1.f - 0.30f * strength) * correction;
    } else {
        result = center + 0.90f * restore + strength * (detail + shrink * offset) +
                 (1.f - 0.30f * strength) * correction;
    }
    a.out[0][(by + ty) * a.aw + bx + tx] = uint8_t(fminf(hi, fmaxf(lo, result)) + 0.5f);
}

}  // namespace

cudaError_t initTemporalFilter() {
    const size_t bytes = sizeof(tfFilter) / 2;
    auto e = cudaMemcpyToSymbol(tfFilter, pft::Subpel_Filters[0], bytes);
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(tfFilter, pft::Subpel_Filters[2], bytes, bytes);
    return e;
}

cudaError_t runTemporalFilter(const TfArgs &args, cudaStream_t stream) {
    SteadyFilter steady;
    if (args.filtered && args.config.eighthPel && !args.config.restoreBands && args.config.anchor > 98) {
        const float w = fminf(1.f, (args.config.anchor - 98.f) / 16.f);
        steady.centerWeight = 1.f + (0.65f - 1.f) * w;
        steady.noiseFloor = w;
        steady.low = 0.60f * w;
        steady.band = 0.065f * w;
        steady.edge = 1.f + (0.80f - 1.f) * w;
        steady.fine = 0.08f * w;
    }
    // The large-picture path skips 8x8 intra search. Compensate
    // for middle-frequency losses only at coarser quantizers.
    const bool large = size_t(args.w) * args.h >= 4000000;
    const float amount = args.config.restoreBands && large
        ? fminf(1.f, fmaxf(0.f, (args.config.anchor - 180.f) / 20.f)) : 0.f;
    const bool color = args.filtered && args.config.restoreBands && args.config.anchor > 132;
    // Alternate source pictures between two 16x16 grids separated by eight
    // pixels. Moving edges need not share a block boundary across all taps.
    // The two passes use the same stream and search each neighbor only once.
    // Keep a single grid for the wider-band large-picture path.
    const bool split = color && !large && args.count >= 2;
    if (split) {
        temporalFilterKernel<<<dim3((args.w + 15) / 16, (args.h + 15) / 16), 256, 0, stream>>>(
            args, steady, amount, color, 0);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    const int shift = split ? 8 : 0;
    temporalFilterKernel<<<dim3((args.w + 15 + shift) / 16, (args.h + 15 + shift) / 16), 256, 0, stream>>>(
        args, steady, amount, color, split ? 1 : -1);
    auto e = cudaGetLastError();
    if (e == cudaSuccess && color) {
        const dim3 grid((args.w / 2 + 31) / 32, (args.h / 2 + 7) / 8);
        const float strength = fminf(1.f, fmaxf(0.f, (args.config.anchor - 132.f) / 48.f));
        restoreColorKernel<<<grid, dim3(32, 8), 0, stream>>>(args, strength, 0.25f, 0.12f, 2.5f);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess && args.filtered) {
        const dim3 grid((args.w + 31) / 32, (args.h + 7) / 8);
        if (args.config.restoreBands || steady.noiseFloor > 0.f) {
            // Coarser references lose more local texture. Gradually reduce
            // the correction near the fine end of the quality policy.
            const float strength = args.config.anchor
                ? fminf(1.f, fmaxf(0.f, (args.config.anchor - 130.f) / 62.f)) : 1.f;
            if (amount > 0.f)
                restoreBandsKernel<true><<<grid, dim3(32, 8), 0, stream>>>(args, strength, steady, amount);
            else
                restoreBandsKernel<false><<<grid, dim3(32, 8), 0, stream>>>(args, strength, steady, amount);
        } else {
            restoreDetailKernel<<<grid, dim3(32, 8), 0, stream>>>(args);
        }
        e = cudaGetLastError();
    }
    return e;
}

}  // namespace pf
