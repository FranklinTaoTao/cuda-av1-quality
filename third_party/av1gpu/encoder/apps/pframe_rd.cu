#include "pframe_rd.h"
#include "pframe_packed.cuh"

#include <algorithm>
#include <cmath>

namespace pf {
namespace {

__device__ __forceinline__ int warpSum(int v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, v);
#else
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
#endif
}

// Approximate joint-class and fractional-vector costs. A vector already
// present on the stack can use a compact predictor mode instead of NEWMV.
__device__ __forceinline__ int displacement(Mv a, Mv b) {
    const int x = abs(int(a.col) - b.col), y = abs(int(a.row) - b.row);
    auto bits = [](int d) { return d ? 3 + (31 - __clz(d | 1)) : 0; };
    return x || y ? 2 + bits(x) + bits(y) : 0;
}

__device__ __forceinline__ Mv mirrored(Mv v, int a, int b) {
    auto flip = [&](int d) {
        const int q = min(8191, (abs(d) * a + b) / (2 * b));
        return int16_t(d < 0 ? 2 * q : -2 * q);
    };
    return {flip(v.row), flip(v.col)};
}

// Every lane examines the same displacement. Distribute the five stack
// predictors over the warp and reduce their costs in half-bit units.
struct WarpPrice {
    Mv predictor;
    int bias;
    __device__ __forceinline__ float operator()(Mv v) const {
        int value = bias + 2 * displacement(v, predictor);
#if __CUDA_ARCH__ >= 800
        value = __reduce_min_sync(0xffffffffu, value);
#else
        for (int i = 16; i; i >>= 1) value = min(value, __shfl_xor_sync(0xffffffffu, value, i));
#endif
        return 0.5f * value;
    }
};

struct Estimate {
    Mv left, top, temporal, parent;
    __device__ __forceinline__ WarpPrice prices() const {
        const int i = threadIdx.x & 7;
        return {i == 0 ? left : i == 1 ? top : i == 2 ? temporal : i == 3 ? parent : Mv{},
                i == 0 ? 0 : i == 1 ? 1 : i == 2 ? 3 : i == 3 ? 6 : 4};
    }
};

__device__ __forceinline__ Mv offset(Mv p, int dx, int dy) {
    return {int16_t(max(-16382, min(16382, p.row + dy))),
            int16_t(max(-16382, min(16382, p.col + dx)))};
}

struct Prediction {
    Mv a, b;
    int ref;
};

struct Choice {
    Prediction pred;
    float score, bits, sad;
};

__device__ __forceinline__ int rowEnergy(uint32_t src, uint32_t pred, float limit, int row, bool discountDc) {
    const int2 v = packed::hadamardRow(src, pred, row);
    // Discount outliers that can be described with relatively few symbols.
    auto score = [&](int t) {
        const float e = float(t * t) * (1.f / 16.f);
        return __float2int_rn(fminf(e, limit + 0.10f * e));
    };
    auto combine = [&](int v, bool even) {
        const int lo = int(int16_t(v)), hi = (v + 32768) >> 16;
        const int first = score(lo + hi);
        int energy = first + score(lo - hi);
        // An offset shared by a 4x4 tile is cheaper to correct in the
        // residual than edge misalignment. Only one lane owns its DC.
        if (discountDc && even && !(row & 3))
            energy -= __float2int_rn(.65f * float(first));
        return energy;
    };
    return combine(v.x, true) + combine(v.y, false);
}

// Lanes hold the proposals in their original order. Score the first
// remaining vector (or pair), then remove all its copies. The vector
// price and image data are fixed throughout this list, and ties keep
// the first occurrence. Later subpixel searches still run in full.
template<bool Pair, class Test>
__device__ __forceinline__ void visitDistinct(Mv a, Mv b, bool valid, Test test) {
    auto pack = [](Mv v) { return uint16_t(v.row) | (unsigned(uint16_t(v.col)) << 16); };
    auto unpack = [](unsigned code) { return Mv{int16_t(code), int16_t(code >> 16)}; };
    const unsigned ca = pack(a), cb = Pair ? pack(b) : 0;
    unsigned pending = __ballot_sync(0xffffffffu, valid);
    while (pending) {
        const int lane = __ffs(pending) - 1;
        const unsigned x = __shfl_sync(0xffffffffu, ca, lane);
        const unsigned y = Pair ? __shfl_sync(0xffffffffu, cb, lane) : 0;
        pending &= ~__ballot_sync(0xffffffffu, ca == x && cb == y);
        if constexpr (Pair) test(unpack(x), unpack(y));
        else test(unpack(x));
    }
}

// One warp per candidate block. Only immutable neighbours are read, including
// the current partition's parent and its four children, across all levels.
template<bool Refined, bool CheckPartial>
__global__ void motionKernel(Frame f, RdSearch rd, int count, int first, bool discountDc = false) {
    const int lane = threadIdx.x & 31;
    // Schedule large blocks first. The final 64x64 wave alone has
    // too few warps to sustain occupancy. Earlier levels read the same
    // immutable snapshot, so this changes neither candidates nor ties.
    int i = count - 1 - ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (i < first) return;
    int k = 0;
    const Cand *level = rd.scratch;
    while (k < 4) {
        const int count = rd.cols[k] * rd.rows[k];
        if (i < count) break;
        level += count;
        i -= count;
        ++k;
    }
    if (k >= 4) return;
    const int cols = rd.cols[k], x = i % cols, y = i / cols;
    const int n = 8 << k, ox = x * n, oy = y * n;
    const Cand &base = level[i];
    if (ox >= f.w || oy >= f.h || base.costR[0] > 1.e35f) return;
    const int l = x ? i - 1 : i, u = y ? i - cols : i;
    const bool right = ox + n < f.w;
    const int r = right ? i + 1 : i, d = oy + n < f.h ? i + cols : i;
    const int tr = y && right ? i - cols + 1 : i;
    const Cand *parent = k == 3 ? &base : level + cols * rd.rows[k] + (y / 2) * rd.cols[k + 1] + x / 2;
    const int tm = (oy >> 3) * f.w8 + (ox >> 3);
    // The second reference may be a previous anchor. Use its own
    // predictors for single-reference modes. Mirrored compound motion
    // needs a past and a future picture.
    const bool second = rd.refs >= 2;
    const bool pair = second && rd.past > 0 && rd.future > 0;
    const float lambda = rd.lambda;
    const float root = sqrtf(lambda);
    const float limit = fmaxf(4.f, lambda * 5.f);
    Choice best{{base.mv, base.mv2, base.ref}, 1.e36f, 0.f, 0.f};
    auto stack = [&](int ref) {
        const Mv mv = f.tmv[ref] ? f.tmv[ref][tm] : Mv{0, 0};
        const Mv temporal = mv.row == -32768 ? Mv{0, 0} :
            Mv{int16_t((mv.row / 2) * 2), int16_t((mv.col / 2) * 2)};
        return Estimate{x ? level[l].mvR[ref] : Mv{}, y ? level[u].mvR[ref] : Mv{},
                        temporal, parent->mvR[ref]};
    };
    const Estimate p0 = stack(0), p1 = second ? stack(1) : p0;
    auto test = [&](Prediction p, float bits, float ceiling) {
        // A tie keeps the earlier vector. Energy and SAD are non-negative,
        // so any partial cost bounds the final score from below. Round
        // down to keep the bound conservative with either FMA or mul/add.
        const float penalty = __fmul_rd((Refined ? .7f : .5f) * lambda, bits);
        if (penalty >= ceiling) return ceiling;
        const int ref = p.ref == 3 ? 2 : p.ref == 1 ? 1 : 0;
        int sad = 0, energy = 0;
        auto plane = [&](int list, Mv v) {
            const int phase = ((v.row & 6) << 1) + ((v.col & 6) >> 1);
            return rd.phases[list] + size_t(phase) * f.w * f.h;
        };
        const auto *px = plane(ref, p.a);
        const auto *py = p.ref == 2 ? plane(1, p.b) : nullptr;
        // Even the 8x8 case uses the whole warp. Its last 16 lanes
        // contribute zero and participate in all shuffles and reductions.
        for (int z = lane; z < max(32, n * n / 4); z += 32) {
            const int xx = ox + (((z >> 2) & (n / 4 - 1)) * 4);
            const int yy = oy + (z >> (k + 3)) * 4 + (lane & 3);
            uint32_t src = 0, value = 0;
            if (xx < f.w && yy < min(f.h, oy + n)) {
                value = packed::fourSamples(px, f.w, f.h, xx + (p.a.col >> 3), yy + (p.a.row >> 3));
                if (p.ref == 2) {
                    const auto v2 = packed::fourSamples(py, f.w, f.h, xx + (p.b.col >> 3), yy + (p.b.row >> 3));
                    value = __vavgu4(value, v2);
                }
                src = packed::sourceWord(f.src[0] + size_t(yy) * f.pitch[0] + xx);
            }
            sad += __vsadu4(src, value);
            energy += rowEnergy(src, value, limit, lane, Refined && discountDc);
            // Check whole warp rounds at quarter-block boundaries.
            const int done = (z >> 5) + 1, period = max(1, n * n / 512);
            if (CheckPartial && done * 32 < n * n / 4 && !(done & (period - 1))) {
                if (__fadd_rd(float(warpSum(energy)), penalty) >= ceiling) return ceiling;
            }
        }
        sad = warpSum(sad);
        energy = warpSum(energy);
        // A SAD term stabilizes the initial large-block search. With
        // refined neighbours available, price the transform error directly.
        const float score = Refined ? float(energy) + .7f * lambda * bits
                                    : float(energy) + float(sad) * root * .35f + .5f * lambda * bits;
        if (score < best.score) best = {p, score, bits, float(sad)};
        return score;
    };
    const WarpPrice pay0 = p0.prices(), pay1 = p1.prices();
    auto together = [&](Mv a, Mv b) {
        return test({a, b, 2}, 2.f + pay0(a) + pay1(b), best.score);
    };
    Mv single0 = base.mvR[0], single1 = second ? base.mvR[1] : Mv{};
    for (int ref = 0; ref < rd.refs; ++ref) {
        const Estimate price = ref == 0 ? p0 : ref == 1 ? p1 : stack(2);
        Mv v = base.mvR[ref];
        float minCost = 1.e36f;
        const WarpPrice pay = price.prices();
        auto evaluate = [&](Mv m) {
            const float score = test({m, {}, ref == 2 ? 3 : ref}, 1.f + ref + pay(m), minCost);
            if (score < minCost) {
                minCost = score;
                v = m;
            }
        };
        Mv proposal = lane == 0 ? v : lane == 1 ? price.left : lane == 2 ? price.top :
            lane == 3 ? price.temporal : lane == 4 ? price.parent : Mv{};
        bool valid = lane < 6;
        if (lane == 6 && r != i) { proposal = level[r].mvR[ref]; valid = true; }
        if (lane == 7 && d != i) { proposal = level[d].mvR[ref]; valid = true; }
        if (lane == 8 && tr != i) { proposal = level[tr].mvR[ref]; valid = true; }
        if (k > 0 && lane >= 9 && lane < 13) {
            const int j = lane - 9, cc = rd.cols[k - 1];
            const Cand *child = level - cc * rd.rows[k - 1] + 2 * y * cc + 2 * x;
            const Cand &c = child[(j / 2) * cc + j % 2];
            valid = c.costR[ref] < 1.e35f;
            if (valid) proposal = c.mvR[ref];
        }
        visitDistinct<false>(proposal, {}, valid, evaluate);
        for (int step = 8; step >= 2; step >>= 1) {
            const Mv start = v;
            for (int j = 0; j < 9; ++j) {
                if (j != 4) evaluate(offset(start, (j % 3 - 1) * step, (j / 3 - 1) * step));
            }
        }
        if (ref == 0) single0 = v;
        if (ref == 1) single1 = v;
    }
    if (pair) {
        Mv ua{}, ub{};
        switch (lane) {
            case 0: if (base.ref == 2) { ua = base.mv; ub = base.mv2; } break;
            case 1: ua = base.mvR[0]; ub = base.mvR[1]; break;
            case 2: ua = single0; ub = single1; break;
            case 3: ua = p0.left; ub = p1.left; break;
            case 4: ua = p0.top; ub = p1.top; break;
            case 5: ua = p0.parent; ub = p1.parent; break;
            case 6: ua = p0.temporal; ub = p1.temporal; break;
            case 7: break;  // zero pair
            case 8: ua = single0; ub = mirrored(single0, rd.future, rd.past); break;
            case 9: ua = mirrored(single1, rd.past, rd.future); ub = single1; break;
            case 10: ua = single0; ub = p1.left; break;
            case 11: ua = single0; ub = p1.top; break;
            case 12: ua = p0.left; ub = single1; break;
            case 13: ua = p0.top; ub = single1; break;
            case 14: ua = single0; ub = p1.temporal; break;
            case 15: ua = p0.temporal; ub = single1; break;
        }
        const bool valid = lane < 16 && (lane || base.ref == 2);
        visitDistinct<true>(ua, ub, valid, together);
        if (best.pred.ref == 2) {
            for (int step = 4; step >= 2; step >>= 1) {
                for (int dir = 0; dir < 3; ++dir) {
                    const Mv a = best.pred.a, b = best.pred.b;
                    for (int j = 0; j < 9; ++j) {
                        if (j == 4) continue;
                        const int dx = (j % 3 - 1) * step, dy = (j / 3 - 1) * step;
                        together(dir == 2 ? a : offset(a, dx, dy), dir == 1 ? b : offset(b, -dx, -dy));
                    }
                }
            }
        }
    }
    if (!lane) {
        Cand &out = rd.cand[k][i];
        out.mv = best.pred.a;
        out.mv2 = best.pred.b;
        out.ref = uint8_t(best.pred.ref);
        out.mvBits = best.bits;
        out.meCost = best.sad + root * 0.65f * best.bits;
        out.mvR[0] = single0;
        if (second) out.mvR[1] = single1;
    }
}

}  // namespace

cudaError_t searchMotion(const Frame &f, const RdSearch &rd, const Settings &st, cudaStream_t stream) {
    int count = 0;
    for (int k = 0; k < 4; ++k) {
        const int n = rd.cols[k] * rd.rows[k];
        const auto e = cudaMemcpyAsync(rd.scratch + count, rd.cand[k], sizeof(Cand) * n,
                                       cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) return e;
        count += n;
    }
    // On smaller pictures a single mixed-cost pass suffices. There the
    // extra warp reductions rarely repay their cost. Keep the partial
    // checks for large-picture roots and the energy-only pass.
    if (size_t(f.w) * f.h < 4000000) {
        motionKernel<false, false><<<(count + 3) / 4, 128, 0, stream>>>(f, rd, count, 0);
        return cudaGetLastError();
    }
    // Refine the 64x64 field before using it as the parent and the
    // spatial predictor for smaller blocks. Only the final level of the
    // immutable snapshot needs refreshing. The second pass can still
    // choose a different vector on a motion boundary.
    const int roots = rd.cols[3] * rd.rows[3];
    motionKernel<false, true><<<(roots + 3) / 4, 128, 0, stream>>>(f, rd, count, count - roots);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(rd.scratch + count - roots, rd.cand[3], sizeof(Cand) * roots,
                        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) return e;
    motionKernel<true, true><<<(count + 3) / 4, 128, 0, stream>>>(f, rd, count, 0, st.rd.layer < 2);
    return cudaGetLastError();
}

namespace {

struct Reprice {
    float base, slope, blend, forceSkip, emv, size;
};

// Revisit every legal partition using the complete first-pass grid. Reading
// that grid instead of the candidates breaks the scheduling dependency on
// left and above. There is no change to the syntax or to reconstruction.
__global__ void priceKernel(Frame f, RdSearch rd, Reprice p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int k = 0;
    while (k < 14) {
        if (rd.cand[k]) {
            const int count = rd.cols[k] * rd.rows[k];
            if (i < count) break;
            i -= count;
        }
        ++k;
    }
    if (k == 14) return;
    const int size = k < 4 ? 1 << k : k < 10 ? 2 << ((k - 4) >> 1) : 4 << ((k - 10) >> 1);
    const int shortSide = k < 4 ? size : k < 10 ? size >> 1 : size >> 2;
    const int width = (k & 1) ? shortSide : size, height = (k & 1) ? size : shortSide;
    const int x = (i % rd.cols[k]) * width, y = (i / rd.cols[k]) * height;
    if (x >= f.w8 || y >= f.h8) return;
    Cand &c = rd.cand[k][i];
    if ((k >= 4 && c.pruned) || (k < 4 && c.prePruned) || c.costSkip > 1.e35f) return;
    const float lambda = rd.quant ? rd.quant[(y >> 3) * (rd.gridCols >> 3) + (x >> 3)].lambda : rd.lambda;
    const bool compound = c.ref == 2;
    const int ref = c.ref == 3 ? 2 : c.ref == 1 ? 1 : 0;
    float v0 = displacement(c.mv, {}) + 1.5f;
    float v1 = compound ? displacement(c.mv2, {}) + 1.5f : 0.f;
    float pair = v0 + v1;
    bool samePair = false;
    auto offer = [&](int x0, int y0, float cost) {
        if (x0 < 0 || y0 < 0 || x0 >= f.w8 || y0 >= f.h8) return;
        const BlockInfo &b = rd.grid[y0 * rd.gridCols + x0];
        if (b.ref == c.ref || (b.ref == 2 && ref != 2)) {
            const Mv mv = b.ref == 2 && ref == 1 ? b.mv2 : b.mv;
            const float a = displacement(c.mv, mv);
            v0 = fminf(v0, a + cost);
            if (compound) {
                const float q = displacement(c.mv2, b.mv2);
                v1 = fminf(v1, q + cost);
                pair = fminf(pair, a + q + cost);
                if (a == 0.f && q == 0.f && cost <= 0.5f) samePair = true;
            }
        } else if (compound && b.ref == 0) {
            v0 = fminf(v0, displacement(c.mv, b.mv) + cost + 1.f);
        } else if (compound && b.ref == 1) {
            v1 = fminf(v1, displacement(c.mv2, b.mv) + cost + 1.f);
        }
    };
    offer(x, y - 1, 0.f);
    offer(x - 1, y, 0.5f);
    offer(x + width - 1, y - 1, 1.f);
    offer(x - 1, y + height - 1, 1.f);
    offer(x - 1, y - 1, 1.5f);
    offer(x + width, y - 1, 1.5f);
    const int tm = y * f.w8 + x;
    if (f.tmv[ref] && f.tmv[ref][tm].row != -32768)
        v0 = fminf(v0, displacement(c.mv, f.tmv[ref][tm]) + p.emv);
    if (compound && f.tmv[1] && f.tmv[1][tm].row != -32768)
        v1 = fminf(v1, displacement(c.mv2, f.tmv[1][tm]) + p.emv);
    const float rate = compound ? 1.f + fminf(pair, v0 + v1 + 2.f) : v0 + ref * 0.75f;
    const float extra = size == 1 ? p.size : size == 2 ? 0.5f * p.size : 0.f;
    float target = p.base + rate * p.slope + extra;
    if (samePair && rd.skipMode && (!c.nz || c.costSkip <= c.costCoded)) target -= p.forceSkip;
    // The downstream exact mode trial removes the vector-rate term before
    // charging the syntax actually used. Keep the stored cost consistent.
    const float change = p.blend * (target - rd.modeBase - c.mvBits * rd.mvWeight);
    c.mvBits += change / rd.mvWeight;
    c.costSkip += lambda * change;
    if (c.nz) c.costCoded += lambda * change;
}

}  // namespace

cudaError_t pricePartition(const Frame &f, const RdSearch &rd, const Settings &, cudaStream_t stream) {
    if (rd.mvWeight < 1.e-5f) return cudaSuccess;
    int count = 0;
    for (int k = 0; k < 14; ++k)
        if (rd.cand[k]) count += rd.cols[k] * rd.rows[k];
    Reprice p{6.f, 0.85f, 0.70f, 3.f, 2.f, 1.f};
    priceKernel<<<(count + 127) / 128, 128, 0, stream>>>(f, rd, p);
    return cudaGetLastError();
}

}  // namespace pf
