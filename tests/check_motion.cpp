// Compare the GPU's motion field against the scalar reference with adversarial
// vectors, slot recycling, varying plane masks and 7-bit order hint wraparound.
#include "pframe_motion.h"
#include "pframe_mf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

void run(int w, int h, int iterations) {
    constexpr int names[] = {pfw::LAST_FRAME, pfw::ALTREF_FRAME, pfw::ALTREF2_FRAME};
    const int pitch = (w + 7) & ~7;
    const int count = 8 * w * h;
    std::vector<pf::BlockInfo> blocks(pitch * h);
    std::vector<pf::Mv> actual(count);
    pf::BlockInfo *grid = nullptr;
    pf::Mv *out = nullptr;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc(&grid, blocks.size() * sizeof(*grid)));
    check(cudaMalloc(&out, count * sizeof(*out)));
    std::mt19937 rng(1191);
    pfm::MotionField reference;
    pf::DeviceMotion device;
    reference.init(w * 2, h * 2, 7);
    int slotHints[8] = {}, refs[7] = {}, hints[8] = {};
    int valid = 0;
    for (int t = 0; t < iterations; ++t) {
        // A real interval order alternates between distant and adjacent pictures.
        constexpr int order[] = {8, 4, 2, 1, 3, 6, 5, 7};
        const int cur = (121 + (t / 8) * 8 + order[t % 8]) & 127;
        if (t % 83 == 0) {
            reference.keyFrame();
            device.reset();
            std::fill_n(slotHints, 8, (cur - 8) & 127);
        }
        for (int r = 0; r < 7; ++r) {
            refs[r] = int(rng() % 8);
            hints[r + 1] = slotHints[refs[r]];
        }
        const unsigned mask = t % 3 ? (rng() & 0xfeu) : 0xfeu;
        const int slot = t % 9 ? int(rng() % 6) : 6 + int(rng() % 2);
        pf::MotionPlan p{refs, hints, cur, 7, slot};
        const auto *expected = reference.estimate(refs, hints, cur, mask);
        check(device.project(p, w, h, mask, out, stream));
        check(cudaMemcpyAsync(actual.data(), out, count * sizeof(*out), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < count; ++i) {
            if (actual[i].row != expected[i].row || actual[i].col != expected[i].col) {
                std::fprintf(stderr, "Field mismatch at %dx%d, frame %d, cell %d: (%d,%d) vs (%d,%d)\n",
                             w, h, t, i, actual[i].row, actual[i].col, expected[i].row, expected[i].col);
                std::exit(1);
            }
            valid += actual[i].row != pfm::kInvalid;
        }
        auto component = [&]() -> int16_t {
            constexpr int edge[] = {-4096, 4096, 4095, -4095, -64, 63, 128, -128, 0};
            return rng() % 4 ? int(rng() % 385) - 192 : edge[rng() % 9];
        };
        for (auto &b : blocks) {
            b.intra = (rng() % 11 == 0);
            b.ref = uint8_t(rng() % 4);
            b.mv = {component(), component()};
            b.mv2 = {component(), component()};
        }
        reference.store(slot, blocks.data(), pitch, names, hints, cur);
        check(cudaMemcpyAsync(grid, blocks.data(), blocks.size() * sizeof(*grid), cudaMemcpyHostToDevice, stream));
        check(device.store(p, names, grid, pitch, stream));
        check(cudaStreamSynchronize(stream));
        slotHints[slot] = cur;
    }
    if (!valid) std::exit(1);
    check(cudaFree(grid));
    check(cudaFree(out));
    check(cudaStreamDestroy(stream));
    std::printf("%dx%d x %d frames: %d projected cells, all %d values identical\n",
                w, h, iterations, valid, count * iterations);
}
}  // namespace

void checkMotionGuard();
void checkMotionReuse();

int main() {
    checkMotionGuard();
    checkMotionReuse();
    run(1, 1, 450);
    run(17, 13, 400);
    run(127, 67, 260);
    run(240, 135, 70);
    run(480, 270, 25);
}
