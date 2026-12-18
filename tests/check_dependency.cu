// Exercise temporal support, adaptive rate weights and delta-Q continuity
// across partially filled superblocks and tile boundaries.
#include "pframe_dependency.h"
#include "pframe_quant.h"
#include "pframe_key.h"
#include "pframe_forecast.h"
#include "pframe_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void require(bool ok, const char *reason) {
    if (!ok) {
        std::fprintf(stderr, "Dependency test failed: %s\n", reason);
        std::exit(1);
    }
}

template<class T>
T *upload(const std::vector<T> &values, cudaStream_t stream) {
    T *device = nullptr;
    check(cudaMalloc(&device, values.size() * sizeof(T)));
    check(cudaMemcpyAsync(device, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return device;
}

template<class T>
void download(std::vector<T> &values, const T *device, cudaStream_t stream) {
    check(cudaMemcpyAsync(values.data(), device, values.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

void run(pf::DependencyMap &graph, cudaStream_t stream, int w, int h, int n, int last) {
    const int aw = (w + 63) & ~63, ah = (h + 63) & ~63;
    const int cols = aw / 64, rows = ah / 64, count = cols * rows;
    const size_t pixels = size_t(aw) * ah;
    // A translating texture on the left, a flat surface on the right.
    std::vector<uint8_t> img(3 * pixels, 98);
    for (int t = 0; t < 2; ++t)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w / 2; ++x) {
                const int xx = std::max(0, x - 2 * t);
                img[t * pixels + y * aw + x] = uint8_t(xx * 37 + y * 73 + xx * y * 17);
            }
    auto *luma = upload(img, stream);
    std::vector<const uint8_t *> frames(last + 1, luma + 2 * pixels);
    check(graph.analyze(frames.data(), n, last, w, h, aw, stream));
    require(graph.at(n - 1) && !graph.at(n), "wrong graph bounds");
    std::vector<float> values(count), previous;
    download(values, graph.at(n - 1), stream);
    for (float v : values) require(v == 0, "flat surface received votes");

    for (int i = 0; i <= last; ++i) frames[i] = luma + (i & 1) * pixels;
    for (int repeat = 0; repeat < 2; ++repeat) {
        check(graph.analyze(frames.data(), n, last, w, h, aw, stream));
        download(values, graph.at(n - 1), stream);
        for (float v : values) require(v >= 0 && std::isfinite(v), "invalid support estimate");
        if (repeat) require(values == previous, "non-deterministic anchor estimates");
        if (w >= 128) require(values.front() > values[cols - 1], "texture priority reversed");
        previous = values;
    }
    if ((n & (n - 1)) == 0) {
        download(values, graph.at(0), stream);
        for (float v : values) require(v == 0, "unreferenced leaf received votes");
    }

    pf::Frame f{};
    f.w = w;
    f.h = h;
    f.aw = f.pitch[0] = aw;
    f.ah = ah;
    f.src[0] = luma;
    std::vector<pf::Cand> candidates(pixels / 256);
    for (size_t i = 0; i < candidates.size(); ++i) candidates[i].meCost = float(256 * (2 + i % 13));
    std::vector<pf::LocalQuant> q(count);
    std::vector<pf::BlockInfo> blocks(pixels / 64);
    for (int sb = 0; sb < count; ++sb) {
        auto &b = blocks[(sb / cols) * aw + (sb % cols) * 8];
        b.skip = sb % 7 == 6;
        b.log2 = 6;
    }
    auto *cand = upload(candidates, stream);
    auto *map = upload(q, stream);
    auto *grid = upload(blocks, stream);
    for (int base : {1, 2, 5, 127, 205, 247, 254, 255}) {
        for (int layer = 0; layer < 4; ++layer) {
            pf::QuantPlan plan{};
            plan.base = base;
            plan.layer = layer;
            plan.error = 16.f;
            plan.texture = -10.f;
            plan.signalQ = layer < 2;
            plan.importance = graph.at(n - 1);
            for (int k = -6; k <= 6; ++k) plan.lambda[6 + k] = std::exp2(k / 4.f);
            check(pf::makeQuantMap(f, cand, aw / 16, map, plan, stream));
            download(q, map, stream);
            for (const auto &v : q) {
                require(v.qindex > 0 && v.qindex <= 255 && (v.qindex - base) % 4 == 0, "invalid Q");
                require(std::isfinite(v.lambda) && v.lambda > 0, "invalid lambda");
                if (!plan.signalQ) require(v.qindex == base, "unsignaled Q change");
            }
            if (!plan.signalQ) continue;
            check(pf::writeQuantDeltas(grid, aw / 8, rows, map, base, 1, 1, stream));
            download(blocks, grid, stream);
            // Repeat the decoder's tile-local Q accumulation.
            const int tw = (cols + 1) / 2, th = (rows + 1) / 2;
            for (int y0 = 0; y0 < rows; y0 += th)
                for (int x0 = 0; x0 < cols; x0 += tw) {
                    int current = base;
                    for (int y = y0; y < std::min(rows, y0 + th); ++y)
                        for (int x = x0; x < std::min(cols, x0 + tw); ++x) {
                            const auto &b = blocks[y * aw + x * 8];
                            if (b.skip) continue;
                            current += 4 * b.qDelta;
                            require(current == q[y * cols + x].qindex, "delta drift across tiles or skipped blocks");
                        }
                }
        }
    }
    graph.reset();
    require(!graph.at(0), "reset leaked previous map");
    if (last == 2 * n) {
        // Move the window one group forward, reusing resident addresses.
        // Compare every cached map with a fresh reverse walk.
        std::vector<const uint8_t *> next(last + 1);
        for (int i = 0; i <= n; ++i) next[i] = frames[n + i];
        for (int i = n + 1; i <= last; ++i) next[i] = luma + (i % 3) * pixels;
        std::vector<float> fromCache(count * n), recomputed(count * n);
        check(graph.analyze(frames.data(), n, last, w, h, aw, stream, 1));
        check(graph.analyze(next.data(), n, last, w, h, aw, stream, 1 + n));
        download(fromCache, graph.at(0), stream);
        check(graph.analyze(next.data(), n, last, w, h, aw, stream));
        download(recomputed, graph.at(0), stream);
        require(fromCache == recomputed, "stale prediction support after advancing");
    }

    pf::KeyAllocation keys;
    for (int base : {1, 148, 255}) {
        std::vector<uint8_t> first, second;
        check(keys.plan(graph, frames.data(), n, w, h, aw, base, stream, first));
        check(keys.plan(graph, frames.data(), n, w, h, aw, base, stream, second));
        require(first.size() == size_t(count) && first == second, "inconsistent key quantizer map");
        require(*std::min_element(first.begin(), first.end()) != 0, "zero key quantizer");
        require(!graph.at(0), "key analysis leaked to inter group");
    }

    pf::Forecast forecast;
    pf::ForecastSample sample{};
    const std::vector<uint8_t> zero(size_t(w) * h, 0), solid(size_t(w) * h, 255);
    check(forecast.measure(solid.data(), solid.data(), w, h, stream, sample));
    require(sample.rms == 0 && sample.residual == 0 && sample.detail == 0, "nonzero stationary error");
    check(forecast.measure(solid.data(), zero.data(), w, h, stream, sample));
    require(sample.rms == 255 && sample.residual == 255 && sample.detail == 0, "overflow in forecast");

    check(cudaFree(grid));
    check(cudaFree(map));
    check(cudaFree(cand));
    check(cudaFree(luma));
    std::printf("%dx%d group %d horizon %d passed\n", w, h, n, last);
}

void checkColorPriority(cudaStream_t stream) {
    constexpr int width = 1032, height = 264, aw = 1088, ah = 320;
    constexpr int count = aw / 64 * (ah / 64);
    std::vector<uint8_t> frame(aw * ah * 3 / 2, 128);
    // Only the first superblock is colourful. Keep its prediction
    // error, luma and temporal reuse equal to the background.
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            frame[aw * ah + y * aw / 2 + x] = 207;
    auto *src = upload(frame, stream);
    pf::Frame f{};
    f.w = width;
    f.h = height;
    f.w8 = width / 8;
    f.h8 = height / 8;
    f.aw = f.pitch[0] = aw;
    f.ah = ah;
    f.pitch[1] = f.pitch[2] = aw / 2;
    f.src[0] = src;
    f.src[1] = src + aw * ah;
    f.src[2] = src + aw * ah * 5 / 4;
    std::vector<pf::Cand> blocks(aw * ah / 256);
    for (auto &b : blocks) b.meCost = 0.f;
    std::vector<pf::LocalQuant> q(count);
    auto *cand = upload(blocks, stream);
    auto *map = upload(q, stream);
    std::vector<float> values(count + 256, 0.f);
    auto *scratch = upload(values, stream);
    pf::QuantPlan plan{};
    plan.base = 234;
    plan.layer = 0;
    plan.signalQ = true;
    plan.importance = scratch;
    for (int k = -6; k <= 6; ++k) plan.lambda[6 + k] = std::exp2(k / 4.f);
    check(pf::makeQuantMap(f, cand, aw / 16, map, plan, stream));
    download(q, map, stream);
    require(q[0].qindex == q[1].qindex, "disabled colour weight changed Q");
    plan.colorTable = scratch + count;
    plan.colorStrength = 10.f;
    check(pf::makeQuantMap(f, cand, aw / 16, map, plan, stream));
    download(q, map, stream);
    require(q[0].qindex < q[1].qindex && q[0].lambda < q[1].lambda,
            "rare colour received no additional precision");
    require(q.front().qindex >= plan.base - 24 && q.back().qindex <= 255, "colour Q range");
    const auto first = q[0];
    check(pf::makeQuantMap(f, cand, aw / 16, map, plan, stream));
    download(q, map, stream);
    require(first.qindex == q[0].qindex && first.lambda == q[0].lambda, "unstable colour priority");
    check(cudaFree(scratch));
    check(cudaFree(cand));
    check(cudaFree(map));
    check(cudaFree(src));
    std::printf("Colour allocation and partial chroma planes passed\n");
}

void checkLayers() {
    pf::Policy p;
    p.movement = 1.0;
    p.anchor = 236;
    p.startInterval({28., 18., .9, 6.});
    require(p.layerQ(0, 3, 0, false) == 236, "anchor was clipped");
    require(p.layerQ(2, 3, 0, false) == 255 && p.layerQ(3, 3, 0, true) == 255,
            "coarse hierarchy exceeded syntax range");
    pf::Settings anchor{}, mid{}, last{}, direct{};
    p.apply(anchor, 0, 3, false, 0, false, false);
    p.apply(mid, 2, 3, false, 0, false, false);
    p.apply(last, 3, 3, true, 0, false, false);
    require(std::abs(anchor.lambdaMul - .68f) < .001f && mid.lambdaMul > .8f &&
            last.lambdaMul > mid.lambdaMul && last.lambdaMul <= .85f * 64, "saturated layers lost rate order");
    p.manualLambda = true;
    direct.lambdaMul = .6f;
    p.apply(direct, 3, 3, true, 12, false, false);
    require(direct.lambdaMul == .6f, "user lambda overridden");
    p.manualLambda = false;
    p.preset = pf::Preset::Balanced;
    p.apply(last, 3, 3, true, 0, false, false);
    require(std::abs(last.lambdaMul - .85f) < .001f, "changed balanced hierarchy");
}

void checkLongGroups() {
    pf::Policy p;
    const pf::Activity active{24., 15., 0.91, 12.};
    const int pixels = 3840 * 2160;
    pf::RateControl rate(4000, 50, 2., 3840, 2160);
    const double bpp = rate.bitsPerPixel();
    p.movement = pf::motionWeight(active);
    require(!p.selectHierarchy(true, 48, pixels, bpp), "short shots should keep the default hierarchy");
    require(!p.selectHierarchy(true, 49, pixels, bpp * 2), "normal rate changed hierarchy");
    require(!p.selectHierarchy(true, 49, pixels / 4, bpp), "HD changed hierarchy");
    require(!p.selectHierarchy(false, 49, pixels, bpp), "constant Q changed hierarchy");
    p.manualGop = true;
    require(!p.selectHierarchy(true, 49, pixels, bpp), "overrode explicit group size");
    p.manualGop = false;
    require(p.selectHierarchy(true, 49, pixels, bpp) && p.longGroup, "no deep group");
    require(!p.selectHierarchy(true, 120, pixels, bpp) && p.longGroup, "reset stable hierarchy");
    require(p.groupLength(active, 3840, 2160) == 16, "incorrect group length");
    p.anchor = 218;
    require(p.keyDelta() == 22 && p.layerQ(0, 4, 0, false) == 218 &&
            p.layerQ(1, 4, 0, false) == 235 && p.layerQ(2, 4, 0, false) == 247 &&
            p.layerQ(3, 4, 0, false) == 255 && p.targetQ(4, 4, 0, true) == 272, "incorrect deep Q map");
    pf::Settings mid{}, leaf{};
    p.apply(mid, 3, 4, false, 0, false, false);
    p.apply(leaf, 4, 4, true, 0, false, false);
    require(mid.rd.coarseGroup && leaf.rd.coarseGroup && leaf.lambdaMul > mid.lambdaMul, "deep priority lost");
    const int normal = rate.key(active, 5., 120, true, false);
    require(rate.key(active, 5., 120, true, false, p.seedReduction()) == normal - 20, "incorrect deep anchor");
    require(p.selectHierarchy(true, 120, pixels / 4, bpp * 4, true) &&
            p.longGroup == &pf::Policy::coherent && p.seedReduction() == 15, "HD motion alignment ignored");
    require(p.targetQ(2, 4, 0, false) == 248 && p.targetQ(4, 4, 0, true) == 269, "wrong extended layers");
    require(p.selectHierarchy(true, 120, pixels / 4, bpp * 4, false) && !p.longGroup,
            "unpredictable HD motion used distant references");
    require(!p.selectHierarchy(true, 120, pixels / 4, bpp * 8, true), "high rate changed hierarchy");
    p.movement = 0.0;
    require(!p.selectHierarchy(true, 120, pixels, bpp) && !p.longGroup, "deep hierarchy leaked across shot");
}

}  // namespace

int main(int argc, char **) {
    checkLayers();
    checkLongGroups();
    pf::RateControl rate(4000, 50, 2., 1920, 1080);
    const pf::Activity pan{6.4, 3.8, .05, 6.3};
    const int initial = rate.key(pan, 1.0, 24, true, true) - 12;
    require(rate.retryKey(80000, initial, 24, 0) == initial, "short key ceiling boosted a cheap key");
    require(rate.retryKey(205000, initial, 24, 0) > initial, "short key consumed interval");
    require(rate.retryKey(205000, initial, 24, 2) == initial, "unbounded key re-encode");
    rate.key(pan, 1.0, 24, true, false);
    require(rate.retryKey(205000, initial, 24, 0) == initial, "changed baseline rate behavior");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    checkColorPriority(stream);
    // A 65-pixel pan is exact on the samples used by the refinement.
    // Its neighbour at 64 is one intensity level off on a single pixel.
    // Packing the distance into too few bits used to select that neighbour.
    {
        constexpr int w = 128, h = 32;
        std::vector<uint8_t> src(w * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                src[y * w + x] = uint8_t(35 * (x / 2) + 71 * y + 7 * (x / 2) * y);
        src[4 * w + 68] = 100;
        src[4 * w + 69] = 101;
        auto moved = src;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < 32; ++x)
                moved[y * w + x] = src[y * w + 65 + (x & ~1)];
        pf::Forecast panForecast;
        pf::ForecastSample stats{};
        check(panForecast.measure(src.data(), moved.data(), w, h, stream, stats));
        require(stats.residual == 0 && stats.motion == 65.0 / 4, "large pan broke SAD ordering");
    }

    pf::DependencyMap graph;
    const uint8_t *none[3]{};
    require(graph.analyze(nullptr, 2, 2, 64, 64, 64, stream) == cudaErrorInvalidValue, "null array accepted");
    require(graph.analyze(none, 2, 2, 64, 64, 64, stream) == cudaErrorInvalidValue, "null frame accepted");
    require(graph.analyze(none, 33, 33, 64, 64, 64, stream) == cudaErrorInvalidValue, "oversize group accepted");
    require(graph.analyze(none, 2, 65, 64, 64, 64, stream) == cudaErrorInvalidValue, "oversize horizon accepted");
    const int cases[][4] = {{8, 8, 2, 2},       {24, 40, 3, 5},     {64, 64, 8, 16},
                            {88, 56, 7, 9},    {136, 72, 16, 16},  {128, 144, 31, 62},
                            {320, 240, 32, 64}, {392, 152, 15, 23}, {1920, 1080, 8, 16},
                            {3840, 2160, 8, 16}, {320, 240, 5, 5}};
    // Any argument selects a small subset for compute-sanitizer.
    for (const auto &c : cases) {
        if (argc > 1 && c[0] > 136) continue;
        run(graph, stream, c[0], c[1], c[2], c[3]);
    }
    check(cudaStreamDestroy(stream));
    return 0;
}
