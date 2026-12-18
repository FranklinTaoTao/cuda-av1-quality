#pragma once

#include "internal.h"

#include <algorithm>
#include <cstdint>

// Main profile, main tier. AV1 Annex A.3
// https://aomediacodec.github.io/av1-spec/#levels
// IVF supplies a display clock, not a decoder removal schedule. Select a
// nominal level for the requested rate. This is not a buffer-model test.
struct GpVideoLevel {
    int fpsNum, fpsDen;
    double targetKbps;  // zero for fixed quantizer
    bool allowOverlay;
    int maxGroup = 1;

    // The first key, scene-cut keys and inter pictures may use different
    // uniform grids. Their first tile is largest and the last is cropped.
    unsigned maxTiles = 0, maxCols = 0;
    uint64_t largestTile = 0;
    bool valid = true;

    void include(unsigned w, unsigned h, const av1g::TileInfo &tiles) {
        if (!tiles.cols || tiles.cols > 64 || !tiles.rows || tiles.rows > 64 ||
            w < tiles.miColStarts[tiles.cols - 1] * 4 + 8 ||
            h < tiles.miRowStarts[tiles.rows - 1] * 4 + 8) {
            valid = false;
            return;
        }
        maxTiles = std::max(maxTiles, tiles.cols * tiles.rows);
        maxCols = std::max(maxCols, tiles.cols);
        largestTile = std::max(largestTile, uint64_t(tiles.miColStarts[1]) * tiles.miRowStarts[1] * 16);
    }

    // Mirror the lossy keyframe layout in pipeline.cpp, including its
    // fallback to the minimum legal grid when the requested split fails.
    void includeLayout(unsigned w, unsigned h, float tileMinMp = 0, int cols = 0, int rows = 0) {
        av1g::TileInfo base{}, extra{};
        if (!av1g::compute_tiles(w, h, -1, -1, base)) {
            valid = false;
            return;
        }
        const bool split = tileMinMp > 0 && double(w) * h >= tileMinMp * 1.e6 &&
            av1g::compute_tiles(w, h, std::max(base.colsLog2, cols), std::max(base.rowsLog2, rows), extra);
        include(w, h, split ? extra : base);
    }

    int choose(unsigned w, unsigned h, const av1g::TileInfo &key) const {
        GpVideoLevel all = *this;
        all.include(w, h, key);
        if (!all.valid || fpsNum <= 0 || fpsDen <= 0 || !(targetKbps >= 0)) return 31;

        // A hidden reference replaces its eventual display decode:
        // show_existing_frame costs no decode or counted frame header.
        // Legacy filtering may instead code one extra overlay for each
        // group of at least two display pictures. Bound that case by 3/2.
        const uint64_t num = uint64_t(fpsNum) * (allowOverlay ? 3 : 2);
        const uint64_t den = uint64_t(fpsDen) * 2;
        // A one-second window of temporal units can end with hidden
        // references still awaiting display. The midpoint recursion
        // queues at most one per level of the reference pyramid.
        uint64_t headers = (num + den - 1) / den;
        for (int n = maxGroup; n > 1; n /= 2) ++headers;
        if (headers > 300 || all.largestTile * headers > 588251136) return 31;
        // At most MaxTiles * 120 tiles per second. Fold that constraint
        // into the existing picture-size, tile-count and tile-column test.
        const int capacity = int((all.maxTiles * headers + 119) / 120);
        const int minimum = av1g::choose_level(w, h, std::max(int(all.maxTiles), capacity), int(all.maxCols));
        if (minimum == 31) return 31;

        // Divide before comparing: the 6.3 decode limit times a large
        // denominator can overflow even uint64_t. The spatial check above
        // bounds the picture at 35,651,584 luma samples.
        const uint64_t area = uint64_t(w) * h;
        const uint64_t display = (area * fpsNum + fpsDen - 1) / fpsDen;
        const uint64_t decode = (area * num + den - 1) / den;
        struct Limit {
            int index;
            uint64_t display, decode;
            int kbps;
        };
        static constexpr Limit limits[] = {
            { 0,    4423680,    5529600,   1500}, { 1,    8363520,   10454400,   3000},
            { 4,   19975680,   24969600,   6000}, { 5,   31950720,   39938400,  10000},
            { 8,   70778880,   77856768,  12000}, { 9,  141557760,  155713536,  20000},
            {12,  267386880,  273715200,  30000}, {13,  534773760,  547430400,  40000},
            {14, 1069547520, 1094860800,  60000}, {15, 1069547520, 1176502272,  60000},
            {16, 1069547520, 1176502272,  60000}, {17, 2139095040, 2189721600, 100000},
            {18, 4278190080, 4379443200, 160000}, {19, 4278190080, 4706009088, 160000},
        };
        for (const auto &limit : limits) {
            if (limit.index >= minimum && headers <= (limit.index < 8 ? 150 : 300) &&
                display <= limit.display && decode <= limit.decode && targetKbps <= limit.kbps)
                return limit.index;
        }
        return 31;
    }
};
