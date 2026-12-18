#pragma once

#include "pframe.h"
#include "pframe_rate.h"

namespace pf {

enum class Preset { Legacy, Fast, Balanced, Quality };

// Keep the control surface small. The user can still set individual tools
// explicitly, in which case those choices take precedence over these defaults.
struct Policy {
    Preset preset = Preset::Quality;
    bool manualQ = false, manualLambda = false, manualPasses = false;
    bool manualFilter = false, manualGop = false;
    double movement = 0;
    bool highPrecision = false;
    bool predictable = false;
    // Reference quality for mini-GOPs spanning sixteen pictures. The
    // terminal layer has no descendants and is priced separately.
    struct LongGroup {
        int seedReduction, keyDelta, spread;
        int step[4];
        float balance[4], leafBalance;
    };
    inline static constexpr LongGroup coherent{15, 23, 51, {0, 18, 30, 39}, {1.f, 0.94f, 0.92f, 0.98f}, 0.98f};
    inline static constexpr LongGroup constrained{20, 22, 54, {0, 17, 29, 39}, {1.25f, 0.90f, 0.86f, 0.90f}, 0.94f};
    const LongGroup *longGroup = nullptr;
    int anchor = 100, overrideSpread = -1;

    bool automatic() const { return preset != Preset::Legacy && !manualQ; }
    // Lock the hierarchy for one key interval. When the budget cannot
    // sustain a detailed moving reference every eight frames, spread
    // that cost over sixteen. Leave room for three feedback samples.
    bool selectHierarchy(bool plannedAbr, int distance, size_t pixels, double bpp, bool aligned = false) {
        const auto previous = longGroup;
        longGroup = nullptr;
        if (plannedAbr && preset == Preset::Quality && automatic() && !manualGop && overrideSpread < 0 &&
            movement > 0.75 && distance >= 49) {
            if (pixels >= 4000000) {
                if (bpp < 0.016) longGroup = &constrained;
            } else if (aligned && bpp < 0.060) {
                // Extend only where motion compensation recovers a useful
                // share of detail. Irregular motion needs closer references.
                longGroup = &coherent;
            }
        }
        return longGroup != previous;
    }

    int seedReduction() const { return longGroup ? longGroup->seedReduction : 0; }

    int keyDelta() const {
        if (longGroup) return longGroup->keyDelta;
        return int(std::lround(blend(12, preset == Preset::Quality ? 30 : 32, movement)));
    }
    int spread() const {
        if (overrideSpread >= 0) return overrideSpread;
        if (longGroup) return longGroup->spread;
        return int(std::lround(blend(105, 42, movement)));
    }

    void startInterval(const Activity &a) {
        // Avoid charging an extra coded bit per MV component on busy
        // content, where it would displace useful residual coefficients.
        highPrecision = automatic() && preset != Preset::Fast && movement < 0.30 &&
                        anchor <= (preset == Preset::Quality ? 124 : 104);
        predictable = automatic() && a.residual < 5.5 && a.busy < 0.12;
    }

    int neighbors(int requested) const {
        if (manualFilter || preset == Preset::Legacy) return requested;
        if (preset == Preset::Fast) return movement > 0.5 ? 1 : 3;
        if (preset == Preset::Quality) return movement > 0.5 ? 3 : 6;
        return movement > 0.5 ? 2 : 4;
    }

    int groupLength(const Activity &activity, int width, int height) const {
        if (longGroup || activity.change < 0.75) return 16;
        if (movement > 0.60)
            return preset == Preset::Fast || (preset == Preset::Balanced && activity.busy < 0.65) ? 16 : 8;
        // A short chain preserves detail at high rates. At the same
        // rate per picture, a larger raster needs a higher anchor Q.
        const double scale = std::clamp(std::log2(double(width) * height / (1920.0 * 1080)), 0.0, 2.0);
        return movement < 0.30 && anchor <= 88.0 + 14.0 * scale ? 4 : 8;
    }

    int interiorRadius(int depth) const {
        if (!automatic()) return 0;
        if (preset == Preset::Fast) return predictable && depth == 1 ? 1 : 0;
        if (preset == Preset::Balanced && predictable && anchor <= 116) return depth == 1 ? 1 : 0;
        return depth <= 2 ? 2 : 0;
    }

    float strength() const { return float(blend(0.48, 0.65, movement)); }

    int targetQ(int depth, int deepest, int leafOffset, bool leaf) const {
        if (longGroup)
            return anchor + (leaf ? spread() + leafOffset : longGroup->step[std::min(depth, 3)]);
        const double gamma = blend(0.9, 1.35, movement);
        const double position = deepest ? std::clamp(1.0 - double(depth) / deepest, 0.0, 1.0) : 1.0;
        const double step = leaf ? spread() + leafOffset : spread() * (1.0 - std::pow(position, gamma));
        return int(std::lround(anchor + step));
    }

    int layerQ(int depth, int deepest, int leafOffset, bool leaf) const {
        return std::clamp(targetQ(depth, deepest, leafOffset, leaf), 1, 255);
    }

    void apply(Settings &s, int depth, int deepest, bool leaf, int leafOffset,
               bool manualRect, bool manualPrune) const {
        if (preset == Preset::Legacy) return;
        const bool root = depth == 0 && !leaf;
        const int tier = leaf ? 3 : std::min(depth, 2);
        constexpr double dynamicLambda[] = {0.68, 0.72, 0.80, 0.85};
        constexpr double dynamicModeBits[] = {16, 18, 20, 20};
        if (!manualLambda) {
            s.lambdaMul = float(blend(root ? 0.45 : 0.4, dynamicLambda[tier], movement));
            // When several layers hit the syntax ceiling, their pictures
            // still have different value to the following group. Keep the
            // intended rate ordering in the multiplier, with bounded growth.
            const bool hierarchy = preset == Preset::Quality && automatic() && movement > 0.5;
            const int target = hierarchy ? targetQ(depth, deepest, leafOffset, leaf) : anchor;
            if (target > 255) s.lambdaMul *= float(std::exp2(std::min(6.0, (target - 255.0) / 14.0)));
            if (longGroup)
                s.lambdaMul *= leaf ? longGroup->leafBalance : longGroup->balance[std::min(depth, 3)];
        }
        s.modeBits = float(blend(6.0, dynamicModeBits[tier], movement));
        if (!manualPrune && movement > 0.5) s.squarePrune = 0;
        if (movement > 0.5) {
            // Small residual coefficients matter around moving edges.
            s.rnd = 0.48f;
            s.zbin = 0.60f;
            s.motionCost = 0.65f;
            s.jointSearch = preset == Preset::Fast ? 1 : 3;
            s.mvWeight = 0.25f;
            s.screenWeight = preset == Preset::Fast ? 2.0f : 1.2f;
            if (preset != Preset::Fast) s.refTrial = preset == Preset::Quality ? 3 : 1;
            if (preset != Preset::Fast || root) {
                s.aqError = 16.f;
                s.aqTexture = -10.f;
            }
        }
        if (preset == Preset::Quality) {
            s.rd.layer = tier;
            s.rd.coarseGroup = longGroup == &constrained;
            if (movement > 0.5) {
                s.pruneRect = false;
                s.rd.motion = true;
                s.rd.repartition = true;
                s.residualScale = 1.7f;
                // Protect colour detail in reused references. Leave DC
                // untouched and fade the adjustment at finer quantizers.
                if (automatic() && tier < 2) s.uvAcDelta = -std::clamp((anchor - 132) / 11, 0, 7);
            } else if (predictable && !leaf && depth <= 1) {
                // On a pan the upper references carry most of the
                // detail. Correct their modes before optimizing levels.
                s.rd.motion = true;
                s.rd.repartition = true;
                s.residualScale = 1.5f;
            }
            if (!manualPasses) s.modeRefinePasses = root ? 5 : (leaf ? 3 : 4);
            if (predictable && !root) {
                s.rectPartitions = false;
                if (!manualRect) s.intra = false;
                if (!manualPasses) s.modeRefinePasses = 2;
            }
            return;
        }
        if (preset == Preset::Fast) {
            if (!manualPasses) s.modeRefinePasses = root || movement > 0.5 ? 1 : 0;
            s.rectPartitions = false;
            if (!manualRect) s.intra = false;
            if (s.txTypes > 2) s.txTypes = 2;
            s.splitTypes = 2;
            return;
        }
        if (predictable && movement < 0.3) {
            s.rectPartitions = false;
            if (!manualRect) s.intra = false;
            if (!manualPasses) s.modeRefinePasses = leaf ? 0 : 1;
            if (!root) {
                s.txTypes = std::min(2, s.txTypes);
                s.splitTypes = 2;
            }
            return;
        }
        if (!manualPasses) {
            if (movement > 0.5) s.modeRefinePasses = root ? 4 : (leaf ? 2 : 3);
            else s.modeRefinePasses = root ? 2 : 1;
        }
        if (root) s.rect4 = false;
        else {
            // Interior and disposable pictures have two nearby references.
            // Preserve the full square search, including 8x8 inter blocks.
            s.rectPartitions = false;
            if (!manualRect) s.intra = false;
        }
    }
};

}  // namespace pf
