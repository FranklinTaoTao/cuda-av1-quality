// Single-pass average bitrate control in AV1 payload bits. The controller
// observes complete mini-GOPs, never individual (possibly hidden) frames.
#pragma once

#include "pframe_lookahead.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace pf {

inline double blend(double from, double to, double t) {
    return from + (to - from) * t;
}

inline double motionWeight(const Activity &a) {
    // The local matching residual responds to independent motion, whereas
    // raw frame differences alone would confuse a pan with a busy scene.
    const double r = std::clamp((a.residual - 5.0) / 6.5, 0.0, 1.0);
    const double b = std::clamp((a.busy - 0.08) / 0.38, 0.0, 1.0);
    return 0.6 * r + 0.4 * b;
}

class RateControl {
public:
    RateControl(double kbps, double fps, double seconds, int width, int height)
        : bits_(kbps * 1000.0 / fps), horizon_(std::max(1.0, seconds * fps)),
          pixels_(double(width) * height), trace_(getenv("AV1GPU_PF_RC_TRACE") != nullptr) {}

    double bitsPerPixel() const { return bits_ / pixels_; }

    // Pairs sampled a frame apart give an indication of both fine detail
    // and unpredictable motion. Compare a near group to the *same shot's*
    // upcoming groups. A constant-complexity shot gets a ratio of one.
    void forecast(double now, double average, double confidence, int ahead) {
        const double blendWeight = std::clamp(confidence, 0.0, 1.0);
        expected_ = now;
        horizonScale_ = 0.90;
        strength_ = blendWeight;
        ahead_ = ahead;
        constexpr double reserve = 0.70, correction = 0.45;
        fraction_ = std::clamp(std::exp((now - average) * reserve * 0.026 * blendWeight), 0.55, 1.70);
        correction_ = correction * blendWeight;
        seed_ = blendWeight;
        if (trace_ && blendWeight > 0) std::fprintf(stderr,
            "rc forecast: ahead %d predicted %.2f mean %.2f fraction %.3f\n", ahead, now, average, fraction_);
    }

    // Run after clearing the dynamic forecast. Ignore changes within
    // three percent so small fluctuations do not disturb steady scenes.
    void steadyForecast(double ratio, int ahead) {
        strength_ = 1;
        fraction_ = std::clamp(ratio - std::clamp(ratio - 1., -0.03, 0.03), 0.50, 1.65);
        ahead_ = ahead;
        horizonScale_ = 1.25;
        if (trace_) std::fprintf(stderr, "rc steady: ahead %d fraction %.3f\n", ahead, fraction_);
    }

    // An initial estimate in the anchor picture's Q scale. The previous
    // inter-frame rate is informative at a periodic key, not at a cut.
    int key(const Activity &a, double motion, int distance, bool newScene, bool limitShortKey, int seedReduction = 0) {
        const double t = motionWeight(a);
        const double bpp = bitsPerPixel();
        const double detail = std::clamp(a.detail, 0.0, 13.0);
        const double initial = blend(91.0 + 2.0 * (detail - 6.0),
                                     195.0 + 7.0 * (std::min(motion, 6.0) - 2.5), t);
        const double scale = std::log(0.04 / bpp);
        // A still scene spends a larger fraction of its bytes on the key.
        const double still = std::clamp((1.8 - a.change) / 1.8, 0.0, 1.0);
        double estimate = initial + blend(25.0, 40.0, t) * scale - still * 30.0;
        if (seed_ > 0 && distance >= 24) {
            // A large pan can have high unaligned motion and relatively
            // little residual. Bound its influence on the first group.
            const double proposal = expected_ + 40.0 * scale;
            const double adjust = std::clamp(proposal - estimate, -28.0, 28.0);
            estimate += seed_ * adjust - std::clamp(std::log(fraction_) / 0.026, -12.0, 12.0);
        }
        if (distance < 64) {
            const double shortFactor = blend(18.0 + std::clamp(scale * 3.0, 0.0, 7.0), 12.0, t);
            estimate += std::min(85.0, shortFactor * std::log(64.0 / std::max(1, distance)));
        }
        estimate = std::clamp(estimate, 12.0, 270.0);
        // With very frequent keyframes there may be no full group to
        // measure. Close the loop on the whole previous interval instead.
        keyBudget_ = reserve_ > 0.0 ? bits_ + reserve_ : 0.0;
        // With only a few groups left, a detailed first picture can
        // consume nearly the entire budget before the feedback loop
        // sees its first sample. Apply a ceiling, never a spending floor.
        ceilingOnly_ = limitShortKey && reserve_ == 0 && t <= 0.5 && distance > 18 && distance <= 60;
        if (ceilingOnly_) keyBudget_ = bits_ * (1.0 + 0.60 * (distance - 1));
        if (distance <= 18 && reserve_ == 0) {
            const double ramp = std::clamp((distance - 8.0) / 8.0, 0.0, 1.0);
            const double fraction = blend(0.90 - ramp * 0.12, 0.50, t);
            keyBudget_ = bits_ * (1.0 + fraction * (distance - 1));
            const double x = std::clamp(std::log(keyBudget_ / (pixels_ * 0.04)), -1.5, 3.2);
            const double keyFloor = 225.0 - 24.0 * x - 8.0 * x * std::max(x, 0.0) +
                                    t * (10.0 + 10.0 * x);
            estimate = std::max(estimate, keyFloor + blend(12.0, 32.0, t));
        }
        if (!newScene && distance <= 18 && lastCount_ == distance && intervalBits_ > 0) {
            keyBudget_ = 0;
            const double target = std::clamp(bits_ - debt_ / std::max(double(distance), horizon_ * 0.40),
                                             0.40 * bits_, 1.65 * bits_);
            const double step = std::clamp(std::log(intervalBits_ / (distance * target)) * 32.0, -35.0, 35.0);
            q_ = std::clamp(lastKeyAnchor_ + step, 1.0, 287.0);
            lastRate_ = 0;
        } else if (newScene || !samples_) {
            lastRate_ = 0;
            samples_ = 0;
            slope_ = blend(0.046, 0.026, t);
            // The hierarchy's extra rate pressure at coarse Q also
            // lowers the anchor estimate for the first inter group.
            const double reduction = distance >= 24 ? seed_ * std::max(0., estimate - 209.) * 0.21 : 0.;
            // A deeper hierarchy can afford a finer long-lived anchor.
            q_ = estimate - reduction - seedReduction;
        } else if (reserve_ > 0.0 && distance <= 20) {
            // A terminal periodic key has already been budgeted. The
            // ordinary periodic key is a better predictor than a forecast
            // using one or two frames with almost no evidence of motion.
            q_ = std::clamp(lastKeyAnchor_ + 7.0, 1.0, 295.0);
            lastRate_ = 0;
        } else {
            // Exclude the previous partial group from the periodic key decision.
            q_ = std::clamp(blend(q_, estimate, 0.12), q_ - 8.0, q_ + 8.0);
        }
        if (trace_) std::fprintf(stderr,
            "rc key: change %.2f compensated %.2f busy %.3f texture %.2f motion %.2f mix %.3f seed %.1f q %.1f\n",
            a.change, a.residual, a.busy, a.detail, motion, t, estimate, q_);
        return quantizer();
    }

    // Very short shots can run out of bits on their first picture. Before
    // emitting it, check the actual key cost. A retry reuses its resident
    // input; the selected reconstruction becomes the only inter reference.
    int retryKey(uint64_t bytes, int qindex, int distance, int attempt) {
        if (attempt >= 2 || !keyBudget_ || (distance > 20 && !ceilingOnly_) || !bytes) return qindex;
        const double ratio = (8.0 * bytes) / keyBudget_;
        const double lower = distance <= 8 || reserve_ > 0 ? 0.958 : 0.80;
        if (ratio > 1.045 || (!ceilingOnly_ && ratio < lower)) {
            const double slope = 0.011 + std::max(0, qindex - 100) * 0.00010 +
                                 std::max(0, qindex - 212) * 0.00052;
            const int step = std::clamp(int(std::lround(std::log(ratio) / slope)), -36, 50);
            const int next = std::clamp(qindex + step, 1, 255);
            if (ceilingOnly_) q_ = std::clamp(q_ + (next - qindex), 1., 287.);
            if (trace_ && next != qindex) std::fprintf(stderr,
                "rc key retry: ratio %.3f q %d -> %d\n", ratio, qindex, next);
            return next;
        }
        return qindex;
    }

    // Amortize exactly the extra bits of this key over its interval. They
    // must not distort the inter-frame model or cause a quality dip after
    // every key. If the interval is cut short the outstanding amount becomes
    // ordinary debt, repaid at a bounded rate.
    void noteKey(uint64_t bytes, int distance) {
        reserve_ = 0.0;
        lastKeyAnchor_ = q_;
        lastKeyBits_ = 8.0 * bytes;
        intervalBits_ = lastKeyBits_;
        lastCount_ = 1;
        const double extra = 8.0 * bytes - bits_;
        debt_ += extra;
        tax_ = std::clamp(extra / std::max(1, distance - 1), -0.2 * bits_, 0.75 * bits_);
        taxLeft_ = tax_ * (distance - 1);
        if (trace_) std::fprintf(stderr, "rc key: %llu bytes, tax %.3f\n",
                                static_cast<unsigned long long>(bytes), tax_ / bits_);
    }

    int next(int count, int remaining, int untilKey) {
        // remaining is zero for an open-ended stream. A final partial
        // interval becomes known when the existing lookahead encounters EOF.
        double span = std::max(double(count), horizon_ * 0.55);
        if (strength_ > 0) span = std::max(span, std::min(horizon_ * horizonScale_, double(ahead_)));
        double target = bits_ - tax_ - (debt_ - taxLeft_) / span;
        if (remaining > 0) {
            const int tail = std::max(0, remaining - untilKey);
            if (tail == 0) {
                // EOF may turn an assumed full-length interval into a
                // shorter one. Account for the actual outstanding debt.
                if (remaining <= span) target = bits_ - debt_ / remaining;
            } else if (tail <= 20 && untilKey >= count) {
                // A mandatory final key with few dependent pictures cannot
                // repay its excess alone. Reserve a share from this interval.
                const double reserve = std::max(0.0, 0.86 * lastKeyBits_ - bits_ * (1.0 + 0.4 * (tail - 1)));
                reserve_ = reserve;
                if (reserve_ > 0) target = bits_ - (debt_ + reserve_) / untilKey;
            }
        }
        if (remaining == 0 || remaining > count)
            target *= fraction_;
        goal_ = std::clamp(target, bits_ * (keyBudget_ > 0 ? 0.12 : 0.25), bits_ * 1.65);
        if (lastRate_ > 0.0) {
            const double gain = samples_ <= 1 || (remaining > 0 && remaining <= count * 2) ? 0.86 : 0.68;
            const double prediction = lastStrength_ > 0 ? correction_ * std::clamp(expected_ - previous_, -16., 16.) : 0;
            const double step = gain * std::log(lastRate_ / goal_) / slope_ + prediction;
            const double limit = samples_ <= 1 ? 52.0 : 24.0;
            q_ = std::clamp(q_ + std::clamp(step, -limit, limit), 1.0, 315.0);
        }
        return quantizer();
    }

    void observe(int count, uint64_t bytes, int q, bool partial) {
        const double bits = 8.0 * bytes;
        previous_ = expected_;
        // Only the motion-compensated forecast predicts an absolute Q.
        // A relative steady-scene budget cannot seed the next Q change.
        lastStrength_ = seed_;
        intervalBits_ += bits;
        lastCount_ += count;
        debt_ += bits - bits_ * count;
        taxLeft_ -= tax_ * count;
        const double rate = bits / count;
        if (trace_) std::fprintf(stderr,
            "rc group: n %d q %d goal %.1f rate %.1f slope %.4f debt %.2f%s\n",
            count, q, goal_, rate, slope_, (debt_ - taxLeft_) / bits_, partial ? " partial" : "");
        if (partial && samples_) {
            lastRate_ = 0;
            return;
        }
        // Log rate varies approximately linearly over small Q changes. Only
        // learn from meaningful changes in the expected direction.
        if (lastRate_ > 0.0 && std::abs(q - lastQ_) >= 4) {
            const double k = std::log(lastRate_ / rate) / (q - lastQ_);
            if (k >= 0.012 && k <= 0.090) slope_ = blend(slope_, k, 0.30);
        }
        lastQ_ = q;
        lastRate_ = rate;
        ++samples_;
    }

private:
    int quantizer() const { return int(std::lround(q_)); }
    double bits_, horizon_, pixels_;
    double expected_ = 0, previous_ = 0, fraction_ = 1;
    double strength_ = 0, lastStrength_ = 0, correction_ = 0, seed_ = 0;
    int ahead_ = 0;
    double horizonScale_ = 0.90;
    bool trace_;
    double q_ = 100, lastRate_ = 0, slope_ = 0.035, intervalBits_ = 0;
    int lastCount_ = 0;
    double reserve_ = 0, keyBudget_ = 0;
    bool ceilingOnly_ = false;
    double lastKeyAnchor_ = 0, lastKeyBits_ = 0;
    double debt_ = 0, tax_ = 0, taxLeft_ = 0, goal_ = 0;
    int lastQ_ = 0;
    uint64_t samples_ = 0;
};

}  // namespace pf
