#pragma once

// Check the chosen partition after both its motion and intra decisions are
// known. MVs are in eighth samples. Two legal MVs can still have a difference
// larger than the signed magnitude that an AV1 NEWMV symbol can express.
struct MotionRepair {
    Frame f;
    BlockInfo *grid;
    uint32_t *intra;
    uint8_t *recon;
    int16_t *levels;
};

AV1G_HDI bool largeMotion(Mv v) {
    return pft2::iabs(v.row) > 8192 || pft2::iabs(v.col) > 8192;
}

AV1G_HDI bool canSignalMotion(pft2::TileCoder &t, const pft2::BlockEntry &e, const BlockInfo &b) {
    t.curOrder = e.order;
    const auto rp = t.blockRefs(b);
    pft2::TileCoder::Stack s;
    t.findMvStack(s, e.r, e.c, 1 << (e.lw - 2), 1 << (e.lh - 2), rp);
    // The first NEWMV option can express either list in nearly all cases.
    if (t.fitsMvDiff(b.mv, s.mv[0][0]) && (!rp.compound || t.fitsMvDiff(b.mv2, s.mv[0][1]))) return true;
    // Check every legal DRL index, including mixed modes and GLOBALMV.
    t.setParallelMvCtx(s);
    const int first = rp.compound ? pft2::NEAREST_NEARESTMV : pft2::NEARESTMV;
    const int last = rp.compound ? pft2::NEW_NEWMV : pft2::NEWMV;
    Mv target[2] = {b.mv, b.mv2}, pred[2];
    for (int mode = first; mode <= last; ++mode)
        for (int k = t.firstMvIdx(mode); k <= t.lastMvIdx(s, mode); ++k)
            if (t.modeCost(s, rp.compound, mode, k, target, pred) >= 0.f) return true;
    return false;
}

// No predictor on either list can represent this block. Prefer ordinary
// intra DC so that the real residual and the regular intra reconstruction
// are used. Intra reconstruction writes an entire block to tightly
// packed planes. On partial blocks, or when intra is disabled, copy
// only the visible part of the identity GLOBALMV prediction on LAST.
AV1G_HDI void repairMotion(pft2::TileCoder &t, const pft2::BlockEntry &e, const MotionRepair &r) {
    const int stride = t.fs->gcols, pos = (e.r >> 1) * stride + (e.c >> 1);
    BlockInfo b = r.grid[pos];
    const int x0 = e.c * 4, y0 = e.r * 4;
    if (r.intra && x0 + (1 << e.lw) <= r.f.w && y0 + (1 << e.lh) <= r.f.h) {
        // Same packing as intraDecide, DC on all planes and neutral CfL.
        r.intra[pos] = 1u | (16u << 19) | (16u << 25);
        b.intra = 1;
    } else {
        b.ref = b.intra = b.txSplit = b.filter = 0;
        b.skip = 1;
        b.mv = b.mv2 = Mv{};
        b.txTypes = 0;
        const int x1 = pft2::imin(r.f.w, x0 + (1 << e.lw)), y1 = pft2::imin(r.f.h, y0 + (1 << e.lh));
        for (int y = y0; y < y1; y += 8)
            for (int x = x0; x < x1; x += 8) r.grid[(y >> 3) * stride + (x >> 3)] = b;
        // Prediction data is tightly packed. Coefficients use aligned planes.
        size_t image = 0, levels = 0;
        for (int plane = 0; plane < 3; ++plane) {
            const int sub = plane > 0, w = r.f.w >> sub, aw = r.f.aw >> sub;
            for (int y = y0 >> sub; y < (y1 >> sub); ++y)
                for (int x = x0 >> sub; x < (x1 >> sub); ++x) {
                    const size_t at = image + size_t(y) * w + x;
                    r.recon[at] = r.f.ref[0][at];
                    r.levels[levels + size_t(y) * aw + x] = 0;
                }
            image += size_t(w) * (r.f.h >> sub);
            levels += size_t(aw) * (r.f.ah >> sub);
        }
    }
    t.curOrder = e.order;
    t.fillModeInfo(e.r, e.c, e.lw, e.lh, b);
}
