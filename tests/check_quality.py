"""Verify quality-mode AV1 on source changes and unusual block boundaries.

Run python tests/check_quality.py <av1gpu-video> [--previous <1.1 encoder>]
    [--crowd /path/to/crowd.yuv] [--ffmpeg ffmpeg] [--dual].
The optional 1920x1080 input is the benchmark's first 120 full-range frames
of Crowd Run. It exercises the DCT-only inter transform regression.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from check_pframes import synth


def texture(w, h, n):
    rng = np.random.default_rng(127)
    rows, cols = np.indices((h, w))
    original = rng.integers(0, 256, (h, w), dtype=np.uint8)
    output = bytearray()
    for frame in range(n):
        y = np.roll(original, (frame, frame * 2), axis=(0, 1))
        if frame >= n // 2:
            y = (255 - y).copy()
        for k in range(4):
            x0, y0 = (frame * (9 + k) + w * k // 3) % w, (h * k // 3 + 7 * frame) % h
            end = (slice(y0, y0 + 72), slice(x0, x0 + 91))
            y[end] = (rows[end] * (k + 1) + cols[end] * 3 + frame * 17) % 256
        y = ((y.astype(np.uint16) + np.roll(y, 1, axis=0).astype(np.uint16)) // 2).astype(np.uint8)
        u = (32 + y[::2, ::2] // 2).astype(np.uint8)
        v = (240 - y[1::2, 1::2] // 2).astype(np.uint8)
        output.extend(y.tobytes() + u.tobytes() + v.tobytes())
    return bytes(output)


def crossing(w, h, n):
    # Large opposing pans with a saturated moving foreground. The partial
    # superblocks and the material on either side of a tile edge are different.
    rng = np.random.default_rng(822)
    y = rng.integers(32, 192, (h // 4, w // 4), dtype=np.uint8)
    y = y.repeat(4, axis=0).repeat(4, axis=1)
    y += rng.integers(0, 32, (h, w), dtype=np.uint8)
    split = h // 2
    for i in range(n):
        frame = np.vstack((np.roll(y[:split], 137 * i, axis=1),
                           np.roll(y[split:], -149 * i, axis=1)))
        u, v = 128 - frame[::2, ::2] // 8, 112 + frame[1::2, 1::2] // 7
        x = ((w - 400) // 2 + i * 19) % (w - 256)
        box = np.s_[split // 2 - 72:split // 2 + 72, x // 2:x // 2 + 128]
        u[box], v[box] = 192, 48
        yield frame.tobytes() + u.tobytes() + v.tobytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sequence_level(stream):
    # IVF, first temporal unit header, TD, sequence OBU with a single-byte
    # size. The writer's Main video header has one operating point and no
    # timing, initial delay or extensions. Its level follows 24 zero bits.
    assert stream[44:47] == b"\x12\x00\x0a" and 4 <= stream[47] < 128
    assert stream[48:51] == bytes(3)
    return stream[51] >> 3


def run(args, name, size, frames, source, extra, *, preset="quality", repeat=False, compare=False,
        fps=(50, 1), expect_group=None):
    w, h = size
    assert len(source) == w * h * 3 // 2 * frames
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out, dump = tmp / "stream.ivf", tmp / "reconstruction.yuv"
        env = {k:v for k,v in os.environ.items() if not k.startswith("AV1GPU_")}
        env["AV1GPU_DUMP_RECON"] = str(dump)
        if expect_group:
            env["AV1GPU_PF_RC_TRACE"] = "1"

        def encode(exe):
            cmd = [exe, str(w), str(h), *map(str, fps), str(out), "--pframes", "--persistent-cdf",
                   "--pf-preset", preset, *extra]
            if compare and args.previous and exe == args.binary:
                # Match 1.1's sRGB sequence tag for byte-exact comparisons.
                cmd.extend(["--transfer", "srgb"])
            proc = subprocess.run(cmd, input=source, env=env, capture_output=True, timeout=300)
            if proc.returncode:
                raise RuntimeError((name, cmd, proc.returncode, proc.stderr[-1500:]))
            if expect_group:
                marker = f"rc group: n {expect_group} ".encode()
                assert marker in proc.stderr, (name, marker, proc.stderr[-2000:])
            stream = out.read_bytes()
            if exe == args.binary:
                stats = json.loads(proc.stderr.splitlines()[-1])
                payload = len(stream) - 32 - 12 * frames
                actual = payload * 8.e-6 * fps[0] / fps[1] / frames
                assert stats["preset"] == preset and stats["frames"] == frames, (name, stats)
                assert stats["output_bytes"] == len(stream) and stats["payload_bytes"] == payload, (name, stats)
                assert abs(stats["payload_mbps"] - actual) < 1.e-6, (name, stats)
                assert 1 <= stats["keyframes"] <= frames and stats["scene_cuts"] < stats["keyframes"], (name, stats)
                assert stats["gpu_ms_scope"] == "keyframes", (name, stats)
            return stream, dump.read_bytes()

        stream, recon = encode(args.binary)
        assert len(recon) == len(source), name
        head = struct.unpack_from("<4sHH4sHHIIII", stream)
        assert head[:9] == (b"DKIF", 0, 32, b"AV01", w, h, *fps, frames), (name, head)
        level = sequence_level(stream)
        expected = {"short": 0, "NTSC-ABR": 4, "tiles": 5, "crossing": 12,
                    "rate-level": 4, "tile-level": 8, "crowd-inter-DCT": 9}
        if name in expected:
            assert level == expected[name], (name, level)
        pos = 32
        for frame in range(frames):
            count, stamp = struct.unpack_from("<IQ", stream, pos)
            assert count > 0 and stamp == frame, (name, frame, stamp)
            pos += count + 12
        assert pos == len(stream), (name, pos)
        decoders = ["libdav1d", "libaom-av1"] if args.dual else ["libdav1d"]
        for decoder in decoders:
            cmd = [args.ffmpeg, "-v", "error", "-xerror", "-nostdin", "-noauto_conversion_filters",
                   "-c:v", decoder, "-i", str(out), "-f", "rawvideo", "-pix_fmt", "yuv420p",
                   "-fps_mode", "passthrough", "-"]
            raw = subprocess.check_output(cmd, timeout=240)
            if raw != recon:
                bad = next((i for i,(x,y) in enumerate(zip(raw, recon)) if x != y), min(len(raw),len(recon)))
                raise AssertionError((name, decoder, "first mismatch", bad, "frame", bad // (w*h*3//2)))
        if repeat:
            assert encode(args.binary) == (stream, recon), (name, "nondeterministic")
        if compare and args.previous:
            previous, old_recon = encode(args.previous)
            # At 448x256p50 the old spatial-only level was 2.0. The new
            # 2.1 tag has the same width. Only those five bits may differ.
            assert (sequence_level(previous), level) == (0, 1), name
            normalized = bytearray(stream)
            normalized[51] &= 7
            assert previous == normalized and old_recon == recon, (name, "control changed")
        print(f"PASS  {name:<20}  {w}x{h}  {frames} frames  {len(stream)} bytes  {digest(stream)[:16]}", flush=True)
        return digest(stream), len(stream)


def check_invalid_options(binary):
    bad = [
        ["--kf-tiles", "nan,1,1"], ["--kf-tiles", "2,1,1!"], ["--kf-tiles", "2,1"],
        ["--pf-tiles", "0", "junk"], ["--pf-tf-frames", "none"], ["--pf-tf-strength", "2x"],
        ["--pf-cut-qoffset", "-2147483648"], ["--pf-qoffset", "4294967296"],
        ["--pf-altref-boost", "8.5"], ["--pf-leaf-offset", "1/2"],
        ["--pf-refine-passes", "x"], ["--pf-square-prune", "2?"], ["--pf-scene-cut", "inf"],
        ["--pf-lambda", "1.5x"], ["--transfer", "pq"],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "invalid.ivf"
        for flags in bad:
            cmd = [binary, "128", "128", "30", "1", dest, "--pframes", *flags]
            child = subprocess.run(cmd, input=b"", capture_output=True, timeout=20)
            assert child.returncode == 2 and not dest.exists(), (cmd, child.returncode, child.stderr)
    print("PASS  invalid numeric options", len(bad), flush=True)


def main(args):
    check_invalid_options(args.binary)
    cases = [
        ("short", (136, 72), 5, ["--bitrate", "400", "--keyint", "3"]),
        ("rate-level", (448, 256), 3, ["--bitrate", "3500"]),
        ("tile-level", (448, 256), 3, ["--bitrate", "720", "--pf-tiles", "3", "0"]),
        ("edge-128", (312, 200), 25, ["--bitrate", "510", "--pf-gop", "7", "--keyint", "18"]),
        ("irregular", (712, 392), 44, ["--bitrate", "1100", "--pf-refs", "3", "--pf-gop", "16"]),
        ("tiles", (776, 552), 25, ["--bitrate", "1200", "--pf-tiles", "1", "1", "--pf-gpu-entropy"]),
        ("entropy", (520, 424), 21, ["--bitrate", "1700", "--pf-cpu-entropy", "--pf-high-precision"]),
        ("no-reference", (640, 360), 19, ["--bitrate", "780", "--pf-no-aq", "--pf-no-tmvp", "--pf-tf-frames", "0"]),
        ("fixed-Q", (960, 544), 27, ["--qindex", "147", "--pf-gop", "16", "--pf-quarter-pel"]),
        ("max-Q", (672, 424), 19, ["--qindex", "247", "--pf-no-rect4"]),
        ("singleton", (648, 368), 10, ["--bitrate", "850", "--pf-gop", "1"]),
        ("no-filters", (656, 384), 13, ["--qindex", "159", "--pf-no-filters"]),
        ("inter-DCT", (704, 416), 21, ["--qindex", "110", "--pf-no-tx-types", "--pf-no-prune"]),
        ("NTSC-ABR", (960, 536), 65, ["--bitrate", "1500", "--keyint", "40", "--pf-refs", "3"]),
    ]
    for name, size, n, extra in cases:
        run(args, name, size, n, texture(*size, n), extra, repeat=name in ("irregular", "tiles", "NTSC-ABR"),
            fps=(30000,1001) if name=="NTSC-ABR" else (50,1))
    # A nearly lossless random field needs more bytes than a raw frame.
    # Thirteen superblocks per side also leave narrow final tiles in a 4x4
    # layout. Equal byte quotas can run out of space on the larger tiles.
    dense = np.random.default_rng(34).integers(0, 256, (3, 1248, 832), dtype=np.uint8).tobytes()
    high = ["--pf-gop", "1", "--pf-qindex", "1", "--qindex", "20", "--pf-no-aq", "--pf-no-filters"]
    for columns in ("0", "2"):
        tile = ["--pf-tiles", columns, columns]
        original = run(args, "dense-" + columns, (832, 832), 3, dense, high + tile)
        assert original[1] > len(dense)
        for backend in ("cpu", "gpu"):
            result = run(args, f"dense-{columns}-{backend}", (832, 832), 3, dense,
                         high + tile + [f"--pf-{backend}-entropy"])
            assert result == original, (backend, columns, "entropy paths disagree")
    # Trigger coarse quantization on a large picture with a non-aligned
    # final superblock row and column. Verify both entropy implementations.
    size = 2824, 1448
    wide = b"".join(crossing(*size, 17))
    run(args, "crossing", size, 17, wide,
        ["--qindex", "205", "--pf-tiles", "1", "1", "--pf-gop", "8", "--pf-cpu-entropy"], repeat=True)
    run(args, "crossing-gpu", size, 17, wide,
        ["--bitrate", "2600", "--pf-refs", "3", "--pf-no-intra", "--pf-gpu-entropy"], repeat=True)
    # Low bits per pixel and moving detail exercise an extra temporal
    # level. A user-selected group of 32 also reaches deeper slot reuse.
    run(args, "long-references", size, 65, b"".join(crossing(*size, 65)),
        ["--bitrate", "2800", "--pf-refs", "3"], repeat=True, expect_group=16)
    run(args, "manual-group", (728, 448), 37, b"".join(crossing(728, 448, 37)),
        ["--bitrate", "640", "--pf-gop", "32", "--pf-high-precision"], expect_group=32)
    run(args, "unrefined", (1048, 536), 15, texture(1048, 536, 15),
        ["--qindex", "223", "--pf-no-mode-refine", "--pf-no-intra", "--pf-no-aq"])
    for preset in ("legacy","fast","balanced"):
        for i, raw in enumerate((synth(448,256,17), texture(448,256,17))):
            opts = ["--qindex","103"] if preset=="legacy" else ["--bitrate","720"]
            run(args, f"{preset}-{i}", (448,256), 17, raw, opts, preset=preset, compare=True)
    if args.crowd:
        size = 1920,1080
        with open(args.crowd,"rb") as f:
            raw = f.read(120*1920*1080*3//2)
        run(args, "crowd-inter-DCT", size, 120, raw, ["--bitrate","4000","--pf-no-tx-types"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--previous")
    parser.add_argument("--crowd")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--dual", action="store_true")
    if not __debug__:
        parser.error("Run with assertions enabled.")
    main(parser.parse_args())
