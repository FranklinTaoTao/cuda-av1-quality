"""Extra bitstream, piped-input and rate-control regression tests.

Run python tests/check_video.py path/to/av1gpu-video. Requires NumPy and an
ffmpeg with libdav1d on PATH. No external footage or network is required.
"""
import hashlib
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

import numpy as np

from check_pframes import synth


def ivf(path, w, h, frames):
    payload = 0
    with path.open("rb") as src:
        header = struct.unpack("<4sHH4sHHIIII", src.read(32))
        assert header[:9] == (b"DKIF", 0, 32, b"AV01", w, h, 50, 1, frames), header
        for i in range(frames):
            length, pts = struct.unpack("<IQ", src.read(12))
            assert length and pts == i, (i, pts)
            assert len(src.read(length)) == length
            payload += length
        assert src.read(1) == b""
    return payload


def run(binary, folder, w, h, raw, extra, use_pipe=True, host=False):
    fs = w * h * 3 // 2
    frames = len(raw) // fs
    assert frames * fs == len(raw)
    dest = folder / "video.ivf"
    recon = folder / "recon.yuv"
    env = {k: v for k, v in os.environ.items() if not k.startswith("AV1GPU_")}
    env["AV1GPU_DUMP_RECON"] = "recon.yuv"
    if host:
        env["AV1GPU_PF_HOST_TMVP"] = "1"
    cmd = [binary, str(w), str(h), "50", "1", dest.name, "--pframes", "--persistent-cdf", *extra]
    if use_pipe:
        sp.run(cmd, cwd=folder, input=raw, env=env, check=True)
    else:
        source = folder / "source.yuv"
        source.write_bytes(raw)
        with source.open("rb") as src:
            sp.run(cmd, cwd=folder, stdin=src, env=env, check=True)
    size = ivf(dest, w, h, frames)
    decoded = sp.check_output(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror",
                               "-c:v", "libdav1d", "-i", str(dest), "-pix_fmt", "yuv420p",
                               "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    assert len(decoded) == len(raw), (len(decoded), len(raw))
    actual = recon.read_bytes()
    if decoded != actual:
        assert len(decoded) == len(actual), (len(decoded), len(actual))
        i = next(i for i, (x, y) in enumerate(zip(decoded, actual)) if x != y)
        raise AssertionError(f"Decoder mismatch at frame {i // fs} byte {i % fs} with {extra}")
    print(f"{w}x{h}, {frames} frames, {size} bytes, matches dav1d, {extra}", flush=True)
    return hashlib.sha256(dest.read_bytes()).digest(), size * 8 * 50 / frames / 1000


def main(binary):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        w, h = 360, 200
        fs = w * h * 3 // 2
        action = synth(w, h, 149)
        # A sudden cut, a flat picture and an abrupt transition back to motion.
        flat = bytes([16]) * (w * h) + bytes([128]) * (w * h // 2)
        mixed = action[:18 * fs] + flat * 8 + action[26 * fs:43 * fs]
        for n in [1, 2, 3, 7, 8, 9, 16, 17, 23, 24, 25, 32, 33]:
            run(binary, d, w, h, action[:n * fs], ["--bitrate", "700", "--keyint", "17"])
        for preset in ["fast", "balanced", "quality", "legacy"]:
            run(binary, d, w, h, mixed, ["--pf-preset", preset, "--qindex", "95", "--pf-gop", "7"])
        for opt in [
            ["--pf-tf-frames", "0", "--pf-gop", "1"],
            ["--pf-refs", "3", "--pf-tiles", "1", "1", "--pf-gop", "16"],
            ["--pf-gpu-entropy", "--pf-tiles", "1", "0"],
            ["--pf-cpu-entropy", "--pf-tiles", "0", "1"],
            ["--pf-no-tmvp", "--pf-no-rect4", "--pf-no-8x8"],
            ["--pf-aq", "--pf-refs", "3", "--pf-tiles", "1", "1"],
            ["--pf-aq", "--pf-cpu-entropy", "--pf-no-rect", "--pf-preset", "quality"],
            ["--pf-aq", "--pf-gpu-entropy", "--pf-tf-frames", "8"],
            ["--pf-no-aq", "--keyint", "9", "--pf-gop", "4"],
            ["--pf-aq", "--keyint", "1"],
            ["--pf-preset", "fast", "--pf-tf-frames", "8", "--keyint", "6"],
            ["--pf-preset", "quality", "--keyint", "11", "--pf-refs", "3"],
        ]:
            run(binary, d, w, h, mixed, ["--pf-high-precision", "--bitrate", "900", *opt])
        # Cross the order-hint wrap, comparing file / pipe input and both TMVP paths.
        for precision in ["--pf-high-precision", "--pf-quarter-pel"]:
            opts = ["--bitrate", "1200", "--keyint", "149", "--pf-refs", "3", precision]
            gpu, rate = run(binary, d, w, h, action, opts)
            host, _ = run(binary, d, w, h, action, opts, use_pipe=False, host=True)
            assert gpu == host, "GPU and host TMVP streams differ"
            assert 0.85 < rate / 1200 < 1.15, f"unexpected rate {rate:g} kbps"
        # Width 4104 needs at least two tile columns. Exercise the default
        # and a user-selected layout without a large pixel count.
        for width, opts in [(4096, []), (4104, []), (4104, ["--pf-tiles", "2", "0"])]:
            run(binary, d, width, 64, synth(width, 64, 3),
                ["--pf-gop", "1", "--pf-scene-cut", "0", *opts])
        # Invalid layouts must be rejected before the destination is opened.
        for width, height, cols, rows in [(4104, 64, 0, 0), (4096, 2312, 0, 0), (1024, 1024, 4, 4)]:
            target = d / "invalid-tiles.ivf"
            target.write_bytes(b"keep")
            p = sp.run([binary, str(width), str(height), "50", "1", target.name, "--pframes",
                        "--pf-tiles", str(cols), str(rows)], input=b"", cwd=d, capture_output=True)
            assert p.returncode == 2 and b"tile layout" in p.stderr and target.read_bytes() == b"keep", p
        # The CLI must reject invalid values and incomplete source pictures.
        for opts in [["--bitrate", "nan"], ["--bitrate", "500k"], ["--rc-buffer", "1s"],
                     ["--pf-preset", "invalid"], ["--pf-gop", "0"], ["--pf-gop", "4x"],
                     ["--pf-refs", "4"], ["--pf-tiles", "7", "0"], []]:
            p = sp.run([binary, str(w), str(h), "50", "1", "bad.ivf", "--pframes", *opts],
                       input=action[:fs if opts else fs - 1], cwd=d, capture_output=True)
            assert p.returncode == 2, (p.returncode, opts, p.stderr[-500:])
        print("Video regression tests passed.")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
