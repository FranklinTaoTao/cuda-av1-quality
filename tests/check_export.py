"""Test the local file converter with synthetic media, FFmpeg and the compiled binary."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(binary, wrapper):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AV1GPU_")}
    with tempfile.TemporaryDirectory(prefix="av1-export-") as tmp:
        work = Path(tmp) / "视频 folder"
        work.mkdir()

        def run(cmd, success=True, **kwargs):
            p = sp.run(cmd, cwd=work, env=env, capture_output=True, timeout=150, **kwargs)
            if (p.returncode == 0) != success:
                raise RuntimeError((cmd, p.returncode, p.stdout[-1000:], p.stderr[-1000:]))
            return p.stdout

        def inspect(name):
            data = run(["ffprobe", "-v", "error", "-show_streams", "-count_frames", "-of", "json", name])
            return json.loads(data)["streams"]

        converter = [sys.executable, "-X", "utf8", str(wrapper), "--encoder", str(binary)]
        ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
        src = "复杂 sample.mkv"
        run([*ffmpeg, "-f", "lavfi", "-i", "testsrc2=size=426x238:rate=30000/1001:d=2",
             "-f", "lavfi", "-i", "sine=frequency=540:sample_rate=48000:d=2",
             "-map", "0:v", "-map", "1:a", "-map", "1:a",
             "-c:v", "ffv1", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
             "-c:a", "pcm_s16le", src])
        original = digest(work / src)
        cases = [
            (None, ["--mbps", "1"], "pcm_s16le", 60),
            ("export.mp4", ["--qindex", "98", "--audio", "aac", "--preset", "fast"], "aac", 60),
            ("export.ivf", ["--fps", "25", "--mbps", "2", "--precision", "eighth"], None, 50),
            ("silent.mkv", ["--audio", "none", "--precision", "quarter"], None, 60),
        ]
        for dest, flags, audio, n in cases:
            path = dest or "复杂 sample.av1.mkv"
            command = [*converter, src, *([dest] if dest else []), "--verify", *flags]
            run(command)
            streams = inspect(path)
            video = streams[0]
            assert (video["codec_name"], video["width"], video["height"]) == ("av1", 432, 240)
            assert (video["color_range"], video["color_space"], video["pix_fmt"]) == ("pc", "bt709", "yuv420p")
            assert (video["color_transfer"], video["color_primaries"]) == ("bt709", "bt709")
            assert int(video["nb_read_frames"]) == n
            assert [s["codec_name"] for s in streams[1:]] == ([audio] * 2 if audio else [])
            before = digest(work / path)
            run(command, success=False)
            assert digest(work / path) == before
            print("Verified", path, n, "frames and", len(streams)-1, "audio tracks", flush=True)
        run([*ffmpeg, "-f", "lavfi", "-i", "testsrc2=s=320x192:r=24:d=1",
             "-vf", "format=yuv444p,crop=319:191:0:0", "-c:v", "ffv1", "odd.mkv"])
        run([*converter, "odd.mkv", "padded.mkv", "--verify", "--qindex", "104"])
        padded = inspect("padded.mkv")[0]
        assert (padded["width"], padded["height"], int(padded["nb_read_frames"])) == (320, 192, 24)
        # The file wrapper must pass the exact same samples as the raw-video CLI
        # for a correctly tagged, aligned, lossless 4:2:0 source.
        run([*ffmpeg, "-f", "lavfi", "-i", "testsrc2=s=320x192:r=24:d=1",
             "-vf", "scale=in_range=tv:out_range=pc,format=yuv420p",
             "-color_range", "pc", "-colorspace", "bt709", "-c:v", "ffv1", "aligned.mkv"])
        raw = run([*ffmpeg, "-i", "aligned.mkv", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
        assert len(raw) == 24 * 320 * 192 * 3 // 2
        for preset in ("quality", "balanced"):
            direct = f"direct-{preset}.ivf"
            wrapped = f"wrapped-{preset}.ivf"
            run([str(binary), "320", "192", "24", "1", direct, "--pframes", "--persistent-cdf",
                 "--pf-preset", preset, "--keyint", "120", "--bitrate", "500"], input=raw)
            flags = [] if preset == "quality" else ["--preset", preset]
            run([*converter, "aligned.mkv", wrapped, "--verify", "--mbps", "0.5", *flags])
            assert digest(work / direct) == digest(work / wrapped), preset
            print("Verified exact full-range passthrough", preset, flush=True)
        run([*ffmpeg, "-i", "aligned.mkv", "-vf",
             "setparams=color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709",
             "-c:v", "ffv1", "srgb.mkv"])
        run([*converter, "srgb.mkv", "srgb.ivf", "--verify"])
        srgb = inspect("srgb.ivf")[0]
        assert srgb["color_transfer"] == "iec61966-2-1" and srgb["color_range"] == "pc"
        # An MP4 edit list can silently discard leading audio if the new
        # video origin is forced to zero. Preserve the quarter-second lead.
        (work / "chapters.txt").write_text(
            ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Marker\n", encoding="utf-8")
        run([*ffmpeg, "-itsoffset", "0.25", "-i", "aligned.mkv", "-i", src, "-f", "ffmetadata",
             "-i", "chapters.txt", "-map", "0:v", "-map", "1:a:0", "-map_chapters", "2",
             "-c", "copy", "audio-first.mkv"])
        for name, options in (("audio-first.mkv", []), ("shift.mp4", ["--audio", "aac"]),
                              ("shift.mkv", [])):
            if name != "audio-first.mkv":
                run([*converter, "audio-first.mkv", name, "--verify", *options])
            probe = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", name]))
            vid, aud = probe["streams"][:2]
            assert abs(float(vid["start_time"]) - float(aud["start_time"]) - .25) < .002, (name, vid, aud)
            assert len(probe["chapters"]) == int(name == "audio-first.mkv"), name
        print("Verified MP4 and MKV audio lead and chapter handling", flush=True)
        # Some FFmpeg versions omit primaries and transfer metadata if
        # only codec options are supplied. Check the fixture before use.
        run([*ffmpeg, "-i", "aligned.mkv", "-vf",
             "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc",
             "-c:v", "ffv1", "hdr-tag.mkv"])
        hdr = inspect("hdr-tag.mkv")[0]
        assert hdr["color_primaries"] == "bt2020" and hdr["color_transfer"] == "smpte2084"
        for f, options in [(src, ["--mbps", "0"]), (src, ["--qindex", "999"]), (src, ["--fps", "0"]),
                           ("hdr-tag.mkv", []), ("missing.mp4", [])]:
            run([*converter, f, "bad.mkv", *options], success=False)
            assert not (work / "bad.mkv").exists()
        assert digest(work / src) == original
        assert not any(f.name.startswith(".av1-") for f in work.iterdir())
        print("File export tests passed.")


if __name__ == "__main__":
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "tools" / "encode.py"
    main(Path(sys.argv[1]).resolve(), path.resolve())
