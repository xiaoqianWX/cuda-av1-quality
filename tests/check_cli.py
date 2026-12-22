"""Exercise raw CLI options that affect AV1 headers and Windows output paths."""
from pathlib import Path
import os
import subprocess as sp
import sys
import tempfile


def main(binary):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AV1GPU_")}
    with tempfile.TemporaryDirectory(prefix="av1-cli-") as tmp:
        root = Path(tmp)

        def encode(name, options, raw, w=160, h=120, expected=0):
            cmd = [binary, str(w), str(h), "30", "1", name, *options]
            p = sp.run(cmd, input=raw, cwd=root, env=env, capture_output=True, timeout=90)
            assert p.returncode == expected, (options, p.returncode, p.stderr[-500:])
            return root / name

        # The invalid option must be diagnosed before the destination is opened.
        marker = root / "test2.ivf"
        marker.write_bytes(b"keep")
        encode(marker.name, ["--pframes", "--pf-cut-preset", "bad"], b"", expected=2)
        assert marker.read_bytes() == b"keep"
        if os.name == "nt":
            # Legacy code pages can map superscript 2 to plain 2.
            output = encode("test².ivf", ["--pframes"], bytes([128]) * (64 * 64 * 3 // 2), 64, 64)
            assert marker.read_bytes() == b"keep" and output.read_bytes().startswith(b"DKIF")

        raw = sp.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=30",
                               "-frames:v", "12", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
        for options in [
            ["--pframes", "--grain", "10"],
            ["--pframes", "--grain", "10", "--pf-gop", "4", "--persistent-cdf", "--keyint", "7"],
            ["--inter", "--inter-qindex", "80", "--kf-preset", "slow"],
        ]:
            stream = encode("test.ivf", options, raw)
            for decoder in ("libdav1d", "libaom-av1"):
                cmd = ["ffmpeg", "-v", "error", "-xerror", "-c:v", decoder, "-i", stream,
                       "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
                p = sp.run(cmd, capture_output=True, timeout=30)
                # FFmpeg may log malformed headers yet return all frames and exit 0.
                assert not p.returncode and not p.stderr, (options, decoder, p.stderr[:500])
                assert len(p.stdout) == len(raw), (options, decoder, len(p.stdout))

        # --fast enables extra keyframe tiles at 2 MP. Zero must override that
        # threshold just like a threshold greater than the picture size.
        flat = bytes([128]) * (1920 * 1080 * 3 // 2)

        def tiled(*options):
            return encode("tiles.ivf", ["--pframes", *options], flat, 1920, 1080).read_bytes()

        single = tiled("--fast", "--kf-tiles", "100,0,0")
        assert tiled("--fast") != single
        assert tiled("--fast", "--kf-tiles", "0") == single
        assert tiled("--kf-tiles", "0", "--fast") == single
        print("CLI path, header and keyframe tile checks passed.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    main(Path(sys.argv[1]).resolve(strict=True))
