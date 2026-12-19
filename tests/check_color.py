"""Check the converter's pre-encode samples with FFmpeg alone, without a GPU."""
from pathlib import Path
import runpy
import struct
import subprocess as sp
import sys
from types import SimpleNamespace


def main(wrapper):
    settings = runpy.run_path(str(wrapper))["settings"]
    args = SimpleNamespace(fps=None, input_range="auto")

    def convert(raw, fmt, rng, transfer, matrix, size=16, primaries="bt709"):
        stream = dict(width=size, height=size, avg_frame_rate="24", pix_fmt=fmt,
                      color_range=rng, color_transfer=transfer, color_space=matrix,
                      color_primaries=primaries)
        w, h, _, graph = settings(stream, args)
        tags = f"setparams=range={rng}:color_trc={transfer}:colorspace={matrix}"
        if primaries:
            tags += f":color_primaries={primaries}"
        frames = sp.check_output([
            "ffmpeg", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", fmt,
            "-s", f"{size}x{size}", "-r", "24", "-i", "-", "-vf", f"{tags},{graph}",
            "-color_range", "pc", "-colorspace", "bt709", "-fps_mode", "passthrough",
            "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"
        ], input=raw * 2, timeout=30)
        assert (w, h) == (16, 16) and len(frames) == 2 * 384, (w, h, len(frames))
        return frames[:384]

    # Limited-range gray and FCC red from issue #1. Allow small rounding
    # differences between FFmpeg builds when expanding to full range.
    for transfer, matrix, source, expected in [
        ("linear", "bt709", (126, 128, 128), (180, 128, 128)),
        ("bt709", "fcc", (81, 90, 240), (54, 99, 254)),
    ]:
        y, u, v = source
        raw = bytes([y]) * 256 + bytes([u]) * 64 + bytes([v]) * 64
        frame = convert(raw, "yuv420p", "tv", transfer, matrix)
        actual = frame[0], frame[256], frame[320]
        assert max(abs(a - b) for a, b in zip(actual, expected)) <= 2, (transfer, matrix, actual)

    # Each RGB channel is 0 or 1, so the transfer curve preserves it. Mixing
    # the red and green chroma before applying the curve changes both lumas.
    stripes = bytes((255, 0, 0, 0, 255, 0)) * 128
    linear = convert(stripes, "rgb24", "pc", "linear", "gbr")
    control = convert(stripes, "rgb24", "pc", "bt709", "gbr")
    assert max(abs(a - b) for a, b in zip(linear[:256], control[:256])) <= 2, (list(linear[:2]), list(control[:2]))

    # A 10-bit ramp near black should retain its steps through the linear
    # segment of the BT.709 transfer function, whose slope is 4.5.
    ramp = struct.pack("<768H", *(list(range(16)) * 16 + [512] * 512))
    row = convert(ramp, "yuv444p10le", "pc", "linear", "bt709")[:16]
    assert all(abs(y - 4.5 * x * 255 / 1023) < 1.5 for x, y in enumerate(row)), list(row)

    # Padding must keep the final source column and supply even dimensions
    # to the colorspace filter, including when primaries are unspecified.
    white = bytes([255]) * (15 * 15 * 3)
    padded = convert(white, "rgb24", "pc", "linear", "gbr", size=15, primaries=None)
    assert padded[14] >= 253 and padded[15] <= 2 and max(padded[240:256]) <= 2
    print("Color conversion tests passed.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    default = Path(__file__).resolve().parents[1] / "tools" / "encode.py"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
