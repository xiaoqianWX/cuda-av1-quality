"""Check the converter's pre-encode samples with FFmpeg alone, without a GPU."""
from pathlib import Path
import runpy
import struct
import subprocess as sp
import sys
from types import SimpleNamespace


def main(wrapper):
    settings = runpy.run_path(str(wrapper))["settings"]

    # A valid SDR transfer does not make out-of-gamut primaries safe.
    # Test the support boundary before any FFmpeg or GPU process is started.
    args = SimpleNamespace(fps=None, input_range="auto")
    stream = dict(width=16, height=16, avg_frame_rate="24", pix_fmt="rgb24",
                  color_range="pc", color_space="gbr", color_transfer="iec61966-2-1")
    for tag in ("smpte431", "smpte432", "bt470m", "film"):
        try:
            settings(dict(stream, color_primaries=tag), args)
        except ValueError as exc:
            assert tag in str(exc) and "BT.709 SDR" in str(exc), str(exc)
        else:
            raise AssertionError(f"Accepted unsupported color primaries {tag}")
    for tag in ("bt709", "bt470bg", "smpte170m", "smpte240m", "jedec-p22", "ebu3213"):
        settings(dict(stream, color_primaries=tag), args)

    def convert(raw, fmt, rng, transfer, matrix, size=(16, 16), primaries="bt709", override="auto"):
        args = SimpleNamespace(fps=None, input_range=override)
        width, height = size
        stream = dict(width=width, height=height, avg_frame_rate="24", pix_fmt=fmt,
                      color_range=rng, color_transfer=transfer, color_space=matrix,
                      color_primaries=primaries)
        w, h, _, graph = settings(stream, args)
        tags = f"setparams=range={rng}:color_trc={transfer}:colorspace={matrix}"
        if primaries:
            tags += f":color_primaries={primaries}"
        frames = sp.check_output([
            "ffmpeg", "-v", "error", "-xerror", "-f", "rawvideo", "-pix_fmt", fmt,
            "-s", f"{width}x{height}", "-r", "24", "-i", "-", "-vf", f"{tags},{graph}",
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

    # BT.470M as a transfer curve is distinct from BT.470M primaries.
    gray = convert(bytes([128]) * 768, "rgb24", "pc", "bt470m", "gbr", primaries="bt709")
    assert 113 <= gray[0] <= 119, gray[0]

    # A 10-bit ramp near black should retain its steps through the linear
    # segment of the BT.709 transfer function, whose slope is 4.5.
    ramp = struct.pack("<768H", *(list(range(16)) * 16 + [512] * 512))
    row = convert(ramp, "yuv444p10le", "pc", "linear", "bt709")[:16]
    assert all(abs(y - 4.5 * x * 255 / 1023) < 1.5 for x, y in enumerate(row)), list(row)

    # Check all source and padding pixels, with either axis odd or both.
    for w, h in [(15, 15), (15, 16), (16, 15)]:
        white = bytes([255]) * (w * h * 3)
        for trc in ("linear", "bt709", "iec61966-2-1"):
            padded = convert(white, "rgb24", "pc", trc, "gbr", size=(w, h), primaries=None)
            for i, y in enumerate(padded[:256]):
                expected = 255 if i % 16 < w and i // 16 < h else 0
                assert abs(y - expected) <= 2, (w, h, trc, i, y)

    # The primaries and transfer can differ even for the same 601 matrix.
    for standard, source, expected in [
        ("bt470bg", (71, 128, 128), (24, 128, 128)),
        ("smpte170m", (81, 90, 240), (66, 91, 242)),
    ]:
        y, u, v = source
        raw = bytes([y]) * 256 + bytes([u]) * 64 + bytes([v]) * 64
        frame = convert(raw, "yuv420p", "tv", standard, standard, primaries=standard)
        actual = frame[0], frame[256], frame[320]
        assert max(abs(a - b) for a, b in zip(actual, expected)) <= 2, (standard, actual)

    # The JPEG pixel formats imply full range to swscale, even for an
    # explicit limited-range request. Compare all planes to ordinary YUV.
    for layout, samples in [("420p", 64), ("422p", 128), ("444p", 256), ("440p", 128), ("411p", 64)]:
        jpeg = "yuvj" + layout
        ramp = bytes([16, 126, 235, 126]) * 64 + bytes([128]) * (2 * samples)
        for trc, matrix, mid in [("bt709", "bt709", 128), ("smpte170m", "smpte170m", 128),
                                 ("linear", "bt709", 180)]:
            for tag, override in [("tv", "auto"), ("pc", "limited")]:
                row = convert(ramp, jpeg, tag, trc, matrix, primaries=matrix, override=override)
                assert row[0] <= 2 and abs(row[1] - mid) <= 2 and row[2] >= 253, (jpeg, trc, tag, list(row[:3]))
        for tag, override in [("pc", "auto"), ("tv", "full")]:
            row = convert(ramp, jpeg, tag, "bt709", "bt709", override=override)
            assert row[:3] == ramp[:3], (jpeg, tag, list(row[:3]))
        color = bytes([126]) * 256 + bytes([90, 166]) * samples
        expected = convert(color, "yuv" + layout, "tv", "bt709", "bt709")
        assert convert(color, jpeg, "pc", "bt709", "bt709", override="limited") == expected, jpeg

    # Explicit source tags take precedence over RGB defaults, and a user
    # override takes precedence over incorrect tags.
    limited = struct.pack("<4H", 64, 504, 940, 64) * (16 * 16 * 3 // 4)
    for transfer, mid in [("linear", 180), ("bt709", 128)]:
        for tag, override in [("tv", "auto"), ("pc", "limited")]:
            row = convert(limited, "gbrp10le", tag, transfer, "gbr", override=override)
            assert row[0] <= 2 and abs(row[1] - mid) <= 2 and row[2] >= 253, (tag, transfer, list(row[:3]))
    full = convert(limited, "gbrp10le", "tv", "bt709", "gbr", override="full")
    assert abs(full[0] - 16) <= 2 and abs(full[2] - 235) <= 2, list(full[:3])
    print("Color conversion tests passed.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    default = Path(__file__).resolve().parents[1] / "tools" / "encode.py"
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
