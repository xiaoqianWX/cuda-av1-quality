"""Local file front end for av1gpu-video. FFmpeg only decodes, converts and muxes."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import sys
import tempfile
import time
from fractions import Fraction


def program(name):
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f"Cannot find {name}. Add its directory to PATH.")
    return str(Path(exe).resolve())


def probe(ffprobe, path, count=False):
    cmd = [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json"]
    if count:
        cmd += ["-count_packets"]
    return json.loads(sp.check_output([*cmd, str(path)]))


def video_stream(info):
    for s in info["streams"]:
        if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic"):
            return s
    raise ValueError("The input has no video stream.")


def ratio(value):
    try:
        return Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return Fraction()


def rgb_input(stream):
    fmt = stream.get("pix_fmt", "")
    return (fmt.startswith(("rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "x2rgb", "x2bgr"))
            or stream.get("color_space") == "gbr")


def color_filters(stream, input_range, w, h, width, height):
    rgb = rgb_input(stream)
    pix_fmt = stream.get("pix_fmt", "")
    tagged = stream.get("color_range")
    full = tagged == "pc" if tagged in ("tv", "pc") else rgb or pix_fmt.startswith("yuvj")
    if input_range != "auto":
        full = input_range == "full"

    matrices = {"bt470bg": "bt601", "smpte170m": "bt601", "smpte240m": "smpte240m", "fcc": "fcc",
                "bt709": "bt709", "gbr": "bt709", None: "bt709", "unknown": "bt709"}
    space = stream.get("color_space")
    matrix = matrices.get(space)
    primaries = stream.get("color_primaries")
    transfer = stream.get("color_transfer")
    output_transfer = "iec61966-2-1" if video_transfer(stream) == "srgb" else "bt709"
    # A matrix conversion alone can darken saturated colors outside BT.709.
    # Keep the primaries allowlist independent of transfer curve names.
    supported_primaries = {None, "unknown", "bt709", "bt470bg", "smpte170m",
                           "smpte240m", "jedec-p22", "ebu3213"}
    if primaries not in supported_primaries:
        raise ValueError(f"Unsupported color primaries {primaries!r}. Convert the source to BT.709 SDR first.")
    supported_transfers = {None, "unknown", "bt709", "linear", "bt470m", "bt470bg",
                           "smpte170m", "smpte240m", "iec61966-2-1"}
    if not matrix or transfer not in supported_transfers:
        raise ValueError("Unsupported color metadata. Convert the source to BT.709 SDR first.")

    vf = []
    if not full and pix_fmt in ("yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p", "yuvj411p"):
        # swscale forces JPEG formats to full range. Preserve the codes and
        # chroma layout while dropping the JPEG alias, then tag them limited
        # so the normal conversion below expands the range exactly once.
        planar = pix_fmt.replace("yuvj", "yuv", 1)
        vf += ["scale=in_range=pc:out_range=pc", f"format={planar}", "setparams=range=tv"]
    elif rgb and not full:
        # swscale's in_range does not expand limited RGB channels. Normalize
        # legal black/white (16/235 shifted up to 16 bits) before YUV conversion.
        expand = "(val-4096)*65535/56064+0.5"
        vf += ["setparams=range=pc", "format=gbrp16le", f"lutrgb=r={expand}:g={expand}:b={expand}"]
        full = True

    transform = (primaries not in (None, "unknown", "bt709") or
                 transfer not in (None, "unknown", output_transfer))
    # pad rounds the source rectangle down to the chroma grid. Keep all
    # samples until after padding odd dimensions and applying transfer curves.
    odd = w % 2 or h % 2
    fmt = "yuv444p12" if transform else "yuv444p" if odd else "yuv420p"
    # When colorspace is doing the transfer/primaries conversion, let it
    # handle the original YUV matrix and range in the same operation.
    source_range = "pc" if full else "tv"
    intermediate_range = source_range if transform else "pc"
    intermediate_matrix = matrix if transform and not rgb else "bt709"
    vf += [f"scale={w}:{h}:in_range={source_range}:out_range={intermediate_range}:"
           f"in_color_matrix={matrix}:out_color_matrix={intermediate_matrix}",
           f"format={fmt}", "setsar=1"]
    if (w, h) != (width, height):
        print(f"Padding {w}x{h} to {width}x{height} on the right and bottom.")
        vf.append(f"pad={width}:{height}:0:0:black")
    if transform:
        yuv_space = "bt709" if rgb or space in (None, "unknown") else space
        convert = (f"colorspace=ispace={yuv_space}:irange={intermediate_range}:primaries=bt709:"
                   f"trc={output_transfer}:space=bt709:range=pc:format=yuv420p")
        if primaries in (None, "unknown"):
            convert += ":iprimaries=bt709"
        if transfer in (None, "unknown"):
            convert += f":itrc={output_transfer}"
        vf.append(convert)
    elif odd:
        vf += ["scale=in_range=pc:out_range=pc:in_color_matrix=bt709:out_color_matrix=bt709", "format=yuv420p"]
    return vf


def settings(stream, args):
    if stream.get("color_transfer") in {"smpte2084", "arib-std-b67"} or \
            stream.get("color_primaries") == "bt2020" or stream.get("color_space") in {"bt2020nc", "bt2020c"}:
        raise ValueError("This encoder accepts SDR video. Convert HDR or wide-gamut material to BT.709 SDR first.")
    if stream.get("field_order") not in {None, "progressive", "unknown"}:
        raise ValueError("Deinterlace this source before encoding.")
    w, h = int(stream["width"]), int(stream["height"])
    sar = ratio(stream.get("sample_aspect_ratio")) or Fraction(1)
    w = max(1, round(w * sar))
    rotation = next((float(d["rotation"]) for d in stream.get("side_data_list", []) if "rotation" in d), 0.0)
    if abs(rotation / 90 - round(rotation / 90)) > 0.001:
        raise ValueError("Only right-angle display rotation is supported.")
    if round(rotation / 90) % 2:
        w, h = h, w
    width, height = max(16, (w + 7) & ~7), max(16, (h + 7) & ~7)
    if width > 65535 or height > 65535 or width * height > 2 * (0xffffffff // 255):
        raise ValueError("Frame size exceeds the encoder limit.")
    avg = ratio(stream.get("avg_frame_rate"))
    nominal = ratio(stream.get("r_frame_rate"))
    fps = (ratio(args.fps) if args.fps else avg or nominal).limit_denominator(100000)
    if not 0 < fps <= 1000:
        raise ValueError("Specify the source rate with --fps, for example --fps 30000/1001.")
    if avg and nominal and abs(float(avg / nominal - 1)) > 0.001:
        print(f"Input timing varies. Rendering at constant {fps} fps. Use --fps to select a different rate.")
    vf = ["setpts=PTS-STARTPTS", f"fps={fps}:round=near"]
    vf += color_filters(stream, args.input_range, w, h, width, height)
    return width, height, fps, ",".join(vf)


def inspect_ivf(path, width, height, fps):
    with path.open("rb") as f:
        header = struct.unpack("<4sHH4sHHIIII", f.read(32))
        if header[:8] != (b"DKIF", 0, 32, b"AV01", width, height, fps.numerator, fps.denominator):
            raise ValueError("Invalid IVF header.")
        frames, payload = 0, 0
        while record := f.read(12):
            length, pts = struct.unpack("<IQ", record)
            if not length or pts != frames:
                raise ValueError(f"Invalid temporal unit at frame {frames}.")
            f.seek(length, 1)
            frames += 1
            payload += length
        if not frames or frames != header[8] or f.tell() != path.stat().st_size:
            raise ValueError("The encoder produced an incomplete file.")
        return frames, payload


def video_transfer(stream):
    # Scale changes matrix and range. Do not reinterpret explicit sRGB
    # samples as BT.709 merely because both standards share primaries.
    tag = stream.get("color_transfer")
    if tag == "iec61966-2-1" or (tag in (None, "unknown") and rgb_input(stream)):
        return "srgb"
    return "bt709"


def encode(ffmpeg, encoder, source, stream, work, args):
    width, height, fps, vf = settings(stream, args)
    binary = [encoder, str(width), str(height), str(fps.numerator), str(fps.denominator), "video.ivf",
              "--pframes", "--persistent-cdf", "--keyint", str(args.keyint), "--pf-preset", args.preset,
              "--transfer", video_transfer(stream)]
    if args.qindex is not None:
        binary += ["--qindex", str(args.qindex)]
    else:
        binary += ["--bitrate", f"{1000 * args.mbps:g}"]
    if args.precision == "eighth":
        binary.append("--pf-high-precision")
    elif args.precision == "quarter":
        binary.append("--pf-quarter-pel")
    decode = [ffmpeg, "-nostdin", "-hide_banner", "-v", "warning", "-xerror", "-stats", "-stats_period", "2",
              "-i", str(source), "-map", f"0:{stream['index']}", "-an", "-sn", "-dn", "-vf", vf,
              "-color_range", "pc", "-colorspace", "bt709", "-fps_mode", "passthrough",
              "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]
    print(f"Encoding {width}x{height} at {fps} fps with CUDA AV1 ({args.preset}).", flush=True)
    t = time.perf_counter()
    with sp.Popen(decode, stdout=sp.PIPE) as reader:
        try:
            result = sp.run(binary, stdin=reader.stdout, cwd=work)
            reader.stdout.close()
            if result.returncode:
                raise RuntimeError(f"CUDA encoder exited with code {result.returncode}.")
            if reader.wait():
                raise RuntimeError("FFmpeg could not decode the complete input.")
        finally:
            if reader.poll() is None:
                reader.terminate()
    frames, size = inspect_ivf(work / "video.ivf", width, height, fps)
    elapsed = time.perf_counter() - t
    print(f"{frames} frames at {frames / elapsed:.1f} fps including input conversion. "
          f"Video payload {8 * size * float(fps) / frames / 1e6:.3f} Mbps.")
    return width, height, frames


def export(args):
    here = Path(__file__).resolve().parent
    source = Path(args.input).resolve(strict=True)
    target = Path(args.output).absolute() if args.output else source.with_name(source.stem + ".av1.mkv")
    if os.path.lexists(target):
        raise FileExistsError(f"Choose a new output name. {target} already exists.")
    ext = target.suffix.lower()
    if ext not in {".mkv", ".mp4", ".ivf"}:
        raise ValueError("Choose an output ending in .mkv, .mp4 or .ivf.")
    if not math.isfinite(args.mbps) or not 0.001 <= args.mbps <= 1000:
        raise ValueError("--mbps must be between 0.001 and 1000.")
    if args.qindex is not None and not 1 <= args.qindex <= 255:
        raise ValueError("--qindex must be between 1 and 255.")
    if not 1 <= args.keyint <= 10000:
        raise ValueError("--keyint must be between 1 and 10000.")
    name = "av1gpu-video.exe" if os.name == "nt" else "av1gpu-video"
    encoder = args.encoder or (str(here / name) if (here / name).is_file() else name)
    encoder = program(encoder)
    ffmpeg, ffprobe = program("ffmpeg"), program("ffprobe")
    info = probe(ffprobe, source)
    stream = video_stream(info)
    audio_count = sum(s["codec_type"] == "audio" for s in info["streams"])
    if args.audio == "none" or ext == ".ivf":
        audio_count = 0
    with tempfile.TemporaryDirectory(prefix=".av1-", dir=target.parent) as temp:
        work = Path(temp)
        w, h, n = encode(ffmpeg, encoder, source, stream, work, args)
        result = work / "video.ivf"
        if ext != ".ivf":
            mux = [ffmpeg, "-hide_banner", "-v", "warning", "-xerror", "-nostdin", "-n"]
            mux += ["-i", str(result)]
            if audio_count:
                # IVF ticks are whole frames. Offset the audio input on its
                # finer clock, then restore the start on the muxer's clock so
                # MP4 edit lists do not trim an audio lead.
                start = float(info["format"].get("start_time", 0))
                delay = float(stream.get("start_time", start)) - start
                if delay:
                    mux += ["-itsoffset", f"{-delay:.9f}"]
                mux += ["-i", str(source)]
                if delay > 0:
                    mux += ["-output_ts_offset", f"{delay:.9f}"]
            mux += ["-map", "0:v:0", "-c:v", "copy", "-map_chapters", "-1"]
            if audio_count:
                mux += ["-map", "1:a", "-c:a", args.audio]
                if args.audio == "aac":
                    mux += ["-b:a", "192k"]
            if ext == ".mp4":
                mux += ["-movflags", "+faststart"]
            result = work / ("output" + ext)
            try:
                sp.run([*mux, str(result)], check=True)
            except sp.CalledProcessError as exc:
                if audio_count and args.audio == "copy":
                    raise RuntimeError("Muxing failed. For an incompatible audio codec try --audio aac or --audio none.") from exc
                raise
        report = probe(ffprobe, result, count=True)
        video = video_stream(report)
        if (video["codec_name"], video["width"], video["height"], int(video["nb_read_packets"])) != ("av1", w, h, n):
            raise RuntimeError("Unexpected video format or packet count in exported file.")
        if (video.get("color_range"), video.get("color_space"), video.get("pix_fmt")) != ("pc", "bt709", "yuv420p"):
            raise RuntimeError("The file lost the full-range BT.709 4:2:0 video tags.")
        expected = "iec61966-2-1" if video_transfer(stream) == "srgb" else "bt709"
        if video.get("color_transfer") != expected or video.get("color_primaries") != "bt709":
            raise RuntimeError("The file lost its transfer or primaries tags.")
        if sum(s["codec_type"] == "audio" for s in report["streams"]) != audio_count:
            raise RuntimeError("Unexpected number of audio tracks in exported file.")
        if args.verify:
            print("Checking every output frame with dav1d.", flush=True)
            command = [ffmpeg, "-v", "error", "-xerror", "-nostdin", "-c:v", "libdav1d", "-i", str(result),
                       "-progress", "pipe:1", "-map", "0:v:0", "-fps_mode", "passthrough", "-f", "null", "-"]
            log = sp.check_output(command).decode("utf-8", "replace")
            decoded = [int(line[6:]) for line in log.splitlines() if line.startswith("frame=")]
            if not decoded or decoded[-1] != n:
                raise RuntimeError("Output did not decode to the expected number of frames.")
        # Same folder and no replacement even if another process created the target meanwhile.
        if os.name == "nt":
            result.rename(target)
        else:
            os.link(result, target)
    print(f"Saved {target}")


def main():
    parser = argparse.ArgumentParser(description="Encode SDR video locally with av1gpu-video.")
    parser.add_argument("input", help="Video file to read")
    parser.add_argument("output", nargs="?", help="New file. Defaults to <input stem>.av1.mkv")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mbps", type=float, default=8.0, help="Average video bitrate in Mbps (default 8)")
    mode.add_argument("--qindex", type=int, help="Fixed key frame Q index from 1 to 255")
    parser.add_argument("--preset", choices=["fast", "balanced", "quality", "legacy"], default="quality",
                        help="CUDA search and filtering preset (default quality)")
    parser.add_argument("--precision", choices=["auto", "quarter", "eighth"], default="auto")
    parser.add_argument("--keyint", type=int, default=120)
    parser.add_argument("--audio", choices=["copy", "aac", "none"], default="copy",
                        help="Copy all audio tracks, encode them to AAC, or omit them. IVF is always silent.")
    parser.add_argument("--input-range", choices=["auto", "full", "limited"], default="auto")
    parser.add_argument("--fps", help="Override the constant output frame rate")
    parser.add_argument("--encoder", help="Path to av1gpu-video")
    parser.add_argument("--verify", action="store_true", help="Decode the complete result before publishing it")
    try:
        export(parser.parse_args())
    except (ValueError, OSError, RuntimeError, struct.error, sp.CalledProcessError, KeyError) as exc:
        print(f"Export failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
