# CUDA AV1 Quality

A CUDA software encoder for offline AV1 video exports. The encoder runs motion search, prediction, transforms and entropy analysis on NVIDIA GPU compute cores. The default host writer range-codes the resulting symbols. It does not require the NVENC AV1 hardware encoder.

The command-line encoder reads raw video and writes IVF. The included Python converter uses FFmpeg for file input, audio and MKV or MP4 output. Quality is the default video preset in 2.0.

## Build and test on Windows

Use an NVIDIA GPU and a driver compatible with the installed CUDA Toolkit. This build has been exercised on Windows with an RTX 5090 and CUDA 13.0. Other GPUs need a build targeting their architecture and hardware testing.

- Install Visual Studio 2022 with Desktop development using C++, the Windows SDK, CMake 3.24+ and Ninja.
- Install a recent CUDA Toolkit with NVCC and nvJPEG. Check that `CUDA_PATH` points to the toolkit. CUDA 12 is the minimum in CMake. Choose a version supporting your GPU and compiler.
- Put Python 3.11+, `ffmpeg` and `ffprobe` on PATH. Use an FFmpeg build with the `colorspace` and `lutrgb` filters and the libdav1d and libaom-av1 decoders for the regression suite. The Python tests use NumPy.

Run in PowerShell from the source root.

```powershell
python -m pip install numpy
.\build-windows.cmd tests
.\test-windows.cmd
```

The first build downloads pinned source archives for zlib, libjpeg-turbo, libpng and WebP, checks their SHA-256 sums and builds them under `deps\`. It needs `curl.exe` and `tar.exe`. The build targets the GPU detected at configuration time. Use a fresh build directory when switching architectures. Run `.\build-windows.cmd` alone to build just the encoder and converter.

## Export a video

```powershell
.\build\third_party\av1gpu\encode.cmd "input.mp4" "output.mkv" --mbps 8 --verify
```

The converter copies audio by default, checks the exported streams and refuses to replace an existing file. `--verify` also decodes the video and checks the frame count. Use `--audio aac` for incompatible audio or `--audio none` for silent output. See [workflow examples](docs/workflows.md) for a synthetic test, batch conversion, raw input and Linux build instructions.

## Scope

- Use trusted, progressive SDR input. Output is constant-frame-rate AV1 Main, full-range 8-bit 4:2:0 with a BT.709 matrix. Variable-rate input is resampled. Dimensions are padded to multiples of eight when needed.
- The converter handles tagged linear SDR, BT.470BG and SMPTE 170M sources and preserves explicit sRGB transfer. It rejects unsupported color metadata. Use `--input-range` to correct an inaccurate full or limited range tag.
- Convert footage tagged with DCI-P3 (`smpte431`), Display P3 (`smpte432`), `bt470m` or `film` primaries to BT.709 SDR before export. The converter rejects these primaries because it does not perform gamut mapping. The `bt470m` transfer curve remains supported with compatible primaries.
- The converter selects one video stream and omits subtitles, chapters and attachments. Keep the original files. Check color, audio sync and playback on the intended device.
- The bitrate target applies to the average video payload. Lookahead and reference reordering add delay. The encoder offers no hard peak bitrate, latency or decoder-buffer guarantee.
- The wrapper uses temporary disk space alongside the destination. No 10-bit or HDR output is implemented.

Read [the encoder design](docs/architecture.md) for details on reference scheduling, adaptive motion search, temporal filtering, rate control and decoder checks.

## Origins and licenses

This repository starts with a selective source import from [7drien/av1forGPU at bff9731](https://github.com/7drien/av1forGPU/tree/bff973156cab71b477bc160eaf4cb82f9d926224), including its derivative of [maddog107/av1gpu](https://github.com/maddog107/av1gpu). It has independent Git history. The Quality 2.0 work changes video prediction, motion decisions, reference filtering, bit allocation and rate control, and adds the file converter, Windows build scripts and video tests.

The original [BSD 2-Clause license](LICENSE.md), [av1gpu license](third_party/av1gpu/LICENSE) and [third-party notices](third_party/av1gpu/THIRD_PARTY_NOTICES.md) are included. The notices also describe upstream image tests and binary distributions. This source tree ships no toolkits, test media or prebuilt binaries.
