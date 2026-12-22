# Export workflows

Use these examples from the repository root after a [Windows build](../README.md). Work on trusted input files and keep the originals. The first pass writes an IVF stream. For MKV and MP4, leave room on the destination drive for that stream and the complete muxed file at the same time.

## Try an end-to-end export

Generate a two-second test clip with a tone, convert it, then inspect the streams.

```powershell
ffmpeg -n -f lavfi -i testsrc2=s=640x360:r=24:d=2 -f lavfi -i sine=frequency=880:duration=2 -c:v ffv1 -c:a flac "test input.mkv"
.\build\third_party\av1gpu\encode.cmd "test input.mkv" "test output.mkv" --mbps 4 --verify
ffprobe -v error -count_frames -show_entries stream=codec_name,nb_read_frames "test output.mkv"
```

Expect 48 decoded AV1 frames and a FLAC audio track. The verifier checks decoding and frame count. Inspect the image and audio sync yourself before relying on an export.

## Convert one file

```powershell
$encode = ".\build\third_party\av1gpu\encode.cmd"
& $encode ".\episode.mov" ".\episode.av1.mp4" --audio aac --mbps 6 --verify
& $encode ".\practice.mp4" ".\practice.preview.mkv" --preset fast --mbps 4
& $encode --help
```

Use `--preset quality` for a final export. `--preset fast` reduces encoder work for previews. The requested Mbps excludes audio and container overhead. Easy material can undershoot and difficult material can overshoot. Review the achieved video payload printed by the converter.

For variable-rate material, `--fps 30000/1001` selects a specific constant output rate. Use `--input-range limited` or `--input-range full` only when the source tags are wrong. Check near-black and near-white detail in a player that handles full-range video.

## Process a queue

Put source MP4 files in `.\incoming`. This PowerShell example runs one GPU job at a time, skips existing destination names and stops on the first conversion failure.

```powershell
$encode = ".\build\third_party\av1gpu\encode.cmd"
$dest = New-Item -ItemType Directory -Force -Path ".\exports" -ErrorAction Stop
foreach ($file in Get-ChildItem -LiteralPath ".\incoming" -File -Filter "*.mp4" -ErrorAction Stop) {
    $output = Join-Path $dest.FullName ($file.BaseName + ".av1.mkv")
    if (Test-Path -LiteralPath $output) { continue }
    & $encode $file.FullName $output --mbps 6 --verify
    if ($LASTEXITCODE -ne 0) { throw "Export failed for $($file.Name)" }
}
```

Use a separate workflow when subtitles, chapters, variable timestamps or multiple video tracks need to survive the export. Test exports on the destination player before queuing a library.

## Feed raw frames

Use Command Prompt (`cmd.exe`) for binary input redirection on Windows. The following command expects 1920×1080 planar 8-bit full-range BT.709 Y, U, V planes, chroma subsampled 4:2:0, at 30000/1001 fps. The raw encoder takes kbps. Choose a new IVF path, as the converter's overwrite checks are absent here.

```bat
build\third_party\av1gpu\av1gpu-video.exe 1920 1080 30000 1001 stream.ivf --pframes --persistent-cdf --keyint 120 --pf-preset quality --bitrate 4000 < input.yuv
```

Width and height must each be at least 16 and divisible by eight. The IVF output carries no audio. See [encoder design](architecture.md) for lookahead, limits and diagnostics.

## Linux build recipe

This path is unverified in the standalone distribution. Install a supported C++17 compiler, CUDA Toolkit with nvJPEG, CMake 3.24+, Ninja, pkg-config and the development packages for JPEG, PNG, zlib and WebP. Use the same Python, FFmpeg and NumPy prerequisites as on Windows.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target av1gpu-video check-motion check-dependency -j 4
bin=build/third_party/av1gpu
"$bin/check-motion"
"$bin/check-dependency"
python3 tests/check_quality.py "$bin/av1gpu-video" --dual
python3 tests/check_color.py "$bin/encode.py"
python3 tests/check_cli.py "$bin/av1gpu-video"
python3 tests/check_export.py "$bin/av1gpu-video" "$bin/encode.py"
python3 "$bin/encode.py" input.mp4 output.mkv --mbps 8 --verify
```
