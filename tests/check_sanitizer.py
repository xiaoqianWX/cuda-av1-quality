"""Run Compute Sanitizer on single- and multi-row reference-reordering clips."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from check_quality import texture


def check_clip(binary, sanitizer, env, width, height, *, check_waits=False):
    raw = texture(width, height, 3)
    with tempfile.TemporaryDirectory(prefix="av1-sanitizer-") as tmp:
        def encode(name, prefix=(), extra=(), **variables):
            output = Path(tmp) / (name + ".ivf")
            cmd = [*prefix, binary, str(width), str(height), "30", "1", output,
                   "--pframes", "--pf-preset", "quality", "--qindex", "103",
                   "--pf-tf-frames", "2", "--pf-gop", "2", "--persistent-cdf", *extra]
            subprocess.run(cmd, input=raw, env={**env, **variables}, check=True, timeout=600)
            return output.read_bytes()

        baseline = None
        if check_waits:
            # Only the CPU entropy backend dumps the shared CUDA mode decisions.
            # Keep the sanitized runs on the default path and compare their bytes.
            grid = Path(tmp) / "grid.bin"
            baseline = encode("reference", extra=["--pf-cpu-entropy"], AV1GPU_PF_DUMP_GRID=str(grid))
            # pframe.h: each padded 8x8 unit is a 32-byte BlockInfo with intra at byte 16.
            rows, cols = (height + 63) // 64, (width + 63) // 64
            intra = np.frombuffer(grid.read_bytes(), dtype=np.uint8)[16::32].reshape(2, rows * 8, cols * 8)
            if not intra[:, 8:, 8:].any():
                raise RuntimeError("No intra block exercises the above and above-left waits.")

        for tool in ("racecheck", "synccheck", "memcheck", "initcheck"):
            print(f"Running {tool} at {width}x{height}", flush=True)
            data = encode(tool, prefix=[sanitizer, "--tool", tool, "--error-exitcode", "222"])
            if baseline is not None and data != baseline:
                raise RuntimeError(f"{tool} produced a different bitstream at {width}x{height}.")
            baseline = data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--sanitizer", help="Path to compute-sanitizer")
    args = parser.parse_args()
    sanitizer = args.sanitizer or shutil.which("compute-sanitizer")
    if not sanitizer and os.name == "nt" and "CUDA_PATH" in os.environ:
        sanitizer = Path(os.environ["CUDA_PATH"]) / "compute-sanitizer" / "compute-sanitizer.exe"
    if not sanitizer or not Path(sanitizer).is_file():
        parser.error("Install Compute Sanitizer or pass its path with --sanitizer.")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AV1GPU_")}
    binary = args.binary.resolve(strict=True)
    check_clip(binary, sanitizer, env, 72, 56)
    # k_recon uses step = col + 2 * row, so a 3x2 grid also shares a step across rows.
    check_clip(binary, sanitizer, env, 144, 80, check_waits=True)
    print("All four sanitizer checks passed with identical streams for each clip.")


if __name__ == "__main__":
    main()
