"""Run Compute Sanitizer on the small reference-reordering regression clip."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_quality import texture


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
    raw = texture(72, 56, 3)
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="av1-sanitizer-") as tmp:
        baseline = None
        for tool in ("racecheck", "synccheck", "memcheck", "initcheck"):
            print(f"Running {tool}", flush=True)
            output = Path(tmp) / (tool + ".ivf")
            cmd = [sanitizer, "--tool", tool, "--error-exitcode", "222",
                   binary, "72", "56", "30", "1", output, "--pframes", "--pf-preset", "quality",
                   "--qindex", "103", "--pf-tf-frames", "2", "--pf-gop", "2", "--persistent-cdf"]
            subprocess.run(cmd, input=raw, env=env, check=True, timeout=600)
            data = output.read_bytes()
            if baseline is not None and data != baseline:
                raise RuntimeError(f"{tool} produced a different bitstream.")
            baseline = data
    print("All four sanitizer checks passed with identical streams.")


if __name__ == "__main__":
    main()
