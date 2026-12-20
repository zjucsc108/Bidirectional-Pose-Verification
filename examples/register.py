"""Refine the source-to-target transform of two roughly aligned point clouds."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpv import refine


def read_array(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    return np.loadtxt(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = "N x 3 array in .npy or whitespace-delimited XYZ format"
    parser.add_argument("source", type=Path, help=inputs)
    parser.add_argument("target", type=Path, help=inputs)
    parser.add_argument(
        "--initial", type=Path, help="4 x 4 initial transform in .npy or text format"
    )
    parser.add_argument("--output", type=Path, help="Save the 4 x 4 result as .npy or plain text")
    args = parser.parse_args()
    if args.output and any(
        args.output.resolve() == p.resolve() for p in (args.source, args.target, args.initial) if p
    ):
        parser.error("Choose an output file distinct from the input files.")
    try:
        initial = read_array(args.initial) if args.initial else None
        pose, info = refine(read_array(args.source), read_array(args.target), initial)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.output.suffix.lower() == ".npy":
                with args.output.open("wb") as stream:
                    np.save(stream, pose, allow_pickle=False)
            else:
                np.savetxt(args.output, pose, fmt="%.17g")
    except (ValueError, ArithmeticError, OSError, EOFError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(np.array2string(pose, precision=9, suppress_small=True))
    print(f"Iterations {info['iterations']}   Step fraction {info['alpha']:.6f}")


if __name__ == "__main__":
    main()
