#!/usr/bin/env python3
"""Compare parameter values on the tuning split, reusing stored detections.

Example: tools/sweep.py output/all car_offset=1.2 car_offset=1.6 "max_age=20 min_hits=2"
"""
import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import CLASSES, SPLITS, distance_samples, distance_table, track_metrics


def evaluate(job):
    detections, root, split, setting = job
    sequences = [f"{s:04d}" for s in SPLITS[split]]
    with tempfile.TemporaryDirectory() as tmp:
        options = [o for s in setting.split() for o in ("--set", s)]
        subprocess.run(["install/lcf_core/bin/run_sequence", "--root", root, "--detections",
                        detections, "--output", tmp, *options, *sequences],
                       check=True, stdout=subprocess.DEVNULL)
        tracking = {c: track_metrics(Path(root), Path(tmp), sequences, c) for c in CLASSES}
        table = distance_table(distance_samples(Path(root), Path(tmp), "tracks", sequences, 0.0))
    text = f"{setting or 'defaults'}\n"
    for c, m in tracking.items():
        error = " ".join(f"{r['mean']:.2f}({r['bias']:+.2f})" for r in table if r["class"] == c)
        text += (f"   {c:10s} HOTA {m['HOTA']:.2f} AssA {m['AssA']:.2f} MOTA {m['MOTA']:.2f} "
                 f"IDSW {m['IDSW']:3d} FP {m['FP']:4d} FN {m['FN']:4d} | mean error (bias) {error}\n")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detections", help="output folder of an earlier run")
    parser.add_argument("settings", nargs="+", help='"name=value ..."; "" for the defaults')
    parser.add_argument("--root", default="/data/kitti")
    parser.add_argument("--split", choices=SPLITS, default="tune",
                        help="use test only for the final ablation, never to choose values")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [(args.detections, args.root, args.split, s) for s in args.settings]
        for text in pool.map(evaluate, jobs):
            print(text, end="", flush=True)


if __name__ == "__main__":
    main()
