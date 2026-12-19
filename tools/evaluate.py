#!/usr/bin/env python3
"""Evaluate the results of run_sequence against the KITTI labels.

Tracking: HOTA, CLEAR MOT and identity metrics, computed by TrackEval.
Distance: error of the estimated position by class and range.
"""
import argparse
import contextlib
import io
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# Usual split of the KITTI tracking training set. Parameters were only tuned on
# "tune"; "test" is what the README reports.
TEST = [1, 6, 8, 10, 12, 13, 14, 15, 16, 18, 19]
SPLITS = {
    "test": TEST,
    "tune": [s for s in range(21) if s not in TEST],
    "all": list(range(21)),
}
CLASSES = ["Car", "Pedestrian", "Cyclist"]
RANGES = [(0, 20), (20, 40), (40, np.inf)]


def read_rows(path):
    return [line.split() for line in Path(path).read_text().splitlines() if line]


def count_frames(root, seq):
    return len(list((root / "training/image_02" / seq).glob("*.png")))


def track_metrics(root, results, sequences, cls):
    """Run TrackEval on one class."""
    # TrackEval still uses aliases that NumPy 1.24 removed.
    for alias, kind in [("float", float), ("int", int), ("bool", bool)]:
        if alias not in np.__dict__:
            setattr(np, alias, kind)
    with contextlib.redirect_stdout(io.StringIO()):  # Warns about unused datasets.
        import trackeval

    # TrackEval only knows cars and pedestrians. Cyclists are evaluated with the
    # pedestrian rules (IoU 0.5) after renaming them in copies of the files.
    def convert(rows):
        if cls != "Cyclist":
            return rows
        keep = [r for r in rows if r[2] not in ("Pedestrian", "Person", "Person_sitting")]
        return [r[:2] + ["Pedestrian"] + r[3:] if r[2] == "Cyclist" else r for r in keep]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "gt/label_02").mkdir(parents=True)
        (tmp / "trackers/ours/data").mkdir(parents=True)
        seqmap = []
        for seq in sequences:
            for src, dst in [(root / f"training/label_02/{seq}.txt", tmp / f"gt/label_02/{seq}.txt"),
                             (results / f"tracks/{seq}.txt", tmp / f"trackers/ours/data/{seq}.txt")]:
                rows = convert(read_rows(src))
                dst.write_text("".join(" ".join(r) + "\n" for r in rows))
            seqmap.append(f"{seq} empty 000000 {count_frames(root, seq):06d}\n")
        (tmp / "gt/evaluate_tracking.seqmap.training").write_text("".join(seqmap))

        name = "car" if cls == "Car" else "pedestrian"
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            evaluator = trackeval.Evaluator({
                "USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                "PLOT_CURVES": False, "OUTPUT_EMPTY_CLASSES": False, "BREAK_ON_ERROR": True,
                "LOG_ON_ERROR": os.devnull})
            dataset = trackeval.datasets.Kitti2DBox({
                "GT_FOLDER": str(tmp / "gt"), "TRACKERS_FOLDER": str(tmp / "trackers"),
                "TRACKERS_TO_EVAL": ["ours"], "CLASSES_TO_EVAL": [name],
                "SPLIT_TO_EVAL": "training", "PRINT_CONFIG": False})
            metrics = [trackeval.metrics.HOTA(),
                       trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
                       trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})]
            output, _ = evaluator.evaluate([dataset], metrics)
    result = output["Kitti2DBox"]["ours"]["COMBINED_SEQ"][name]
    hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
    return {
        "HOTA": 100 * float(np.mean(hota["HOTA"])),
        "DetA": 100 * float(np.mean(hota["DetA"])),
        "AssA": 100 * float(np.mean(hota["AssA"])),
        "MOTA": 100 * float(clear["MOTA"]),
        "IDF1": 100 * float(identity["IDF1"]),
        "IDSW": int(clear["IDSW"]),
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
        "GT": int(clear["CLR_TP"] + clear["CLR_FN"]),
    }


def by_frame(rows):
    frames = {}
    for r in rows:
        frames.setdefault(int(r[0]), []).append(r)
    return frames


def iou_matrix(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return shared / (area(a)[:, None] + area(b)[None] - shared)


def distance_samples(root, results, kind, sequences, min_score):
    """Pair results with labels (IoU >= 0.5, same class).

    Columns: class, true range, range error, ground-plane error, occlusion,
    sequence, frame, label track ID. Errors are NaN when there is no 3D position.
    """
    samples = []
    for seq in sequences:
        labels = by_frame(read_rows(root / f"training/label_02/{seq}.txt"))
        found = by_frame(read_rows(results / f"{kind}/{seq}.txt"))
        for frame, rows in labels.items():
            for c, cls in enumerate(CLASSES):
                gt = [r for r in rows if r[2] == cls]
                dt = [r for r in found.get(frame, [])
                      if r[2] == cls and float(r[17]) >= min_score]
                if not gt or not dt:
                    continue
                g = np.array([r[6:10] + r[13:16] for r in gt], float)
                d = np.array([r[6:10] + r[13:16] for r in dt], float)
                overlap = iou_matrix(g[:, :4], d[:, :4])
                for i, j in zip(*linear_sum_assignment(-overlap)):
                    if overlap[i, j] < 0.5:
                        continue
                    true, est = g[i, [4, 6]], d[j, [4, 6]]
                    valid = est[1] > -999
                    samples.append([
                        c, np.hypot(*true),
                        np.hypot(*est) - np.hypot(*true) if valid else np.nan,
                        np.hypot(*(est - true)) if valid else np.nan,
                        int(gt[i][4]), int(seq), frame, int(gt[i][1])])
    return np.array(samples, float).reshape(-1, 8)


def distance_table(samples):
    table = []
    for c, cls in enumerate(CLASSES):
        for low, high in RANGES:
            s = samples[(samples[:, 0] == c) & (samples[:, 1] >= low) & (samples[:, 1] < high)]
            if not len(s):
                continue
            e = s[~np.isnan(s[:, 2])]
            row = {"class": cls, "range": f"{low}-{high}" if np.isfinite(high) else f"{low}+",
                   "objects": len(s), "with_3d": 100 * len(e) / len(s)}
            if len(e):
                error = np.abs(e[:, 2])
                row.update(median=float(np.median(error)), mean=float(error.mean()),
                           p95=float(np.percentile(error, 95)), bias=float(np.median(e[:, 2])),
                           bev_median=float(np.median(e[:, 3])))
            table.append(row)
    return table


def markdown(report):
    lines = ["| Class | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Labels |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cls, m in report["tracking"].items():
        lines.append(f"| {cls} | " + " | ".join(
            f"{m[k]:.1f}" for k in ["HOTA", "DetA", "AssA", "MOTA", "IDF1"]) +
            f" | {m['IDSW']} | {m['FP']} | {m['FN']} | {m['GT']} |")
    for kind, title in [("fusion", "single frame, before tracking"), ("tracks", "tracks")]:
        lines += ["", f"Distance error, {title} [m]:", "",
                  "| Class | Range [m] | Objects | With 3D | Median | Mean | 95th pct. | Bias |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in report["distance"][kind]:
            values = (f"{r['median']:.2f} | {r['mean']:.2f} | {r['p95']:.2f} | {r['bias']:+.2f}"
                      if "median" in r else "- | - | - | -")
            lines.append(f"| {r['class']} | {r['range']} | {r['objects']} | "
                         f"{r['with_3d']:.1f} % | {values} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="output folder of run_sequence")
    parser.add_argument("--root", type=Path, default="/data/kitti")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--save", type=Path, help="write PREFIX.json and PREFIX.md")
    args = parser.parse_args()

    sequences = [f"{s:04d}" for s in SPLITS[args.split]]
    common = (args.root, args.results)
    with ProcessPoolExecutor(5) as pool:
        tracking = {c: pool.submit(track_metrics, *common, sequences, c) for c in CLASSES}
        samples = {kind: pool.submit(distance_samples, *common, kind, sequences, score)
                   for kind, score in [("fusion", 0.5), ("tracks", 0.0)]}
        report = {"split": args.split, "sequences": sequences,
                  "tracking": {c: f.result() for c, f in tracking.items()},
                  "distance": {k: distance_table(f.result()) for k, f in samples.items()}}
    text = markdown(report)
    print(text)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        args.save.with_suffix(".md").write_text(text)


if __name__ == "__main__":
    main()
