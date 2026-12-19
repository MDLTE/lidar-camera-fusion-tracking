#!/usr/bin/env python3
"""Explain the errors of the tracker: missed labels, false positives, bad distances."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate import CLASSES, RANGES, SPLITS, by_frame, distance_samples, iou_matrix, read_rows

OCCLUSION = ["visible", "partly occluded", "largely occluded", "unknown"]
MIN_HEIGHT = 25  # KITTI ignores smaller objects [px].


def boxes(rows):
    return np.array([r[6:10] for r in rows], float).reshape(-1, 4)


def analyze(root, results, sequences):
    """Return found/total label counts and the reason of each false positive."""
    found, total, reasons, examples = Counter(), Counter(), Counter(), {}
    for seq in sequences:
        labels = by_frame(read_rows(root / f"training/label_02/{seq}.txt"))
        tracks = by_frame(read_rows(results / f"tracks/{seq}.txt"))
        for frame in sorted(set(labels) | set(tracks)):
            rows, dets = labels.get(frame, []), tracks.get(frame, [])
            for cls in CLASSES:
                gt = [r for r in rows if r[2] == cls]
                dt = [r for r in dets if r[2] == cls]
                g, d = boxes(gt), boxes(dt)
                overlap = iou_matrix(g, d)
                pairs = [(i, j) for i, j in zip(*linear_sum_assignment(-overlap))
                         if overlap[i, j] >= 0.5]
                matched = {i for i, _ in pairs}
                for i, r in enumerate(gt):
                    if g[i, 3] - g[i, 1] < MIN_HEIGHT:
                        continue
                    distance = np.hypot(float(r[13]), float(r[15]))
                    bin_ = next(k for k, (a, b) in enumerate(RANGES) if a <= distance < b)
                    for key in [(cls, "range", bin_), (cls, "occlusion", int(r[4]))]:
                        total[key] += 1
                        found[key] += i in matched
                    if i not in matched:
                        examples.setdefault((cls, "missed", int(r[4])), []).append((seq, frame, r[1]))

                for j in set(range(len(dt))) - {j for _, j in pairs}:
                    if d[j, 3] - d[j, 1] < MIN_HEIGHT:
                        continue
                    others = [r for r in rows if r[2] not in (cls, "DontCare")]
                    ignored = boxes([r for r in rows if r[2] == "DontCare"])
                    shared = np.clip(np.minimum(d[j, 2:], ignored[:, 2:]) -
                                     np.maximum(d[j, :2], ignored[:, :2]), 0, None).prod(axis=1)
                    if len(ignored) and shared.max() / np.prod(d[j, 2:] - d[j, :2]) > 0.5:
                        continue  # KITTI does not count detections in DontCare areas.
                    reason = "nothing labeled there"
                    if others and (o := iou_matrix(boxes(others), d[j:j + 1])[:, 0]).max() >= 0.5:
                        reason = f"labeled as {others[int(o.argmax())][2]}"
                    elif len(g) and overlap[:, j].max() >= 0.5:
                        reason = "duplicate box"
                    elif len(g) and overlap[:, j].max() >= 0.2:
                        reason = "loose box (IoU 0.2-0.5)"
                    reasons[(cls, reason)] += 1
                    examples.setdefault((cls, "false positive", reason), []).append(
                        (seq, frame, dt[j][1]))
    return found, total, reasons, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--root", type=Path, default="/data/kitti")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--save", type=Path, help="markdown file")
    parser.add_argument("--examples", action="store_true", help="print where to find examples")
    args = parser.parse_args()
    sequences = [f"{s:04d}" for s in SPLITS[args.split]]
    found, total, reasons, examples = analyze(args.root, args.results, sequences)

    out = ["Labels found by the tracker (IoU >= 0.5, at least 25 px tall):", "",
           "| Class | " + " | ".join(OCCLUSION[:3]) + " | 0-20 m | 20-40 m | 40+ m |",
           "|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        cells = []
        for key in [(cls, "occlusion", k) for k in range(3)] + [(cls, "range", k) for k in range(3)]:
            cells.append(f"{100 * found[key] / total[key]:.1f} % of {total[key]}" if total[key] else "-")
        out.append(f"| {cls} | " + " | ".join(cells) + " |")
    out += ["", "False positives by cause:", "", "| Class | Cause | Boxes |", "|---|---|---|"]
    for (cls, reason), n in sorted(reasons.items(), key=lambda x: (CLASSES.index(x[0][0]), -x[1])):
        out.append(f"| {cls} | {reason} | {n} |")

    samples = distance_samples(args.root, args.results, "tracks", sequences, 0.0)
    samples = samples[~np.isnan(samples[:, 2])]
    out += ["", "Distance errors above 2 m, by occlusion of the label:", "",
            "| Class | " + " | ".join(OCCLUSION[:3]) + " |", "|---|---|---|---|"]
    for c, cls in enumerate(CLASSES):
        cells = []
        for k in range(3):
            s = samples[(samples[:, 0] == c) & (samples[:, 4] == k)]
            cells.append(f"{100 * np.mean(np.abs(s[:, 2]) > 2):.1f} % of {len(s)}" if len(s) else "-")
        out.append(f"| {cls} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    if args.save:
        args.save.write_text(text)
    if args.examples:
        for key, where in sorted(examples.items(), key=str):
            print(key, len(where), where[:: max(1, len(where) // 6)][:6])
        worst = samples[np.argsort(-np.abs(samples[:, 2]))]
        seen = set()
        for s in worst:
            if (s[5], s[7]) not in seen and len(seen) < 12:
                seen.add((s[5], s[7]))
                print(f"{CLASSES[int(s[0])]} true {s[1]:.1f} m, error {s[2]:+.1f} m, occlusion "
                      f"{int(s[4])}, sequence {int(s[5]):04d}, frame {int(s[6])}, label {int(s[7])}")


if __name__ == "__main__":
    main()
