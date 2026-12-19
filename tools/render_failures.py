#!/usr/bin/env python3
"""Draw labels (white) against tracks (orange) in a crop around one object.

Each example is SEQUENCE:FRAME:KIND:ID, where KIND is "label" or "track".
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from evaluate import read_rows

WHITE, ORANGE = (255, 255, 255), (48, 114, 244)
SIZE = (620, 300)


def draw(image, rows, color, scale, origin, thickness):
    for r in rows:
        if r[2] == "DontCare":
            continue
        x0, y0, x1, y1 = [int(round((float(v) - origin[i % 2]) * scale)) for i, v in enumerate(r[6:10])]
        cv2.rectangle(image, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
        text = f"{r[2]} {np.hypot(float(r[13]), float(r[15])):.1f} m" if float(r[15]) > -999 else r[2]
        y = y0 - 6 if color == WHITE else y1 + 14
        cv2.putText(image, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def render(root, results, example):
    seq, frame, kind, track = example.split(":")
    labels = [r for r in read_rows(root / f"training/label_02/{seq}.txt") if r[0] == str(int(frame))]
    tracks = [r for r in read_rows(results / f"tracks/{seq}.txt") if r[0] == str(int(frame))]
    target = next(r for r in (labels if kind == "label" else tracks) if r[1] == track)
    x0, y0, x1, y1 = map(float, target[6:10])
    image = cv2.imread(str(root / f"training/image_02/{seq}/{int(frame):06d}.png"))
    # Show the object with context, without leaving the image.
    height = float(np.clip(3 * max(y1 - y0, (x1 - x0) * SIZE[1] / SIZE[0]), 90, image.shape[0]))
    width = height * SIZE[0] / SIZE[1]
    left = float(np.clip((x0 + x1 - width) / 2, 0, image.shape[1] - width))
    top = float(np.clip((y0 + y1 - height) / 2, 0, image.shape[0] - height))
    crop = image[int(top):int(top + height), int(left):int(left + width)]
    crop = cv2.resize(crop, SIZE, interpolation=cv2.INTER_CUBIC)
    draw(crop, labels, WHITE, SIZE[0] / width, (left, top), 2)
    draw(crop, tracks, ORANGE, SIZE[0] / width, (left, top), 2)
    cv2.putText(crop, f"{seq} / {int(frame)}", (8, SIZE[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                WHITE, 1, cv2.LINE_AA)
    return crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("examples", nargs="+")
    parser.add_argument("--root", type=Path, default="/data/kitti")
    parser.add_argument("--columns", type=int, default=2)
    args = parser.parse_args()
    tiles = [render(args.root, args.results, e) for e in args.examples]
    while len(tiles) % args.columns:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + args.columns]) for i in range(0, len(tiles), args.columns)]
    cv2.imwrite(str(args.output), np.vstack(rows))


if __name__ == "__main__":
    main()
