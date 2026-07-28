"""Create an evenly sampled contact sheet from an MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if frame_count <= 0 or fps <= 0:
        raise SystemExit(f"Cannot read video metadata: {args.video}")

    indices = np.linspace(0, frame_count - 1, args.samples, dtype=int)
    thumbs = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.rectangle(frame, (0, 225), (190, 270), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"{index / fps:05.1f}s  frame {index}",
            (10, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        thumbs.append(frame)
    capture.release()

    rows = int(np.ceil(len(thumbs) / args.columns))
    blank = np.zeros_like(thumbs[0])
    while len(thumbs) < rows * args.columns:
        thumbs.append(blank)
    sheet = np.vstack(
        [np.hstack(thumbs[row * args.columns : (row + 1) * args.columns]) for row in range(rows)]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sheet)
    print(f"saved {args.output} from {frame_count} frames at {fps:.2f} fps")


if __name__ == "__main__":
    main()
