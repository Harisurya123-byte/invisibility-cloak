#!/usr/bin/env python3
"""Invisibility cloak + magic mirror - a pure OpenCV camera toy.

No ML model. Step 1: capture a clean background (automatic at startup,
press B to redo it with nobody in frame). Step 2: hold up a solid bright
cloth in the cloak colour and it disappears, revealing the background.

Controls
--------
B        recapture the background (step out of frame first)
1/2/3    cloak colour: red / green / blue
S        save a snapshot PNG into snapshots/
M        toggle magic mirror mode (cartoon + edge glow)
Q / Esc  quit

Run:  python invisibility_cloak.py [--camera 1] [--width 960]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import cloak

KEY_COLOURS = {ord("1"): "red", ord("2"): "green", ord("3"): "blue"}
SNAPSHOT_DIR = Path(__file__).with_name("snapshots")


def capture_background(cap, frames: int = 20) -> np.ndarray:
    """Median of several frames - a stray passer-by mostly disappears."""
    stack = []
    for _ in range(frames):
        ok, frame = cap.read()
        if ok:
            stack.append(frame)
    if not stack:
        raise RuntimeError("could not read any frame from the camera")
    return np.median(np.stack(stack), axis=0).astype(np.uint8)


def cartoonise(frame: np.ndarray) -> np.ndarray:
    """Magic mirror effect: smooth colour quantisation + glowing edges."""
    colour = frame.copy()
    for _ in range(2):
        colour = cv2.bilateralFilter(colour, 9, 75, 75)
    small = cv2.resize(colour, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
    quantised = (small // 32) * 32 + 16
    colour = cv2.resize(quantised.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(cv2.medianBlur(grey, 5), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    glow = cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2BGR)
    glow = cv2.GaussianBlur(glow, (5, 5), 0)
    out = np.where(glow > 40, cv2.addWeighted(colour, 0.6, glow, 0.9, 0), colour)
    return out.astype(np.uint8)


def banner(frame: np.ndarray, lines: list[str]) -> None:
    y = 28
    for line in lines:
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 26


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--no-auto-background", action="store_true",
                    help="skip the automatic startup background capture")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Could not open the camera. Try --camera 1 and allow camera access.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)

    colour = cloak.DEFAULT_COLOUR
    magic = False
    background = None

    if not args.no_auto_background:
        print("Capturing background in 3 seconds - step out of frame...")
        deadline = time.time() + 3
        while time.time() < deadline:
            ok, frame = cap.read()
            if ok:
                banner(frame, [f"Background in {max(0, int(deadline - time.time()) + 1)}...",
                                "Step OUT of the frame"])
                cv2.imshow("Invisibility Cloak", frame)
                cv2.waitKey(30)
        background = capture_background(cap)
        print("Background captured. Hold up your cloak!")

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view feels natural

        if background is not None and background.shape != frame.shape:
            background = cv2.resize(background, (frame.shape[1], frame.shape[0]))

        if magic:
            out = cartoonise(frame)
            status = ["MAGIC MIRROR mode", "M normal mode   Q quit"]
        elif background is None:
            out = frame
            status = ["No background yet - press B (step out first)", "Q quit"]
        else:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cloak.clean_mask(cloak.mask_for_hsv(hsv, colour))
            out = cloak.composite(frame, background, mask)
            status = [f"Cloak colour: {colour}   coverage: {cloak.mask_coverage(mask):.0%}",
                      "B background  1/2/3 colour  S snapshot  M magic mirror  Q quit"]

        banner(out, status)
        cv2.imshow("Invisibility Cloak", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("b"), ord("B")):
            banner(frame, ["Capturing background..."])
            cv2.imshow("Invisibility Cloak", frame)
            cv2.waitKey(30)
            background = capture_background(cap)
        elif key in KEY_COLOURS:
            colour = KEY_COLOURS[key]
        elif key in (ord("m"), ord("M")):
            magic = not magic
        elif key in (ord("s"), ord("S")):
            SNAPSHOT_DIR.mkdir(exist_ok=True)
            path = SNAPSHOT_DIR / f"cloak_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), out)
            print(f"Saved {path}")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
