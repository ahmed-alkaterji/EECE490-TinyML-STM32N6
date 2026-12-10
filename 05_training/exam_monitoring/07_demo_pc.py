"""Run the full proctoring pipeline on a PC with the *int8 TFLite* models (exactly what runs on
the STM32N6), on a webcam or a video file. Use it to tune config.yaml -> rules before flashing.

  python 07_demo_pc.py --source 0                         # webcam
  python 07_demo_pc.py --source exam.mp4 --save out.mp4   # video (works in Colab)

Per frame (same as the MCU):
  1. centre square crop -> 320x320 -> detector (person, face, phone, headphones, book, screen)
  2. largest face -> square crop 1.35x -> 128x128 -> head pose -> yaw / pitch / roll
  3. 32x32 grey thumbnail -> camera covered / moved check
  4. debounced rule engine -> alerts + CSV event log
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

from proctor_common import ProctorPipeline, ProctorRules, load_cfg

COLORS = {"person": (200, 200, 200), "face": (0, 200, 0), "phone": (0, 0, 255),
          "headphones": (255, 0, 255), "book": (0, 165, 255), "screen": (255, 200, 0)}


def draw_axis(img, yaw, pitch, roll, cx, cy, size=60):
    """Head-pose axes (x red, y green, z blue)."""
    p, y, r = np.radians(pitch), -np.radians(yaw), np.radians(roll)
    pts = [(size * (np.cos(y) * np.cos(r)) + cx,
            size * (np.cos(p) * np.sin(r) + np.cos(r) * np.sin(p) * np.sin(y)) + cy),
           (size * (-np.cos(y) * np.sin(r)) + cx,
            size * (np.cos(p) * np.cos(r) - np.sin(p) * np.sin(y) * np.sin(r)) + cy),
           (size * np.sin(y) + cx, size * (-np.cos(y) * np.sin(p)) + cy)]
    for (xx, yy), c in zip(pts, ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.line(img, (int(cx), int(cy)), (int(xx), int(yy)), c, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--save", default="")
    ap.add_argument("--det", default="")
    ap.add_argument("--hp", default="")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg()
    pipe = ProctorPipeline(cfg, args.det or None, args.hp or None)
    names, S = pipe.names, pipe.S
    engine = ProctorRules(cfg["rules"], names)

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_file = not args.source.isdigit()
    writer = None
    log = open(os.path.join(cfg["paths"]["out_dir"], "proctor_events.csv"), "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["time_s", "alert"])
    t0, n = time.time(), 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = n / fps_in if is_file else time.time() - t0
        n += 1
        t1 = time.time()
        out = pipe(frame)
        ms = (time.time() - t1) * 1000
        dets, pose, f = out["dets"], out["pose"], out["face"]
        for a in engine.update(now, dets, pose, out["thumb"]):
            lw.writerow([f"{now:.2f}", a])
            print(f"[{now:7.2f}s] ALERT {a}")

        ox, oy, side = out["map"]
        k = side / S
        cv2.rectangle(frame, (ox, oy), (ox + side, oy + side), (80, 80, 80), 1)   # NN field of view
        for x0, y0, x1, y1, sc, c in dets:
            nm = names[int(c)]
            p0 = (int(x0 * k + ox), int(y0 * k + oy))
            p1 = (int(x1 * k + ox), int(y1 * k + oy))
            cv2.rectangle(frame, p0, p1, COLORS.get(nm, (255, 255, 0)), 2)
            cv2.putText(frame, f"{nm} {sc:.2f}", (p0[0], p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        COLORS.get(nm, (255, 255, 0)), 1)
        if pose is not None:
            draw_axis(frame, *pose, (f[0] + f[2]) / 2 * k + ox, (f[1] + f[3]) / 2 * k + oy)
            base = engine.base
            txt = f"yaw {pose[0]:+.0f} pitch {pose[1]:+.0f} roll {pose[2]:+.0f}"
            txt += f" | base {base[0]:+.0f},{base[1]:+.0f}" if base else " | calibrating: look at the exam"
            cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y = 55
        for a, on in engine.active.items():
            if on:
                cv2.putText(frame, f"ALERT: {a.upper()}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255), 2)
                y += 30
        cv2.putText(frame, f"NN {ms:.0f} ms (PC)", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if not args.no_show:
            try:
                cv2.imshow("exam proctor", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):        # Esc or q quits
                    break
            except cv2.error:
                args.no_show = True

    cap.release()
    if writer:
        writer.release()
    log.close()
    print("\nalert counts:", engine.count)


if __name__ == "__main__":
    main()
