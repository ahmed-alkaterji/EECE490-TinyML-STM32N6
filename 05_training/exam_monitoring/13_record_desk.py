"""Guided recording of YOUR desk for fine-tuning the detector (phone, book / notebook).

Put the webcam where the board's camera will be (in front of you, a bit above the desk,
showing your face AND the desk). The script shows the live camera with an instruction and a
countdown, records one clip per instruction, and writes a manifest saying which objects SHOULD
be in each clip. 14_label_own_data.py uses the manifest to clean the automatic labels
(for example: no "phone" box may exist in the "no phone, other objects" clip).

Keys:  SPACE = start the clip   r = redo the last clip   n = skip this clip   q = quit

Record 2-3 sessions in different places or light (desk lamp on/off, day/evening, another
table); each session is about 8 minutes. Variety matters more than length.

Usage:  python 13_record_desk.py [--cam 0] [--session home_day]
Output: <work_dir>/own_recordings/<session>/<clip>.mp4 + manifest.json
"""
import argparse
import json
import os
import time

import cv2

from proctor_common import load_cfg

# key, instruction lines, seconds, classes that MUST be present, classes that must NOT be present
CLIPS = [
    ("normal", ["Sit normally, look at the screen, hands on the desk",
                "(no phone, no book on the desk)"], 25, [], ["phone", "book", "headphones"]),
    ("phone_hand", ["Hold your PHONE and use it: texting, scrolling",
                    "move it around: low, high, left, right, tilted, both hands"], 45, ["phone"], []),
    ("phone_desk", ["Put the PHONE on the DESK, then move it to new spots",
                    "screen up, screen down, upright against something"], 35, ["phone"], []),
    ("phone_ear", ["Hold the PHONE at your EAR like a call, then switch ears",
                   "also hide it half under the desk / behind the laptop"], 25, ["phone"], []),
    ("phone_lap", ["Look DOWN at the PHONE held low in your lap / under the desk edge",
                   "(only part of it visible is fine)"], 25, ["phone"], []),
    ("book_open", ["OPEN BOOK on the desk: read it, turn pages, move it around",
                   "flat, tilted, held up in your hands"], 40, ["book"], ["phone"]),
    ("notebook_write", ["NOTEBOOK / paper notes: write in it, flip pages, move it",
                        "also loose sheets of paper"], 40, ["book"], ["phone"]),
    ("book_closed", ["CLOSED book / notebook on the desk, then stacked, then on your lap",
                     "move them to different places"], 25, ["book"], ["phone"]),
    ("negatives", ["NO phone, NO book: hold and move OTHER things",
                   "mouse, calculator, pen, wallet, keys, water bottle, cup, charger"], 45, [],
     ["phone", "book"]),
    ("earbuds_optional", ["OPTIONAL: put your earbuds / AirPods in, turn your head left and right",
                          "(press n to skip)"], 25, ["headphones"], []),
]


def draw(frame, lines, color, big=None):
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 34 + 30 * len(lines)), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(out, t, (12, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    if big:
        cv2.putText(out, big, (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)
    return out


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="camera index (0 = built-in webcam)")
    ap.add_argument("--session", default=time.strftime("session_%Y%m%d_%H%M"))
    ap.add_argument("--out", default=os.path.join(cfg["paths"]["work_dir"], "own_recordings"))
    args = ap.parse_args()

    out = os.path.join(args.out, args.session)
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"camera {args.cam} gives no image: try --cam 1")
    h, w = frame.shape[:2]
    fps = 15.0
    print(f"camera {args.cam}: {w}x{h}, recording at {fps:g} fps -> {out}")

    mpath = os.path.join(out, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {"session": args.session, "clips": {}}
    win = "Record your desk"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1100, 620)

    i = 0
    while i < len(CLIPS):
        key, text, secs, must, mustnot = CLIPS[i]
        # wait for SPACE, showing the live camera
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            title = [f"Clip {i + 1}/{len(CLIPS)}: {key}"] + text + ["SPACE = start   n = skip   r = redo previous   q = quit"]
            cv2.imshow(win, draw(frame, title, (0, 255, 255)))
            k = cv2.waitKey(30) & 0xFF
            if k in (ord(" "), ord("n"), ord("r"), ord("q")):
                break
        if k == ord("q"):
            break
        if k == ord("n"):
            i += 1
            continue
        if k == ord("r") and i > 0:
            i -= 1
            continue
        # record
        path = os.path.join(out, f"{key}.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        t0, last = time.time(), 0.0
        n = 0
        while True:
            el = time.time() - t0
            if el >= secs:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            if el - last >= 1.0 / fps - 1e-3:        # write at a steady 15 fps
                vw.write(frame)
                n += 1
                last = el
            cv2.imshow(win, draw(frame, ["RECORDING: " + key] + text, (0, 0, 255), f"{secs - el:4.1f} s"))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        vw.release()
        manifest["clips"][key] = {"file": os.path.basename(path), "seconds": round(time.time() - t0, 1),
                                  "frames": n, "must": must, "mustnot": mustnot}
        json.dump(manifest, open(mpath, "w"), indent=2)
        print(f"  saved {key}: {n} frames")
        i += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nsession '{args.session}': {len(manifest['clips'])} clips in {out}")
    print("Record another session in a different place / light, then run 14_label_own_data.py")


if __name__ == "__main__":
    main()
