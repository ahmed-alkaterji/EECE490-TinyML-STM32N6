"""Turn YOUR OWN recordings into a labelled YOLO dataset (the most valuable data you can add).

The detector will see one examinee and a desk from the board's camera position, with your
lighting and your room. Public datasets never match that exactly, so 10-20 short clips
recorded in that setup improve accuracy more than anything else.

  1. Record videos (phone or laptop webcam placed WHERE THE BOARD WILL BE), see README
     "Recording protocol". Put them (and/or photos) in one folder.
  2. python 08_autolabel_own_data.py --src /content/drive/MyDrive/my_recordings --out /content/work/own1
     -> frames every 1 s, near-duplicates removed, all classes labelled by the teachers
        (SCRFD faces, YOLOv8x person/phone/book/screen, YOLO-World headphones...).
  3. REVIEW: zip the output folder, upload it to Roboflow (free) or CVAT, fix wrong/missing
     boxes, export again as "YOLOv8", unzip. (Skipping review still helps, but reviewed labels
     are better.)
  4. Add the folder to config.yaml -> data.own_data_dirs (its labels are then used as-is)
     and rebuild the dataset.

Split: by video (80 % train / 20 % val), so frames of one clip never land in both.
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from proctor_common import load_cfg
from teachers import DatasetWriter, LabelFiller, iter_video_frames

VID = (".mp4", ".avi", ".mov", ".mkv", ".webm")
IMG = (".jpg", ".jpeg", ".png", ".bmp")
COLORS = [(200, 200, 200), (0, 200, 0), (0, 0, 255), (255, 0, 255), (0, 165, 255), (255, 200, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args()

    cfg = load_cfg()
    names = cfg["detector"]["classes"]
    files = sorted(f for f in glob.glob(os.path.join(args.src, "**", "*"), recursive=True)
                   if f.lower().endswith(VID + IMG))
    if not files:
        raise SystemExit(f"no videos/images found in {args.src}")
    vids = [f for f in files if f.lower().endswith(VID)]
    imgs = [f for f in files if f.lower().endswith(IMG)]
    rng = random.Random(0)
    val_vids = set(rng.sample(vids, max(1, int(round(len(vids) * args.val_frac))))) if len(vids) > 1 else set()

    W = DatasetWriter(args.out, names, cfg["data"]["max_side"], cfg["data"]["min_box_px"])
    filler = LabelFiller(names, cfg["data"]["teachers"], os.path.join(cfg["paths"]["work_dir"], "cache"))

    def label(split, bgr, stem):
        boxes = filler.fill(bgr, [], set(), use_world=True)
        W.add(split, bgr, boxes, "own", stem)

    for v in vids:
        split = "val" if v in val_vids else "train"
        base = os.path.splitext(os.path.basename(v))[0]
        for t, bgr in tqdm(iter_video_frames(v, args.every), desc=os.path.basename(v)):
            label(split, bgr, f"{base}_{int(t * 10):06d}")
    for p in tqdm(imgs, desc="images"):
        bgr = cv2.imread(p)
        if bgr is not None:
            label("val" if rng.random() < args.val_frac else "train", bgr,
                  os.path.splitext(os.path.basename(p))[0])

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        yaml.safe_dump({"path": args.out, "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, f, sort_keys=False)
    with open(os.path.join(args.out, "autolabel_meta.json"), "w") as f:
        json.dump({"source": args.src, "stats": W.stats, "duplicates": W.dupes,
                   "note": "labels produced by teachers; review before training if possible"}, f, indent=2)

    # preview grid for a quick visual check
    ims = sorted(glob.glob(os.path.join(args.out, "images", "train", "*.jpg")))
    tiles = []
    for p in rng.sample(ims, min(12, len(ims))):
        im = cv2.resize(cv2.imread(p), (320, 240))
        lp = p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)[:-4] + ".txt"
        for ln in open(lp).read().split("\n"):
            if ln:
                c, cx, cy, bw, bh = map(float, ln.split())
                c = int(c)
                p0 = (int((cx - bw / 2) * 320), int((cy - bh / 2) * 240))
                p1 = (int((cx + bw / 2) * 320), int((cy + bh / 2) * 240))
                cv2.rectangle(im, p0, p1, COLORS[c % len(COLORS)], 2)
                cv2.putText(im, names[c], (p0[0], p0[1] - 2), 0, 0.45, COLORS[c % len(COLORS)], 1)
        tiles.append(im)
    while tiles and len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    if tiles:
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(os.path.join(args.out, "preview.jpg"), grid)
    print(json.dumps(W.stats, indent=2))
    print(f"dataset -> {args.out}   (preview.jpg inside)")


if __name__ == "__main__":
    main()
