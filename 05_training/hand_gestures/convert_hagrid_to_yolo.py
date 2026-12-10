"""Convert a HaGRID sample (e.g. cj-mills/hagrid-sample-30k-384p) to YOLO Darknet format
for the STM32 model zoo (dataset_name: darknet_yolo, format: darknet_yolo).

HaGRID annotations: one JSON per gesture, {image_id: {"bboxes": [[x, y, w, h], ...] (normalized,
top-left), "labels": [...], "user_id": ...}}.
YOLO output: one .txt per image, lines "class_id cx cy w h" (normalized, box center).

Only images whose gesture file is one of our gestures are kept. Inside those images, boxes are kept
if their label is one of CLASSES (this keeps "no_gesture" boxes for the second, idle hand).
The train/val/test split is done by user_id, so the same person never appears in two splits.

Usage:
    py scripts/convert_hagrid_to_yolo.py --src data/hagrid-30k --dst data/hagrid_yolo
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

# Media-control gestures. Order = class id. Keep this list in sync with the model zoo YAML class_names.
CLASSES = ["like", "dislike", "palm", "fist", "peace", "ok", "no_gesture"]
GESTURES = [c for c in CLASSES if c != "no_gesture"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def split_for(user_id: str, val: float, test: float) -> str:
    """Deterministic split by person: same user_id -> same split every run."""
    h = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < test:
        return "test"
    if h < test + val:
        return "val"
    return "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Unzipped HaGRID sample folder")
    ap.add_argument("--dst", type=Path, required=True, help="Output folder")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    args = ap.parse_args()

    # Index every image by its id (file stem); the sample nests images in per-gesture folders.
    images = {p.stem: p for p in args.src.rglob("*") if p.suffix.lower() in IMG_EXTS}
    ann_files = {p.stem: p for p in args.src.rglob("*.json")}
    print(f"found {len(images)} images and {len(ann_files)} annotation files")

    missing = [g for g in GESTURES if g not in ann_files]
    if missing:
        raise SystemExit(f"no annotation JSON for: {missing}. Found: {sorted(ann_files)}")

    if args.dst.exists():
        shutil.rmtree(args.dst)
    for s in ("train", "val", "test"):
        (args.dst / s / "images").mkdir(parents=True)
        (args.dst / s / "labels").mkdir(parents=True)

    box_counts = {s: Counter() for s in ("train", "val", "test")}
    img_counts = Counter()
    no_image = skipped_boxes = 0

    for gesture in GESTURES:
        anns = json.loads(ann_files[gesture].read_text())
        for image_id, a in anns.items():
            img = images.get(image_id)
            if img is None:
                no_image += 1
                continue
            lines = []
            for (x, y, w, h), label in zip(a["bboxes"], a["labels"]):
                if label not in CLASSES:
                    skipped_boxes += 1
                    continue
                # Clip to the image, then convert top-left to center.
                x0, y0 = max(0.0, x), max(0.0, y)
                x1, y1 = min(1.0, x + w), min(1.0, y + h)
                if x1 <= x0 or y1 <= y0:
                    skipped_boxes += 1
                    continue
                cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                lines.append(f"{CLASSES.index(label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                continue
            split = split_for(a.get("user_id", image_id), args.val, args.test)
            out = args.dst / split
            shutil.copy2(img, out / "images" / img.name)
            (out / "labels" / f"{img.stem}.txt").write_text("\n".join(lines) + "\n")
            img_counts[split] += 1
            for ln in lines:
                box_counts[split][CLASSES[int(ln.split()[0])]] += 1

    (args.dst / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    print(f"annotations without an image: {no_image}, boxes dropped: {skipped_boxes}")
    print(f"{'split':<6}{'images':>8}  " + "  ".join(f"{c:>10}" for c in CLASSES))
    for s in ("train", "val", "test"):
        print(f"{s:<6}{img_counts[s]:>8}  " + "  ".join(f"{box_counts[s][c]:>10}" for c in CLASSES))


if __name__ == "__main__":
    main()
