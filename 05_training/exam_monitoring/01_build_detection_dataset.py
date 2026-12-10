"""Build the clean detection dataset for single-examinee proctoring.

Classes: person, face, phone, headphones, book, screen   (config.yaml -> detector.classes)

Sources, from most to least in-domain (each can be switched off in config.yaml -> data):
  1. Roboflow Universe proctoring datasets: webcam images of examinees (phone/person labels)
  2. MSU OEP videos: real single-examinee webcam recordings; frames auto-labelled
  3. Open Images V7: phones in hands, headphones, tablets, books (diverse, many images)
  4. COCO 2017: exhaustive labels plus hard negatives (remotes, mice, cups...)
  5. Your own recordings (08_autolabel_own_data.py output, reviewed): --extra DIR

Cleaning applied to everything (teachers.DatasetWriter / LabelFiller):
  * undecodable images dropped, resized to <= 640 px
  * exact / near-exact duplicates removed (dHash), including train<->val leakage
  * class names mapped (cellphone, mobile phone, earbuds, tablet ... -> our classes)
  * boxes clipped, tiny boxes removed
  * MISSING LABELS FILLED by teacher models (face, person, phone, book, screen, headphones)
  * COCO crowd images dropped

Usage:
  python 01_build_detection_dataset.py                    # everything enabled in config
  python 01_build_detection_dataset.py --only coco oep    # selected sources
  python 01_build_detection_dataset.py --limit 100        # quick test (per source/split)
"""
import argparse
import glob
import json
import os
import random
import shutil
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import yaml
from tqdm import tqdm

from proctor_common import download, load_cfg
from teachers import ALIASES, DatasetWriter, LabelFiller, iter_video_frames

COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


# ============================================================================ helpers
def fetch(url, dst):
    if os.path.exists(dst):
        return dst
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            if cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError("undecodable")
            with open(dst, "wb") as f:
                f.write(r.content)
            return dst
        except Exception:  # noqa: BLE001
            continue
    return None


def read_yolo_folder(img_dir, src_names, names):
    """Yield (stem, bgr, boxes, labelled_classes) from a YOLO split folder."""
    remap = {}
    for i, n in enumerate(src_names):
        key = str(n).strip().lower()
        tgt = ALIASES.get(key, key)
        if tgt in names:
            remap[i] = tgt
    lbl_dir = img_dir.replace(os.sep + "images", os.sep + "labels")
    for fn in sorted(os.listdir(img_dir)):
        bgr = cv2.imread(os.path.join(img_dir, fn))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        stem = os.path.splitext(fn)[0]
        boxes = []
        lp = os.path.join(lbl_dir, stem + ".txt")
        if os.path.exists(lp):
            for row in open(lp).read().strip().splitlines():
                v = row.split()
                if len(v) < 5 or int(v[0]) not in remap:
                    continue
                if len(v) > 5:                                    # polygon -> bbox
                    xy = np.array(v[1:], np.float32).reshape(-1, 2)
                    x0, y0 = xy.min(0)
                    x1, y1 = xy.max(0)
                else:
                    cx, cy, bw, bh = [float(t) for t in v[1:]]
                    x0, y0, x1, y1 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                boxes.append((remap[int(v[0])], x0 * w, y0 * h, x1 * w, y1 * h))
        yield stem, bgr, boxes, set(remap.values())


def yolo_splits(root):
    """Roboflow layout (train/valid/test + images) or ultralytics layout (images/train ...)."""
    out = []
    for src, dst in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "val")):
        for d in (os.path.join(root, src, "images"), os.path.join(root, "images", src)):
            if os.path.isdir(d):
                out.append((d, dst))
    return out


def load_names(root):
    with open(os.path.join(root, "data.yaml")) as f:
        meta = yaml.safe_load(f)
    n = meta["names"]
    return n if isinstance(n, list) else [n[k] for k in sorted(n)]


# ============================================================================ sources
def src_roboflow(cfg, W, filler, names, limit):
    rc = cfg["data"]["roboflow"]
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key:
        print("[roboflow] ROBOFLOW_API_KEY not set -> skipping (add it as a Colab secret)")
        return
    from roboflow import Roboflow
    rf = Roboflow(api_key=key)
    for p in rc["projects"]:
        dst = os.path.join(cfg["paths"]["work_dir"], "raw", "roboflow", p["project"])
        if not os.path.exists(os.path.join(dst, "data.yaml")):
            try:
                proj = rf.workspace(p["workspace"]).project(p["project"])
                versions = [p["version"]] if p.get("version") else list(range(15, 0, -1))
                for v in versions:
                    try:
                        proj.version(v).download("yolov8", location=dst, overwrite=True)
                        print(f"[roboflow] {p['project']} v{v} downloaded")
                        break
                    except Exception:  # noqa: BLE001
                        continue
            except Exception as e:  # noqa: BLE001
                print(f"[roboflow] {p['project']} failed: {e}")
                continue
        if not os.path.exists(os.path.join(dst, "data.yaml")):
            continue
        src_names = load_names(dst)
        print(f"[roboflow] {p['project']} classes: {src_names}")
        n_tr = 0
        for img_dir, split in yolo_splits(dst):
            files = 0
            for stem, bgr, boxes, labelled in tqdm(read_yolo_folder(img_dir, src_names, names),
                                                   desc=f"roboflow {p['project'][:20]}/{split}"):
                if split == "train" and n_tr >= rc["max_train_per_project"]:
                    break
                if limit and files >= limit:
                    break
                boxes = filler.fill(bgr, boxes, labelled)
                if W.add(split, bgr, boxes, f"rf_{p['project'][:12]}", stem):
                    files += 1
                    n_tr += split == "train"


def src_oep(cfg, W, filler, names, limit):
    oc = cfg["data"]["oep"]
    try:
        import kagglehub
        root = kagglehub.dataset_download(oc["kaggle_handle"])
    except Exception as e:  # noqa: BLE001
        print(f"[oep] download failed ({e}). Set KAGGLE_USERNAME / KAGGLE_KEY. Skipping.")
        return
    vids = sorted(v for v in glob.glob(os.path.join(root, "**", "*1.avi"), recursive=True))
    if not vids:
        print(f"[oep] no webcam videos (*1.avi) under {root} -> skipping")
        return
    subjects = sorted({os.path.dirname(v) for v in vids})
    unit = (lambda v: os.path.dirname(v)) if len(subjects) >= 3 else (lambda v: v)
    units = sorted({unit(v) for v in vids})
    n_test = max(1, int(round(len(units) * oc["test_frac"])))
    test_units = set(units[-n_test:])
    test_vids = [v for v in vids if unit(v) in test_units]
    with open(os.path.join(cfg["paths"]["work_dir"], "oep_split.json"), "w") as f:
        json.dump({"root": root, "train_videos": [v for v in vids if v not in test_vids],
                   "test_videos": test_vids}, f, indent=2)
    print(f"[oep] {len(units)} subjects, {len(vids)} webcam videos; held-out test videos: "
          f"{[os.path.basename(v) for v in test_vids]}")
    for v in vids:
        split = "val" if v in test_vids else "train"
        every = oc["frame_every_s"] * (2 if split == "val" else 1)
        cap = limit or oc["max_frames_per_video"]
        for t, bgr in tqdm(iter_video_frames(v, every, cap), desc=f"oep {os.path.basename(v)}"):
            boxes = filler.fill(bgr, [], set(), use_world=True)
            W.add(split, bgr, boxes, "oep", f"{os.path.basename(v)[:-4]}_{int(t * 10):06d}")


def src_open_images(cfg, W, filler, names, limit):
    oc = cfg["data"]["open_images"]
    try:
        import fiftyone.zoo as foz
    except ImportError:
        print("[openimages] fiftyone not installed -> skipping")
        return
    # The OI *train* split needs a 2.3 GB label CSV that exhausts Colab's 12 GB RAM, so we use
    # the OI *test* split (125k images, ~80 MB labels) for training and OI validation for val.
    print("[openimages] downloading label files (~100 MB) + images ...", flush=True)
    for split, oi_split in (("train", "test"), ("val", "validation")):
        for cls, n in oc["train_per_class"].items():
            n = oc["val_per_class"] if split == "val" else n
            n = min(n, limit) if limit else n
            try:
                ds = foz.load_zoo_dataset(
                    "open-images-v7", split=oi_split, label_types=["detections"], classes=[cls],
                    max_samples=n, shuffle=True, seed=0, only_matching=False,
                    dataset_name=f"oi_{oi_split}_{cls.replace(' ', '_')}_{n}")
            except Exception as e:  # noqa: BLE001
                print(f"[openimages] {cls}/{oi_split} failed: {e}")
                continue
            field = "ground_truth" if ds.has_sample_field("ground_truth") else "detections"
            for s in tqdm(ds, desc=f"openimages {cls}/{split}"):
                bgr = cv2.imread(s.filepath)
                if bgr is None:
                    continue
                h, w = bgr.shape[:2]
                boxes = []
                dets = s[field].detections if s[field] is not None else []
                for d in dets:
                    if d.label in oc["map"]:
                        x, y, bw, bh = d.bounding_box
                        boxes.append((oc["map"][d.label], x * w, y * h, (x + bw) * w, (y + bh) * h))
                # Open Images is not exhaustive -> only headphones are trusted, rest filled
                boxes = filler.fill(bgr, boxes, {"headphones"})
                W.add(split, bgr, boxes, "oi", os.path.splitext(os.path.basename(s.filepath))[0])


def src_coco(cfg, W, filler, names, limit):
    cc = cfg["data"]["coco"]
    work = cfg["paths"]["work_dir"]
    zp = download(COCO_ANN, os.path.join(work, "raw", "coco", "annotations_trainval2017.zip"))
    ann_dir = os.path.dirname(zp)
    with zipfile.ZipFile(zp) as z:
        for m in ("annotations/instances_train2017.json", "annotations/instances_val2017.json"):
            if not os.path.exists(os.path.join(ann_dir, m)):
                z.extract(m, ann_dir)
    rng = random.Random(0)
    for split, cs in (("train", "train2017"), ("val", "val2017")):
        with open(os.path.join(ann_dir, "annotations", f"instances_{cs}.json")) as f:
            js = json.load(f)
        cat = {c["id"]: c["name"] for c in js["categories"]}
        per_img, crowd, hard = defaultdict(list), set(), set()
        for a in js["annotations"]:
            n = cat[a["category_id"]]
            if n in cc["hard_negative_classes"]:
                hard.add(a["image_id"])
            if n not in cc["map"]:
                continue
            if a.get("iscrowd", 0):
                crowd.add(a["image_id"])
                continue
            x, y, bw, bh = a["bbox"]
            per_img[a["image_id"]].append((cc["map"][n], x, y, x + bw, y + bh))
        rare, person_only = [], []
        for iid, b in per_img.items():
            if iid not in crowd:
                (person_only if all(t[0] == "person" for t in b) else rare).append(iid)
        rng.shuffle(person_only)
        cap = cc["max_person_only_train"] if split == "train" else cc["max_person_only_val"]
        chosen = set(rare) | set(person_only[:cap])
        hn = [i for i in hard if i not in chosen and i not in crowd]
        rng.shuffle(hn)
        hn_cap = cc["max_hard_negative_train"] if split == "train" else cc["max_hard_negative_train"] // 8
        chosen |= set(hn[:hn_cap])
        bg = [im["id"] for im in js["images"] if im["id"] not in per_img and im["id"] not in hard
              and im["id"] not in crowd]
        rng.shuffle(bg)
        chosen |= set(bg[:int(cc["background_frac"] * len(chosen))])
        imgs = {im["id"]: im for im in js["images"]}
        items = [imgs[i] for i in sorted(chosen)]
        if limit:
            items = items[:limit]
        del js
        raw = os.path.join(work, "raw", "coco", cs)
        os.makedirs(raw, exist_ok=True)
        with ThreadPoolExecutor(32) as ex:
            paths = list(tqdm(ex.map(lambda im: fetch(im["coco_url"], os.path.join(raw, im["file_name"])),
                                     items), total=len(items), desc=f"coco download {split}"))
        for im, p in tqdm(list(zip(items, paths)), desc=f"coco label {split}"):
            if p is None:
                continue
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            # COCO labels person/phone/book/screen exhaustively -> only face (and headphones,
            # which COCO lacks and the teachers cannot find reliably here) are filled
            boxes = filler.fill(bgr, per_img.get(im["id"], []),
                                {"person", "phone", "book", "screen", "headphones"})
            W.add(split, bgr, boxes, "coco", os.path.splitext(im["file_name"])[0])


def src_extra(dirs, W, filler, names, limit, trusted_dirs=()):
    """trusted = own data (auto-labelled and/or reviewed by you): labels used as-is.
    Other folders (e.g. another public YOLO dataset) get their missing classes filled."""
    for d in dirs:
        src_names = load_names(d)
        trusted = d in trusted_dirs or os.path.exists(os.path.join(d, "autolabel_meta.json"))
        tag = "own_" + os.path.basename(os.path.normpath(d)).replace(" ", "_")[:16]
        for img_dir, split in yolo_splits(d):
            for k, (stem, bgr, boxes, labelled) in enumerate(
                    tqdm(read_yolo_folder(img_dir, src_names, names), desc=f"{tag}/{split}")):
                if limit and k >= limit:
                    break
                if not trusted:
                    boxes = filler.fill(bgr, boxes, labelled, use_world=True)
                W.add(split, bgr, boxes, tag, stem)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], help="roboflow oep open_images coco extra")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra YOLO folders; missing classes are filled by teachers "
                         "(put your reviewed own data in config data.own_data_dirs instead)")
    ap.add_argument("--limit", type=int, default=0, help="quick test: max images per source/split")
    ap.add_argument("--keep", action="store_true", help="do not delete an existing dataset")
    args = ap.parse_args()

    cfg = load_cfg()
    names = cfg["detector"]["classes"]
    dc = cfg["data"]
    root = os.path.join(cfg["paths"]["work_dir"], "proctor_det")
    if os.path.isdir(root) and not args.keep:
        shutil.rmtree(root)
    W = DatasetWriter(root, names, dc["max_side"], dc["min_box_px"])
    filler = LabelFiller(names, dc["teachers"], os.path.join(cfg["paths"]["work_dir"], "cache"))

    def on(name):
        return (not args.only or name in args.only) and dc.get(name, {"enabled": True}).get("enabled", True)

    if on("roboflow"):
        src_roboflow(cfg, W, filler, names, args.limit)
    if on("oep"):
        src_oep(cfg, W, filler, names, args.limit)
    if on("open_images"):
        src_open_images(cfg, W, filler, names, args.limit)
    if on("coco"):
        src_coco(cfg, W, filler, names, args.limit)
    own = list(dc.get("own_data_dirs") or [])
    extra = own + args.extra
    if extra and (not args.only or "extra" in args.only):
        src_extra(extra, W, filler, names, args.limit, trusted_dirs=set(own))

    with open(os.path.join(root, "data.yaml"), "w") as f:
        yaml.safe_dump({"path": root, "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, f, sort_keys=False)
    with open(os.path.join(root, "stats.json"), "w") as f:
        json.dump({"per_source": W.stats, "duplicates_removed": W.dupes}, f, indent=2)

    cols = ["images_train", "images_val"] + names
    print("\n===== dataset summary (boxes per class) =====")
    print(f"{'source':>18} " + " ".join(f"{c[:10]:>10}" for c in cols))
    tot = defaultdict(int)
    for s, st in W.stats.items():
        print(f"{s[:18]:>18} " + " ".join(f"{st.get(c, 0):>10}" for c in cols))
        for c in cols:
            tot[c] += st.get(c, 0)
    print(f"{'TOTAL':>18} " + " ".join(f"{tot[c]:>10}" for c in cols))
    print(f"duplicates removed: {W.dupes}")
    print(f"data.yaml -> {os.path.join(root, 'data.yaml')}")


if __name__ == "__main__":
    main()
