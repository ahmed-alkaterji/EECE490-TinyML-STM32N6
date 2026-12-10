"""Detector accuracy per class AND per image source, on the validation images.

The overall mAP mixes very different images: COCO's "book" boxes are mostly spines on
bookshelves, which says little about notes on an exam desk. This splits the validation set into
  exam      = Roboflow proctoring sets + MSU OEP exam frames (the scenario we care about)
  coco      = COCO 2017 everyday scenes
  openimages= Open Images V7 (only if it is in the dataset)
and reports mAP50 per class for each, plus all together.

Usage:  python 16_eval_by_source.py --weights outputs/detector_best.pt [--data-root D:/exam_work/proctor_det]
                                    [--extra-val D:/exam_work/oi_det]   (also score another YOLO val set)
"""
import argparse
import glob
import json
import os
import tempfile

import yaml
from ultralytics import YOLO

from proctor_common import load_cfg

GROUPS = {"exam": ("rf_", "oep_"), "coco": ("coco_",), "openimages": ("oi_",)}


def val_on(model, imgs, names, imgsz, tag, tmp):
    lst = os.path.join(tmp, f"{tag}.txt")
    open(lst, "w").write("\n".join(imgs))
    dy = os.path.join(tmp, f"{tag}.yaml")
    yaml.safe_dump({"path": tmp, "train": lst, "val": lst, "names": {i: n for i, n in enumerate(names)}},
                   open(dy, "w"))
    m = model.val(data=dy, imgsz=imgsz, batch=64, plots=False, verbose=False, project=tmp, name=tag)
    per = {}
    for i, c in enumerate(m.box.ap_class_index):
        per[names[int(c)]] = round(float(m.box.ap50[i]), 3)
    return {"images": len(imgs), "map50": round(float(m.box.map50), 3), "map50_95": round(float(m.box.map), 3),
            "per_class_map50": per}


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(cfg["paths"]["out_dir"], "detector_best.pt"))
    ap.add_argument("--data-root", default=os.path.join(cfg["paths"]["work_dir"], "proctor_det"))
    ap.add_argument("--extra-val", nargs="*", default=[], help="other YOLO roots whose images/val to score")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    names, imgsz = cfg["detector"]["classes"], cfg["detector"]["imgsz"]
    model = YOLO(args.weights)
    val = sorted(glob.glob(os.path.join(args.data_root, "images", "val", "*.jpg")))
    res = {"weights": args.weights}
    with tempfile.TemporaryDirectory() as tmp:
        for g, pref in GROUPS.items():
            imgs = [p for p in val if os.path.basename(p).startswith(pref)]
            if imgs:
                res[g] = val_on(model, imgs, names, imgsz, g, tmp)
        res["all"] = val_on(model, val, names, imgsz, "all", tmp)
        for i, root in enumerate(args.extra_val):
            imgs = sorted(glob.glob(os.path.join(root, "images", "val", "*.jpg")))
            if imgs:
                res[os.path.basename(os.path.normpath(root))] = val_on(model, imgs, names, imgsz, f"extra{i}", tmp)

    print(f"\n===== mAP50 per class and source: {os.path.basename(args.weights)} =====")
    print(f"{'source':<12}{'images':>8}{'all':>8} " + " ".join(f"{n[:10]:>10}" for n in names))
    for g, r in res.items():
        if g == "weights":
            continue
        print(f"{g:<12}{r['images']:>8}{r['map50']:>8.3f} " +
              " ".join(f"{r['per_class_map50'].get(n, float('nan')):>10.3f}" for n in names))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
