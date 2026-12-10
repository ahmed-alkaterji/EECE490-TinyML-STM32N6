"""Train YOLOv8n (person, face, phone, book, laptop) at 320x320 for the STM32N6 NPU.

Why YOLOv8n: it is officially supported by ST's STM32N6 tooling and model zoo, ~3 M params,
plain conv/SiLU blocks that map well onto the Neural-ART accelerator in int8.

Usage:  python 03_train_detector.py            (fresh)
        python 03_train_detector.py --resume   (continue after a Colab disconnect)
"""
import argparse
import os
import shutil

from ultralytics import YOLO

from proctor_common import load_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()

    cfg = load_cfg()
    d = cfg["detector"]
    out = cfg["paths"]["out_dir"]
    data = os.path.join(cfg["paths"]["work_dir"], "proctor_det", "data.yaml")
    run_dir = os.path.join(out, "runs", "detector")
    last = os.path.join(run_dir, "weights", "last.pt")

    if args.resume and os.path.exists(last):
        YOLO(last).train(resume=True)
    else:
        YOLO(d["base_weights"]).train(
            data=data,
            imgsz=d["imgsz"],
            epochs=args.epochs or d["epochs"],
            batch=d["batch"],
            patience=d["patience"],
            project=os.path.join(out, "runs"),
            name="detector",
            exist_ok=True,
            cos_lr=True,
            close_mosaic=15,
            # augmentation tuned for a fixed desk camera
            degrees=5.0, translate=0.1, scale=0.5, fliplr=0.5,
            mosaic=1.0, mixup=0.05, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
            workers=8,
            seed=0,
            plots=True,
        )

    best = os.path.join(run_dir, "weights", "best.pt")
    shutil.copy(best, os.path.join(out, "detector_best.pt"))
    m = YOLO(best)
    metrics = m.val(data=data, imgsz=d["imgsz"], batch=d["batch"], plots=False)
    print("\nPer-class mAP50-95:")
    for i, n in enumerate(d["classes"]):
        print(f"  {n:>8}: {metrics.box.maps[i]:.3f}")
    print(f"mAP50 = {metrics.box.map50:.3f}   mAP50-95 = {metrics.box.map:.3f}")
    print(f"best weights -> {os.path.join(out, 'detector_best.pt')}")


if __name__ == "__main__":
    main()
