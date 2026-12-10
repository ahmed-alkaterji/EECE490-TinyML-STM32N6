"""Finish detector training on YOUR PC's GPU (e.g. RTX 4060) after Colab ran out of GPU time.

Needs two files downloaded from Google Drive (MyDrive/exam_proctor_n6/...):
  * cache/proctor_det.tar                       (the cleaned dataset, a few GB)
  * outputs/runs/detector/weights/last.pt       (the checkpoint Colab saved)

Ultralytics' --resume cannot be used here (the checkpoint stores Colab's /content/... paths),
so this continues training from last.pt with the learning rate where Colab stopped
(cosine schedule at epoch ~60/100) for the remaining epochs. Same data, same settings.

Usage (PowerShell, from this folder):
  .venv\\Scripts\\python.exe train_local_detector.py --tar D:\\Downloads\\proctor_det.tar --weights D:\\Downloads\\last.pt

Result: outputs\\detector_best.pt  -> upload it to MyDrive/exam_proctor_n6/outputs/detector_best.pt
and run 04_export_detector.py in Colab (a CPU runtime is enough for the export).
"""
import argparse
import os
import shutil
import tarfile

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, help="proctor_det.tar downloaded from Drive")
    ap.add_argument("--weights", required=True, help="last.pt downloaded from Drive")
    ap.add_argument("--work", default=r"D:\exam_work", help="where to extract the dataset")
    ap.add_argument("--epochs", type=int, default=40, help="remaining epochs (100 - where Colab stopped)")
    ap.add_argument("--batch", type=int, default=64, help="lower to 32 if you get CUDA out of memory")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = os.path.join(args.work, "proctor_det")
    if not os.path.exists(os.path.join(root, "data.yaml")):
        print(f"extracting {args.tar} -> {args.work} (a few minutes) ...", flush=True)
        os.makedirs(args.work, exist_ok=True)
        with tarfile.open(args.tar) as t:
            t.extractall(args.work, filter="data")
    # point data.yaml at the local copy instead of /content/work
    dy = os.path.join(root, "data.yaml")
    with open(dy) as f:
        meta = yaml.safe_load(f)
    meta["path"] = root
    with open(dy, "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print("classes:", meta["names"])

    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch does not see the GPU - check the CUDA install")
    print("GPU:", torch.cuda.get_device_name(0))

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "outputs")
    os.makedirs(out, exist_ok=True)
    m = YOLO(args.weights)
    m.train(
        data=dy, imgsz=320, epochs=args.epochs, batch=args.batch, workers=args.workers,
        project=os.path.join(out, "runs"), name="detector_local", exist_ok=True,
        # continue the Colab schedule: SGD, lr where cosine(60/100) left it, no warm-up
        optimizer="SGD", lr0=0.0035, lrf=0.03, momentum=0.937, warmup_epochs=0, cos_lr=True,
        close_mosaic=15, patience=40,
        degrees=5.0, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0, mixup=0.05,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, seed=0, plots=True,
    )
    best = os.path.join(out, "runs", "detector_local", "weights", "best.pt")
    shutil.copy(best, os.path.join(out, "detector_best.pt"))
    r = YOLO(best).val(data=dy, imgsz=320, batch=args.batch, plots=False)
    print("\nPer-class mAP50-95:")
    for i, n in meta["names"].items() if isinstance(meta["names"], dict) else enumerate(meta["names"]):
        print(f"  {n:>10}: {r.box.maps[int(i)]:.3f}")
    print(f"mAP50 = {r.box.map50:.3f}   mAP50-95 = {r.box.map:.3f}")
    print(f"\nDONE -> {os.path.join(out, 'detector_best.pt')}\n"
          f"Upload it to MyDrive/exam_proctor_n6/outputs/detector_best.pt, then run 04_export_detector.py in Colab.")


if __name__ == "__main__":       # required on Windows (DataLoader workers)
    main()
