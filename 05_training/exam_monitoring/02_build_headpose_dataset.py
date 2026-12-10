"""Build a clean head-pose dataset (yaw, pitch, roll in degrees) from face crops.

Train/val : 300W-LP  (122k synthesised large-pose faces, the standard head-pose training set)
Test      : AFLW2000-3D (the standard benchmark, 1969 images after the |angle|<=99 filter)

Source of 300W-LP (first that works):
  1. --300wlp-zip /path/300W-LP.zip   (or an extracted folder) - official 3DDFA archive
  2. TensorFlow Datasets "the300w_lp" (downloads automatically)

Each sample is cropped with the SAME definition used on the MCU (proctor_common.face_crop):
a square of side store_scale * face_box, stored at store_size px. Training random-crops inside
it, test / device use eval_scale. Labels -> CSV (path, yaw, pitch, roll).

Usage:  python 02_build_headpose_dataset.py [--300wlp-zip FILE] [--limit 2000]
"""
import argparse
import csv
import glob
import hashlib
import os
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

from proctor_common import download, face_crop, load_cfg

AFLW_URL = "http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/Database/AFLW2000-3D.zip"


def face_box_from_landmarks(pts):
    """68 landmarks (x, y) -> face box roughly matching a face-detector box (adds forehead)."""
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    h = y1 - y0
    return np.array([x0, y0 - 0.25 * h, x1, y1], np.float32)


def angles_ok(ypr):
    return np.all(np.abs(ypr) <= 99.0)


class Writer:
    def __init__(self, root, split, cfg):
        self.dir = os.path.join(root, split)
        os.makedirs(self.dir, exist_ok=True)
        self.rows, self.cfg, self.split = [], cfg, split

    def add(self, rgb, pts, ypr, name):
        box = face_box_from_landmarks(pts)
        if box[2] - box[0] < 20:
            return
        crop = face_crop(rgb, box, self.cfg["store_scale"], self.cfg["store_size"])
        p = os.path.join(self.dir, f"{len(self.rows):06d}.jpg")
        cv2.imwrite(p, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.rows.append([p, *[f"{v:.3f}" for v in ypr], name])

    def close(self):
        with open(os.path.join(os.path.dirname(self.dir), f"{self.split}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "yaw", "pitch", "roll", "source"])
            w.writerows(self.rows)
        print(f"[{self.split}] {len(self.rows)} samples")


def split_of(name, val_frac, test_frac):
    """Split by original photo / identity so pose variants of one face never leak across splits."""
    base = os.path.splitext(os.path.basename(name))[0].split("_Flip")[0]
    parts = base.split("_")
    key = "_".join(parts[:-1]) if len(parts) > 2 else base
    u = (int(hashlib.md5(key.encode()).hexdigest(), 16) % 10000) / 10000.0
    return "val" if u < val_frac else ("test" if u < val_frac + test_frac else "train")


def mat_pose(mat):
    """Pose_Para = [pitch, yaw, roll, tx, ty, tz, scale] in radians -> (yaw, pitch, roll) degrees."""
    p = np.asarray(mat["Pose_Para"]).reshape(-1)[:3] * 180.0 / np.pi
    return np.array([p[1], p[0], p[2]], np.float32)


# ----------------------------------------------------------------------------- 300W-LP raw
def iter_300wlp_raw(src, work):
    from scipy.io import loadmat
    if os.path.isfile(src) and src.endswith(".zip"):
        out = os.path.join(work, "300W_LP_raw")
        if not os.path.isdir(out):
            print("[300W-LP] extracting zip ...")
            with zipfile.ZipFile(src) as z:
                z.extractall(out)
        src = out
    mats = [m for m in glob.glob(os.path.join(src, "**", "*.mat"), recursive=True)
            if os.sep + "landmarks" + os.sep not in m and os.path.exists(m[:-4] + ".jpg")]
    print(f"[300W-LP] {len(mats)} raw samples in {src}")
    for m in mats:
        mat = loadmat(m)
        img = cv2.imread(m[:-4] + ".jpg")
        if img is None or "pt2d" not in mat:
            continue
        pts = np.asarray(mat["pt2d"], np.float32)
        pts = pts.T if pts.shape[0] == 2 else pts
        yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB), pts, mat_pose(mat), m


# ----------------------------------------------------------------------------- 300W-LP TFDS
def iter_300wlp_tfds(work):
    import tensorflow_datasets as tfds
    tfds.disable_progress_bar()          # its per-file bars flood the Colab output
    print("[300W-LP] first run downloads 2.7 GB and converts it (~15-20 min, little output) ...",
          flush=True)
    ds, info = tfds.load("the300w_lp", split="train", with_info=True,
                         data_dir=os.path.join(work, "tfds"))
    print(info.features)
    lm_key = "landmarks_2d" if "landmarks_2d" in info.features else "landmarks_origin"
    swap = None
    for i, ex in enumerate(tfds.as_numpy(ds)):
        img = ex["image"]
        h, w = img.shape[:2]
        pts = np.asarray(ex[lm_key], np.float32).reshape(68, 2)
        if pts.max() <= 1.5:
            pts = pts * np.array([w, h], np.float32)
        if swap is None:
            # eyebrows (17..26) are spread horizontally on upright faces -> detect (y, x) storage
            swap = np.ptp(pts[17:27, 1]) > np.ptp(pts[17:27, 0])
            print(f"[300W-LP tfds] landmarks stored as {'(y, x)' if swap else '(x, y)'}")
        if swap:
            pts = pts[:, ::-1] * (np.array([w, h]) / np.array([h, w]))
        pp = np.asarray(ex["pose_params"]).reshape(-1)[:3] * 180.0 / np.pi
        ypr = np.array([pp[1], pp[0], pp[2]], np.float32)
        # all synthetic pose variants of one photo share the same 3DMM shape -> identity key,
        # so variants of one person never end up in both train and test
        sid = hashlib.md5(np.round(np.asarray(ex["shape_params"]), 2).tobytes()).hexdigest()[:12]
        yield img, pts, ypr, f"tfds_{sid}_{i}"


# ----------------------------------------------------------------------------- AFLW2000
def iter_aflw2000(work, local_zip=""):
    from scipy.io import loadmat
    zp = local_zip or download(AFLW_URL, os.path.join(work, "AFLW2000-3D.zip"))
    out = os.path.join(work, "AFLW2000")
    if not os.path.isdir(out):
        with zipfile.ZipFile(zp) as z:
            z.extractall(work)
    for m in sorted(glob.glob(os.path.join(out, "*.mat"))):
        mat = loadmat(m)
        img = cv2.imread(m[:-4] + ".jpg")
        if img is None:
            continue
        pts = np.asarray(mat["pt3d_68"], np.float32)[:2].T
        yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB), pts, mat_pose(mat), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--300wlp-zip", dest="raw", default="", help="official 300W-LP zip or folder")
    ap.add_argument("--aflw-zip", default="", help="AFLW2000-3D.zip if you have it (official URL is down)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--debug-grid", type=int, default=36, help="save a visual check grid")
    args = ap.parse_args()

    cfg = load_cfg()
    h = cfg["headpose"]
    work = cfg["paths"]["work_dir"]
    root = os.path.join(work, "headpose")

    # test set: AFLW2000-3D if obtainable, else 5 % of 300W-LP identities held out
    aflw_rows = None
    try:
        te_a = Writer(root, "test", h)
        for rgb, pts, ypr, name in iter_aflw2000(work, args.aflw_zip):
            if angles_ok(ypr):
                te_a.add(rgb, pts, ypr, name)
        aflw_rows = len(te_a.rows)
    except Exception as e:  # noqa: BLE001
        print(f"[AFLW2000] not available ({e}).\n"
              f"           -> using 5 % of 300W-LP identities (never seen in training) as test set.")
    test_frac = 0.0 if aflw_rows else 0.05

    src = iter_300wlp_raw(args.raw, work) if args.raw else iter_300wlp_tfds(work)
    tr, va = Writer(root, "train", h), Writer(root, "val", h)
    te = te_a if aflw_rows else Writer(root, "test", h)
    out = {"train": tr, "val": va, "test": te}
    skipped = 0
    for n, (rgb, pts, ypr, name) in enumerate(tqdm(src, desc="300W-LP", mininterval=10)):
        if args.limit and n >= args.limit:
            break
        if not angles_ok(ypr):
            skipped += 1
            continue
        out[split_of(name, h["val_frac"], test_frac)].add(rgb, pts, ypr, name)
    for w in out.values():
        w.close()
    print(f"skipped {skipped} samples with |angle| > 99 deg; test set = "
          f"{'AFLW2000-3D' if aflw_rows else 'held-out 300W-LP identities'}")

    # visual sanity check: crops with yaw/pitch/roll printed on them
    rows = tr.rows[:: max(1, len(tr.rows) // max(1, args.debug_grid))][:args.debug_grid]
    tiles = []
    for p, y, pi, r, _ in rows:
        im = cv2.imread(p)
        cv2.putText(im, f"y{float(y):.0f} p{float(pi):.0f} r{float(r):.0f}", (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
        tiles.append(im)
    if tiles:
        cols = 6
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(os.path.join(root, "check_grid.jpg"), grid)
        print(f"visual check -> {os.path.join(root, 'check_grid.jpg')}")


if __name__ == "__main__":
    main()
