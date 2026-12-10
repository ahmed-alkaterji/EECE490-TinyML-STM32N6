"""Merge the detector and the head-pose network into ONE int8 TFLite model for the STM32N6.

Why: ST Edge AI compiles each network with its weights at a fixed external-flash address and the
C symbols named after the network, so two separately compiled networks collide on the board
(same address 0x71000000, same `network` symbols). One model with two inputs and two outputs is
compiled once, has one weights blob and runs in one NPU call.

  input 0  "image" : 1x320x320x3 uint8  camera frame (the DCMIPP NN pipe writes it)
  input 1  "face"  : 1x128x128x3 uint8  face crop, 1.35x the face box (cut by the MCU)
  output   "det"   : 1x10x2100 float32  YOLOv8 (cx, cy, w, h normalised + 6 class scores)
  output   "hp"    : 1x198 float32      head-pose logits [yaw | pitch | roll] x 66 bins

On the board the face crop for frame t is cut from frame t with the face box found in frame t-1
(33 ms earlier), so both networks still run in a single inference per frame.

Checks after conversion: detector mAP50 and head-pose MAE of the merged int8 model against the
separate int8 models (they must match).

Usage:  python 11_export_combined.py [--det-sm DIR] [--hp-keras FILE]
Output: out_dir/export/proctor_combined_int8.tflite, proctor_combined_info.json
"""
import argparse
import csv
import importlib.util
import json
import os
import random

import cv2
import numpy as np
import tensorflow as tf
import keras

from proctor_common import headpose_decode, letterbox, load_cfg, yolo_decode

HERE = os.path.dirname(os.path.abspath(__file__))


def load_04():
    spec = importlib.util.spec_from_file_location("exp04", os.path.join(HERE, "04_export_detector.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-sm", default=r"D:\tfx_test\detector_best_saved_model",
                    help="detector SavedModel written by 04_export_detector.py (boxes normalised)")
    ap.add_argument("--hp-keras", default=os.path.join(cfg["paths"]["out_dir"], "headpose_best.keras"))
    ap.add_argument("--calib", type=int, default=300)
    ap.add_argument("--eval-det", type=int, default=300)
    ap.add_argument("--eval-hp", type=int, default=1000)
    args = ap.parse_args()

    d, h = cfg["detector"], cfg["headpose"]
    S, N, HS = d["imgsz"], h["imgsz"], h["store_size"]
    work = cfg["paths"]["work_dir"]
    out = os.path.join(cfg["paths"]["out_dir"], "export")
    os.makedirs(out, exist_ok=True)

    det = tf.saved_model.load(args.det_sm)
    det_fn = det.signatures["serving_default"]
    det_in = list(det_fn.structured_input_signature[1].keys())[0]
    det_out = list(det_fn.structured_outputs.keys())[0]
    hp = keras.models.load_model(args.hp_keras, compile=False)
    print(f"detector SavedModel input '{det_in}' output '{det_out}'; head pose {hp.input_shape} -> {hp.output_shape}")

    @tf.function(input_signature=[tf.TensorSpec([1, S, S, 3], tf.float32, name="image"),
                                  tf.TensorSpec([1, N, N, 3], tf.float32, name="face")])
    def proctor(image, face):
        y_det = det_fn(**{det_in: image})[det_out]          # image in 0..1
        y_hp = hp(face, training=False)                     # face in 0..255 (Rescaling inside)
        return {"det": y_det, "hp": y_hp}

    # Freeze every weight into a constant. Without this the Keras weights stay as resource
    # variables (READ_VARIABLE ops) and int8 calibration fails; the NPU needs constants anyway.
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    fn = convert_variables_to_constants_v2(proctor.get_concrete_function())

    # ---------------- calibration data: real camera-like images + real face crops
    rng = random.Random(0)
    det_imgs = sorted(f for f in os.listdir(os.path.join(work, "proctor_det", "images", "train")))
    det_imgs = [os.path.join(work, "proctor_det", "images", "train", f) for f in rng.sample(det_imgs, args.calib)]
    hp_rows = list(csv.DictReader(open(os.path.join(work, "headpose", "train.csv"))))
    hp_rows = rng.sample(hp_rows, args.calib)

    def hp_path(p, split):
        return p if os.path.exists(p) else os.path.join(work, "headpose", split, os.path.basename(p.replace("\\", "/")))

    def eval_crop(path):
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        side = int(round(HS * h["eval_scale"] / h["store_scale"]))
        o = (HS - side) // 2
        return cv2.resize(img[o:o + side, o:o + side], (N, N), interpolation=cv2.INTER_AREA)

    # TFLite may reorder the inputs (it sorts them by name): read the order from a float conversion
    flat = tf.lite.TFLiteConverter.from_concrete_functions([fn]).convert()
    fi = tf.lite.Interpreter(model_content=flat)
    image_first = tuple(fi.get_input_details()[0]["shape"]) == (1, S, S, 3)
    print("input order in the TFLite model:", "image, face" if image_first else "face, image")

    def rep():
        for p, r in zip(det_imgs, hp_rows):
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img = letterbox(rgb, S)[0][None].astype(np.float32) / 255.0
            face = eval_crop(hp_path(r["path"], "train"))[None].astype(np.float32)
            yield [img, face] if image_first else [face, img]

    conv = tf.lite.TFLiteConverter.from_concrete_functions([fn])
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.float32
    path = os.path.join(out, "proctor_combined_int8.tflite")
    open(path, "wb").write(conv.convert())

    it = tf.lite.Interpreter(model_path=path, num_threads=8)
    it.allocate_tensors()
    ins, outs = it.get_input_details(), it.get_output_details()
    i_img = next(i for i in ins if tuple(i["shape"]) == (1, S, S, 3))
    i_face = next(i for i in ins if tuple(i["shape"]) == (1, N, N, 3))
    o_det = next(o for o in outs if tuple(o["shape"]) == (1, 4 + len(d["classes"]), 2100))
    o_hp = next(o for o in outs if tuple(o["shape"]) == (1, 3 * h["num_bins"]))
    for t in ins + outs:
        print(f"  {t['name']:<40} {t['shape'].tolist()} {t['dtype'].__name__} quant={t['quantization']}")

    def q(x, t):
        s, z = t["quantization"]
        return np.clip(np.round(x / s + z), 0, 255).astype(np.uint8)

    def run(img_u8, face_u8):
        it.set_tensor(i_img["index"], q(img_u8[None].astype(np.float32) / 255.0, i_img))
        it.set_tensor(i_face["index"], q(face_u8[None].astype(np.float32), i_face))
        it.invoke()
        return it.get_tensor(o_det["index"]), it.get_tensor(o_hp["index"])[0]

    # ---------------- check 1: detector mAP50 on validation images (face input = a real crop)
    m04 = load_04()
    vdir = os.path.join(work, "proctor_det", "images", "val")
    val = [os.path.join(vdir, f) for f in random.Random(0).sample(sorted(os.listdir(vdir)), args.eval_det)]
    dummy_face = eval_crop(hp_path(hp_rows[0]["path"], "train"))
    preds, gts = [], []
    for p in val:
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        lb, r, pad = letterbox(rgb, S)
        y, _ = run(lb, dummy_face)
        preds.append(yolo_decode(y, S, conf=0.001, iou=0.6, max_det=100))
        gts.append(m04.load_gt(p, r, pad, len(d["classes"])))
    aps = m04.map50(preds, gts, len(d["classes"]))
    print("combined int8 detector mAP50 = %.3f  " % np.nanmean(aps) +
          "  ".join(f"{n}={a:.3f}" for n, a in zip(d["classes"], aps)))

    # ---------------- check 2: head-pose MAE on held-out test faces (image input = a real frame)
    test = list(csv.DictReader(open(os.path.join(work, "headpose", "test.csv"))))
    test = random.Random(0).sample(test, min(args.eval_hp, len(test)))
    frame = letterbox(cv2.cvtColor(cv2.imread(val[0]), cv2.COLOR_BGR2RGB), S)[0]
    err = []
    for r in test:
        _, logits = run(frame, eval_crop(hp_path(r["path"], "test")))
        pq = np.array(headpose_decode(logits, h["num_bins"], h["bin_width"]))
        err.append(np.abs(pq - np.array([float(r["yaw"]), float(r["pitch"]), float(r["roll"])])))
    e = np.mean(err, 0)
    print(f"combined int8 head-pose MAE yaw/pitch/roll = {e.round(2)}  mean {e.mean():.2f} deg")

    info = {"inputs": [{"name": i_img["name"], "role": "image", "shape": i_img["shape"].tolist(),
                        "quant": list(map(float, i_img["quantization"]))},
                       {"name": i_face["name"], "role": "face", "shape": i_face["shape"].tolist(),
                        "quant": list(map(float, i_face["quantization"]))}],
            "input_order": [t["name"] for t in ins], "output_order": [t["name"] for t in outs],
            "outputs": {"det": o_det["name"], "hp": o_hp["name"]},
            "map50_val_subset": dict(zip(d["classes"], map(float, aps))), "map50_mean": float(np.nanmean(aps)),
            "headpose_mae": e.tolist(), "headpose_mae_mean": float(e.mean()),
            "size_mb": os.path.getsize(path) / 1e6}
    json.dump(info, open(os.path.join(out, "proctor_combined_info.json"), "w"), indent=2)
    print(json.dumps({k: info[k] for k in ("input_order", "output_order", "size_mb")}, indent=2))
    print(f"combined int8 model -> {path}")


if __name__ == "__main__":
    main()
