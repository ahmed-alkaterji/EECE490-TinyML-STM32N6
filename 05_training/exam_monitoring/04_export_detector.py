"""Export the detector to a fully-int8 TFLite for STM32N6 (Neural-ART NPU).

Pipeline (same recipe as ST's YOLOv8 STM32N6 flow):
  best.pt --(ultralytics)--> TF SavedModel (NHWC, float, input in [0,1])
          --(TFLiteConverter + calibration images)--> int8 weights/activations,
             uint8 input (raw camera pixels, scale 1/255), float32 output, per-channel.

Then it measures mAP@0.5 of the float model vs the int8 model on validation images so you
can see the quantisation loss before flashing.

Outputs (out_dir/export/):  detector_int8.tflite, detector_float32.tflite, labels.txt,
                            detector_info.json
"""
import glob
import json
import os
import random
import shutil

import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from proctor_common import letterbox, load_cfg, tflite_interpreter, tflite_run, yolo_decode


def load_gt(img_path, r, pad, nc):
    lp = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    lp = os.path.splitext(lp)[0] + ".txt"
    h, w = cv2.imread(img_path).shape[:2]
    gt = []
    if os.path.exists(lp):
        for row in open(lp).read().strip().splitlines():
            c, cx, cy, bw, bh = [float(v) for v in row.split()]
            x0, y0 = (cx - bw / 2) * w * r + pad[0], (cy - bh / 2) * h * r + pad[1]
            x1, y1 = (cx + bw / 2) * w * r + pad[0], (cy + bh / 2) * h * r + pad[1]
            gt.append([x0, y0, x1, y1, c])
    return np.array(gt, np.float32).reshape(-1, 5)


def iou_1n(b, bs):
    xx1, yy1 = np.maximum(b[0], bs[:, 0]), np.maximum(b[1], bs[:, 1])
    xx2, yy2 = np.minimum(b[2], bs[:, 2]), np.minimum(b[3], bs[:, 3])
    inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
    a = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter + 1e-9)


def map50(preds, gts, nc):
    aps = []
    for c in range(nc):
        recs, npos = [], 0
        for p, g in zip(preds, gts):
            gc = g[g[:, 4] == c]
            npos += len(gc)
            used = np.zeros(len(gc), bool)
            pc = p[p[:, 5] == c]
            for d in pc[np.argsort(-pc[:, 4])]:
                tp = 0
                if len(gc):
                    ious = iou_1n(d, gc)
                    j = int(ious.argmax())
                    if ious[j] >= 0.5 and not used[j]:
                        used[j], tp = True, 1
                recs.append((d[4], tp))
        if npos == 0:
            aps.append(float("nan"))
            continue
        recs.sort(key=lambda t: -t[0])
        tp = np.cumsum([t for _, t in recs]) if recs else np.zeros(1)
        fp = np.cumsum([1 - t for _, t in recs]) if recs else np.zeros(1)
        rec, prec = tp / npos, tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        aps.append(float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])))
    return aps


def evaluate(tfl, imgs, imgsz, nc):
    it = tflite_interpreter(tfl)
    preds, gts = [], []
    for p in imgs:
        rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        lb, r, pad = letterbox(rgb, imgsz)
        preds.append(yolo_decode(tflite_run(it, lb, 255.0), imgsz, conf=0.001, iou=0.6, max_det=100))
        gts.append(load_gt(p, r, pad, nc))
    return map50(preds, gts, nc)


def export_saved_model(best, imgsz):
    """best.pt -> ONNX (ultralytics) -> TF SavedModel (onnx2tf).

    Not YOLO.export(format="saved_model"): with onnx2tf >= 2.x ultralytics uses the new
    'flatbuffer_direct' backend, which writes only .tflite files and no SavedModel, so the
    calibrated int8 conversion below could not load it. Asking onnx2tf for its classic
    'tf_converter' backend gives a real SavedModel (NHWC float input, output (1, 4+nc, N)).

    Boxes are divided by imgsz inside the graph, so cx,cy,w,h AND class scores are all in 0..1.
    Otherwise the final concat holds pixels (0..320) next to probabilities (0..1); int8 then
    uses one scale for both and the class scores collapse (mAP50 0.67 -> 0.28 measured)."""
    import onnx2tf
    import onnxslim
    import torch
    from ultralytics.nn.modules import Detect

    net = YOLO(best).model.float().fuse().eval()
    heads = [m for m in net.modules() if isinstance(m, Detect)]
    for m in heads:
        m.export, m.format, m.dynamic = True, "onnx", False
    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad():
        net(x)                                   # builds the cached anchors/strides for this size
    for m in heads:
        m.strides = m.strides / imgsz            # boxes come out normalised; no extra slice/concat ops

    onnx_path = os.path.splitext(best)[0] + ".onnx"
    torch.onnx.export(net, x, onnx_path, opset_version=17, input_names=["images"],
                      output_names=["output0"], dynamo=False)
    onnxslim.slim(onnx_path, onnx_path)
    sm_dir = os.path.splitext(onnx_path)[0] + "_saved_model"
    shutil.rmtree(sm_dir, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=onnx_path, output_folder_path=sm_dir,
                    tflite_backend="tf_converter", output_signaturedefs=True,
                    disable_group_convolution=True, enable_batchmatmul_unfold=True,
                    non_verbose=True)
    if not os.path.exists(os.path.join(sm_dir, "saved_model.pb")):
        raise SystemExit(f"onnx2tf did not write a SavedModel to {sm_dir}")
    return sm_dir


def main():
    cfg = load_cfg()
    d = cfg["detector"]
    imgsz, names = d["imgsz"], d["classes"]
    out = os.path.join(cfg["paths"]["out_dir"], "export")
    os.makedirs(out, exist_ok=True)
    root = os.path.join(cfg["paths"]["work_dir"], "proctor_det")

    best = os.path.join(cfg["paths"]["out_dir"], "detector_best.pt")
    sm_dir = export_saved_model(best, imgsz)    # also writes *_float32.tflite
    print(f"SavedModel -> {sm_dir}")

    rng = random.Random(0)
    train_imgs = sorted(glob.glob(os.path.join(root, "images", "train", "*.jpg")))
    val_imgs = sorted(glob.glob(os.path.join(root, "images", "val", "*.jpg")))
    calib = rng.sample(train_imgs, min(d["calib_images"], len(train_imgs)))

    def rep():
        for p in calib:
            rgb = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            yield [letterbox(rgb, imgsz)[0][None].astype(np.float32) / 255.0]

    conv = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.float32
    int8_path = os.path.join(out, "detector_int8.tflite")
    with open(int8_path, "wb") as f:
        f.write(conv.convert())

    f32 = glob.glob(os.path.join(sm_dir, "*float32.tflite"))
    f32_path = os.path.join(out, "detector_float32.tflite")
    if f32:
        shutil.copy(f32[0], f32_path)
    with open(os.path.join(out, "labels.txt"), "w") as f:
        f.write("\n".join(names))

    it = tflite_interpreter(int8_path)
    inp, o = it.get_input_details()[0], it.get_output_details()[0]
    info = {"input_shape": inp["shape"].tolist(), "input_dtype": str(inp["dtype"].__name__),
            "input_quant": list(map(float, inp["quantization"])), "output_shape": o["shape"].tolist(),
            "output_dtype": str(o["dtype"].__name__), "classes": names, "imgsz": imgsz,
            "output_layout": "(1, 4+nc, N): cx, cy, w, h (normalised 0..1 if max<=1), then nc class scores"}
    print(json.dumps(info, indent=2))

    ev = rng.sample(val_imgs, min(d["eval_images"], len(val_imgs)))
    res = {}
    for tag, pth in (("float32", f32_path), ("int8", int8_path)):
        if os.path.exists(pth):
            aps = evaluate(pth, ev, imgsz, len(names))
            res[tag] = dict(zip(names, aps))
            print(f"{tag:>8} mAP50 = {np.nanmean(aps):.3f}  " +
                  "  ".join(f"{n}={a:.3f}" for n, a in zip(names, aps)))
    info["map50_val_subset"] = res
    with open(os.path.join(out, "detector_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"\nint8 model for STM32N6 -> {int8_path}  ({os.path.getsize(int8_path) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
