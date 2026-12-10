"""Export the head-pose model to fully-int8 TFLite (uint8 RGB input 128x128, float32 logits out)
and compare float vs int8 MAE on the test set (AFLW2000).

Output: out_dir/export/headpose_int8.tflite, headpose_info.json
"""
import csv
import json
import os
import random
import shutil

import cv2
import numpy as np
import tensorflow as tf
import keras

from proctor_common import headpose_decode, load_cfg, tflite_interpreter, tflite_run

cfg = load_cfg()
H = cfg["headpose"]
N, S = H["imgsz"], H["store_size"]
ROOT = os.path.join(cfg["paths"]["work_dir"], "headpose")
OUT = os.path.join(cfg["paths"]["out_dir"], "export")
os.makedirs(OUT, exist_ok=True)


def rows(split):
    p = os.path.join(ROOT, f"{split}.csv")
    rs = list(csv.DictReader(open(p))) if os.path.exists(p) else []
    for r in rs:                     # set built elsewhere (Colab /content/work) and copied here
        if not os.path.exists(r["path"]):
            r["path"] = os.path.join(ROOT, split, os.path.basename(r["path"].replace("\\", "/")))
    return rs


def eval_crop(path):
    """Centre crop at eval_scale, resize to N (same as the device: crop at 1.35 x face box)."""
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    side = int(round(S * H["eval_scale"] / H["store_scale"]))
    o = (S - side) // 2
    return cv2.resize(img[o:o + side, o:o + side], (N, N), interpolation=cv2.INTER_AREA)


def main():
    model = keras.models.load_model(os.path.join(cfg["paths"]["out_dir"], "headpose_best.keras"),
                                    compile=False)
    sm = os.path.join(OUT, "headpose_saved_model")
    shutil.rmtree(sm, ignore_errors=True)
    try:
        model.export(sm)                              # Keras 3
        conv = tf.lite.TFLiteConverter.from_saved_model(sm)
    except Exception as e:  # noqa: BLE001
        print(f"model.export failed ({e}); using from_keras_model")
        conv = tf.lite.TFLiteConverter.from_keras_model(model)

    calib = random.Random(0).sample(rows("train"), min(H["calib_images"], len(rows("train"))))

    def rep():
        for r in calib:
            yield [eval_crop(r["path"])[None].astype(np.float32)]

    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8
    conv.inference_output_type = tf.float32
    int8_path = os.path.join(OUT, "headpose_int8.tflite")
    with open(int8_path, "wb") as f:
        f.write(conv.convert())

    test = rows("test") or rows("val")
    it = tflite_interpreter(int8_path)
    err_f, err_q = [], []
    for r in test:
        x = eval_crop(r["path"])
        gt = np.array([float(r["yaw"]), float(r["pitch"]), float(r["roll"])])
        pf = np.array(headpose_decode(model(x[None].astype(np.float32), training=False).numpy()[0],
                                      H["num_bins"], H["bin_width"]))
        pq = np.array(headpose_decode(tflite_run(it, x, 1.0)[0], H["num_bins"], H["bin_width"]))
        err_f.append(np.abs(pf - gt))
        err_q.append(np.abs(pq - gt))
    ef, eq = np.mean(err_f, 0), np.mean(err_q, 0)
    print(f"float32 MAE yaw/pitch/roll = {ef.round(2)}  mean {ef.mean():.2f}")
    print(f"int8    MAE yaw/pitch/roll = {eq.round(2)}  mean {eq.mean():.2f}")

    inp, o = it.get_input_details()[0], it.get_output_details()[0]
    info = {"input_shape": inp["shape"].tolist(), "input_dtype": inp["dtype"].__name__,
            "input_quant": list(map(float, inp["quantization"])), "output_shape": o["shape"].tolist(),
            "output_layout": f"[yaw|pitch|roll] x {H['num_bins']} logits, bin {H['bin_width']} deg",
            "crop_scale": H["eval_scale"], "mae_float": ef.tolist(), "mae_int8": eq.tolist()}
    with open(os.path.join(OUT, "headpose_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
    print(f"int8 model for STM32N6 -> {int8_path}  ({os.path.getsize(int8_path) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
