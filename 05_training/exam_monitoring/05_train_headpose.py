"""Train the head-pose network: MobileNetV2 (alpha 0.75, 128x128) -> yaw / pitch / roll.

Output head: one Dense layer with 3 x 66 logits ([yaw | pitch | roll]), each a classification
over 3-degree bins. The angle is the softmax expectation of the bin centres (HopeNet). Loss =
cross-entropy on the bin + reg_weight * L1 on the expected angle. A single output tensor keeps
the MCU side simple (see headpose_decode() in stm32/proctor_app.c).

Augmentation simulates the exam camera: random scale/offset of the face box (detector
jitter), flips (yaw/roll negated), colour, blur/low resolution, noise and occlusion (hands).
"""
import csv
import math
import os

import numpy as np
import tensorflow as tf
import keras

from proctor_common import bin_centers, load_cfg

cfg = load_cfg()
H = cfg["headpose"]
N, S, NB, BW = H["imgsz"], H["store_size"], H["num_bins"], H["bin_width"]
ROOT = os.path.join(cfg["paths"]["work_dir"], "headpose")
OUT = cfg["paths"]["out_dir"]
CENTERS = np.asarray(bin_centers(NB, BW), np.float32)
K = keras.ops   # loss/metrics in keras.ops: same file trains with TensorFlow or, on Windows GPU,
                # with KERAS_BACKEND=torch (tf.data then only feeds the batches)


def local_path(p, split):
    """CSV paths are absolute on the machine that built the set (e.g. /content/work/...).
    If the set was copied elsewhere (Colab tar -> PC), find the image under ROOT/split."""
    if os.path.exists(p):
        return p
    return os.path.join(ROOT, split, os.path.basename(p.replace("\\", "/")))


def read_csv(split):
    p = os.path.join(ROOT, f"{split}.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    paths = [local_path(r["path"], split) for r in rows]
    y = np.array([[float(r["yaw"]), float(r["pitch"]), float(r["roll"])] for r in rows], np.float32)
    return paths, y


def center_crop(img):
    side = int(round(S * H["eval_scale"] / H["store_scale"]))
    o = (S - side) // 2
    img = tf.image.crop_to_bounding_box(img, o, o, side, side)
    return tf.image.resize(img, [N, N], antialias=True)


def augment(img, y):
    lo = H["train_scale_min"] / H["store_scale"]
    side = tf.cast(tf.random.uniform([], lo, 1.0) * S, tf.int32)
    ox = tf.random.uniform([], 0, S - side + 1, tf.int32)
    oy = tf.random.uniform([], 0, S - side + 1, tf.int32)
    img = tf.image.crop_to_bounding_box(img, oy, ox, side, side)
    img = tf.image.resize(img, [N, N], antialias=True)

    flip = tf.random.uniform([]) < 0.5
    img = tf.where(flip, tf.image.flip_left_right(img), img)
    y = tf.where(flip, y * tf.constant([-1.0, 1.0, -1.0]), y)

    img = img / 255.0
    img = tf.image.random_brightness(img, 0.25)
    img = tf.image.random_contrast(img, 0.6, 1.4)
    img = tf.image.random_saturation(img, 0.5, 1.5)
    img = tf.image.random_hue(img, 0.05)
    gray = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(img))
    img = tf.where(tf.random.uniform([]) < 0.1, gray, img)

    # low resolution (far / cheap camera)
    small = tf.random.uniform([], 24, N, tf.int32)
    lowres = tf.image.resize(tf.image.resize(img, [small, small]), [N, N])
    img = tf.where(tf.random.uniform([]) < 0.3, lowres, img)

    # sensor noise
    img = img + tf.random.normal(tf.shape(img), 0.0, tf.random.uniform([], 0.0, 0.04))

    # occlusion (hand on chin, pen, hair)
    def occlude(im):
        h = tf.random.uniform([], N // 8, N // 3, tf.int32)
        w = tf.random.uniform([], N // 8, N // 3, tf.int32)
        y0 = tf.random.uniform([], 0, N - h, tf.int32)
        x0 = tf.random.uniform([], 0, N - w, tf.int32)
        m = tf.pad(tf.ones([h, w, 1]), [[y0, N - y0 - h], [x0, N - x0 - w], [0, 0]])
        return im * (1 - m) + m * tf.random.uniform([1, 1, 3])
    img = tf.cond(tf.random.uniform([]) < 0.3, lambda: occlude(img), lambda: img)

    return tf.clip_by_value(img, 0.0, 1.0) * 255.0, y


def make_ds(paths, y, train):
    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if train:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)

    def load(p, t):
        img = tf.cast(tf.io.decode_jpeg(tf.io.read_file(p), channels=3), tf.float32)
        img = tf.ensure_shape(img, [S, S, 3])
        return augment(img, t) if train else (center_crop(img), t)

    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(H["batch"], drop_remainder=train) \
             .prefetch(tf.data.AUTOTUNE)


def expected(y_pred):
    p = K.softmax(K.reshape(y_pred, (-1, 3, NB)), axis=-1)
    return K.sum(p * K.convert_to_tensor(CENTERS), axis=-1)


def hp_loss(y_true, y_pred):
    logits = K.reshape(y_pred, (-1, 3, NB))
    idx = K.clip(K.cast(K.floor((y_true + NB * BW / 2) / BW), "int32"), 0, NB - 1)
    ce = -K.sum(K.one_hot(idx, NB) * K.log_softmax(logits, axis=-1), axis=-1)
    l1 = K.abs(expected(y_pred) - y_true)
    return K.mean(ce + H["reg_weight"] * l1)


def mae(k, name):
    def f(y_true, y_pred):
        return K.mean(K.abs(expected(y_pred)[:, k] - y_true[:, k]))
    f.__name__ = name
    return f


METRICS = [mae(0, "yaw_mae"), mae(1, "pitch_mae"), mae(2, "roll_mae")]


def build_model():
    inp = keras.Input((N, N, 3), name="image")          # RGB, 0..255
    x = keras.layers.Rescaling(1 / 127.5, offset=-1.0)(inp)
    base = keras.applications.MobileNetV2(input_shape=(N, N, 3), alpha=H["alpha"],
                                          include_top=False, weights="imagenet")
    x = base(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    out = keras.layers.Dense(3 * NB, name="ypr_logits")(x)
    return keras.Model(inp, out, name="headpose_mnv2")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true",
                    help="continue from headpose_best.keras at the epoch after the last one in headpose_log.csv")
    ap.add_argument("--progress", action="store_true",
                    help="live progress bar per epoch (for a terminal; logs/Colab stay one line per epoch)")
    args = ap.parse_args()

    tr, va, te = read_csv("train"), read_csv("val"), read_csv("test")
    te = te or va
    print(f"train {len(tr[0])}  val {len(va[0])}  test {len(te[0])}")
    ds_tr, ds_va, ds_te = make_ds(*tr, True), make_ds(*va, False), make_ds(*te, False)

    ckpt = os.path.join(OUT, "headpose_best.keras")
    log = os.path.join(OUT, "headpose_log.csv")
    start, best_val = 0, None
    model = build_model()
    if args.resume:
        with open(log) as f:
            done = list(csv.DictReader(f))
        start = len(done)
        best_val = min(float(r["val_loss"]) for r in done)
        model.set_weights(keras.models.load_model(ckpt, compile=False).get_weights())
        print(f"resuming at epoch {start + 1}/{H['epochs']} from {ckpt} (best val_loss {best_val:.4f})")

    steps = math.floor(len(tr[0]) / H["batch"])
    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=H["lr"] * 0.01, decay_steps=steps * (H["epochs"] - 1),
        warmup_target=H["lr"], warmup_steps=steps, alpha=0.01)
    opt = keras.optimizers.AdamW(sched, weight_decay=1e-4)
    model.compile(optimizer=opt, loss=hp_loss, metrics=METRICS)
    if start:
        opt.build(model.trainable_variables)
        opt.iterations.assign(steps * start)          # learning rate continues where it stopped
    model.summary()

    mc = keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True)
    if best_val is not None:
        mc.best = best_val                            # only overwrite the checkpoint if it improves
    model.fit(ds_tr, validation_data=ds_va, epochs=H["epochs"], initial_epoch=start,
              verbose=1 if args.progress else 2,      # 2 = one line per epoch
              callbacks=[mc, keras.callbacks.CSVLogger(log, append=bool(start))])

    best = keras.models.load_model(ckpt, compile=False)
    best.compile(loss=hp_loss, metrics=METRICS)
    r = best.evaluate(ds_te, return_dict=True)
    m = (r["yaw_mae"] + r["pitch_mae"] + r["roll_mae"]) / 3
    print(f"\nTEST MAE (held-out faces)  yaw {r['yaw_mae']:.2f}  pitch {r['pitch_mae']:.2f}  "
          f"roll {r['roll_mae']:.2f}  mean {m:.2f} deg")
    print(f"best model -> {ckpt}")


if __name__ == "__main__":
    main()
