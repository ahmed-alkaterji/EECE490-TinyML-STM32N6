"""Shared helpers: config, pre/post-processing, head-pose decoding, proctoring rules.

The pre/post-processing here is the *reference* for the C code in stm32/proctor_app.c.
If you change one, change the other.
"""
import os
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------- config
def load_cfg(path=None):
    with open(path or os.path.join(ROOT, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["work_dir"] = os.environ.get("EXAM_WORK_DIR", cfg["paths"]["work_dir"])
    cfg["paths"]["out_dir"] = os.environ.get("EXAM_OUT_DIR", cfg["paths"]["out_dir"])
    for k in ("work_dir", "out_dir"):
        os.makedirs(cfg["paths"][k], exist_ok=True)
    return cfg


def download(url, dst, desc=None, retries=3):
    """Streaming download with resume-by-skip (skips if dst already exists)."""
    import requests
    from tqdm import tqdm

    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".part"
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                                desc=desc or os.path.basename(dst)) as bar:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"[download] attempt {attempt + 1} failed for {url}: {e}")
            time.sleep(3)
    raise RuntimeError(f"Could not download {url}")


# ----------------------------------------------------------------------------- image ops
def square_crop(img):
    """Centre square crop (what the STM32N6 camera pipeline does). Returns crop and (x0, y0, side)."""
    h, w = img.shape[:2]
    s = min(h, w)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return img[y0:y0 + s, x0:x0 + s], (x0, y0, s)


def letterbox(img, size, color=114):
    """Resize keeping aspect ratio and pad to size x size. Returns img, ratio, (padx, pady)."""
    import cv2

    h, w = img.shape[:2]
    r = size / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((size, size, 3), color, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, r, (px, py)


def face_crop(img, box, scale, out_size):
    """Square crop around a face box, side = scale * max(w, h), zero padding outside image.

    Identical definition is used for (a) building the head-pose dataset, (b) the PC demo and
    (c) face_crop_rgb888() on the MCU. Keep them in sync.
    """
    import cv2

    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(x1 - x0, y1 - y0) * scale
    k = out_size / max(side, 1e-6)
    M = np.array([[k, 0, -(cx - side / 2) * k], [0, k, -(cy - side / 2) * k]], np.float32)
    return cv2.warpAffine(img, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ----------------------------------------------------------------------------- YOLO decode
def nms(boxes, scores, iou_thr):
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]).clip(0) * (boxes[:, 3] - boxes[:, 1]).clip(0)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def yolo_decode(out, imgsz, conf=0.35, iou=0.5, max_det=30):
    """Decode a YOLOv8 head output (1, 4+nc, N) or (1, N, 4+nc).

    Returns array (K, 6): x0, y0, x1, y1 (pixels in the NN input), score, class.
    """
    p = np.squeeze(np.asarray(out, np.float32))
    if p.shape[0] < p.shape[1]:
        p = p.T                                  # -> (N, 4+nc)
    boxes, scores = p[:, :4].copy(), p[:, 4:]
    if boxes.max() <= 2.0:                       # TF/TFLite export gives normalised xywh
        boxes *= imgsz
    cls = scores.argmax(1)
    sc = scores[np.arange(len(cls)), cls]
    m = sc >= conf
    if not m.any():
        return np.zeros((0, 6), np.float32)
    boxes, sc, cls = boxes[m], sc[m], cls[m]
    xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                     boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
    off = cls[:, None].astype(np.float32) * (imgsz * 4.0)   # class-aware NMS trick
    keep = nms(xyxy + off, sc, iou)[:max_det]
    return np.concatenate([xyxy[keep], sc[keep, None], cls[keep, None].astype(np.float32)], 1)


# ----------------------------------------------------------------------------- head pose
def bin_centers(num_bins=66, bin_width=3.0):
    return (np.arange(num_bins) + 0.5) * bin_width - num_bins * bin_width / 2.0


def headpose_decode(logits, num_bins=66, bin_width=3.0):
    """logits (3*num_bins,) ordered [yaw | pitch | roll] -> (yaw, pitch, roll) in degrees."""
    l = np.asarray(logits, np.float32).reshape(3, num_bins)
    e = np.exp(l - l.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    yaw, pitch, roll = (p * bin_centers(num_bins, bin_width)).sum(1)
    return float(yaw), float(pitch), float(roll)


# ----------------------------------------------------------------------------- TFLite helpers
def tflite_interpreter(path, threads=4):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=threads)
    it.allocate_tensors()
    return it


def tflite_run(it, img_uint8, float_div=1.0):
    """Run a single-input / single-output model. img_uint8: HxWx3 uint8.

    float_div: what a *float* model expects (255 for YOLO -> [0,1], 1 for head pose -> [0,255]).
    """
    inp = it.get_input_details()[0]
    x = img_uint8[None].astype(np.float32) / float_div
    if inp["dtype"] in (np.uint8, np.int8):
        s, z = inp["quantization"]
        x = np.clip(np.round(x / s + z), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max)
    it.set_tensor(inp["index"], x.astype(inp["dtype"]))
    it.invoke()
    out = it.get_output_details()[0]
    y = it.get_tensor(out["index"])
    if out["dtype"] in (np.uint8, np.int8):
        s, z = out["quantization"]
        y = (y.astype(np.float32) - z) * s
    return y


# ----------------------------------------------------------------------------- pipeline
class ProctorPipeline:
    """Exactly the MCU pipeline, on a PC, with the int8 TFLite models."""

    def __init__(self, cfg, det_path=None, hp_path=None, threads=4):
        import os as _os
        exp = _os.path.join(cfg["paths"]["out_dir"], "export")
        self.d, self.h, self.rules = cfg["detector"], cfg["headpose"], cfg["rules"]
        self.names, self.S = self.d["classes"], self.d["imgsz"]
        self.det = tflite_interpreter(det_path or _os.path.join(exp, "detector_int8.tflite"), threads)
        self.hp = tflite_interpreter(hp_path or _os.path.join(exp, "headpose_int8.tflite"), threads)

    def __call__(self, frame_bgr):
        """Returns dict(dets, pose, face, thumb, map=(ox, oy, side))."""
        import cv2
        sq, m = square_crop(frame_bgr)
        rgb = cv2.cvtColor(cv2.resize(sq, (self.S, self.S), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        dets = yolo_decode(tflite_run(self.det, rgb, 255.0), self.S,
                           self.rules["det_conf"], self.rules["nms_iou"])
        faces = dets[dets[:, 5] == self.names.index("face")] if len(dets) else dets
        pose = face = None
        if len(faces):
            face = faces[np.argmax((faces[:, 2] - faces[:, 0]) * (faces[:, 3] - faces[:, 1]))]
            crop = face_crop(rgb, face, self.h["eval_scale"], self.h["imgsz"])
            pose = headpose_decode(tflite_run(self.hp, crop, 1.0)[0], self.h["num_bins"],
                                   self.h["bin_width"])
        return {"dets": dets, "pose": pose, "face": face, "thumb": make_thumb(rgb), "map": m}


# ----------------------------------------------------------------------------- rules
ALERTS = ["phone", "forbidden_object", "multi_person", "no_face", "look_away", "look_down",
          "camera_tamper"]


def make_thumb(rgb):
    """32x32 grey thumbnail of the NN input, used for camera-tamper checks (same in C)."""
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


class ProctorRules:
    """Debounced rule engine. Same state machine as proctor_update() in proctor_app.c."""

    def __init__(self, rules, class_names):
        self.r = rules
        self.names = class_names
        self.t_true = {a: None for a in ALERTS}
        self.t_false = {a: None for a in ALERTS}
        self.active = {a: False for a in ALERTS}
        self.count = {a: 0 for a in ALERTS}
        self.calib = []
        self.calib_t0 = None
        self.base = None            # (yaw0, pitch0)
        self.ref_thumb = None       # scene reference captured at the end of calibration
        self.events = []            # (t, alert_name)

    def _step(self, a, cond, now):
        hold, clear = self.r["hold_s"][a], self.r["clear_s"]
        if cond:
            self.t_false[a] = None
            if self.t_true[a] is None:
                self.t_true[a] = now
            if not self.active[a] and now - self.t_true[a] >= hold:
                self.active[a] = True
                self.count[a] += 1
                self.events.append((now, a))
                return True
        else:
            self.t_true[a] = None
            if self.t_false[a] is None:
                self.t_false[a] = now
            if self.active[a] and now - self.t_false[a] >= clear:
                self.active[a] = False
        return False

    def update(self, now, dets, pose, thumb=None):
        """dets: (K,6) array; pose: (yaw, pitch, roll) of the main face or None;
        thumb: make_thumb(nn_input) or None. Returns the list of alerts raised now."""
        r, n = self.r, self.names
        cls = dets[:, 5].astype(int) if len(dets) else np.zeros(0, int)
        sc = dets[:, 4] if len(dets) else np.zeros(0)
        n_face = int(((cls == n.index("face")) & (sc >= r["det_conf"])).sum())
        n_person = int(((cls == n.index("person")) & (sc >= r["det_conf"])).sum())
        phone = bool(((cls == n.index("phone")) & (sc >= r["phone_conf"])).any())
        other = [o for o in r["forbidden_objects"] if o != "phone" and o in n]
        obj = any(((cls == n.index(o)) & (sc >= r["object_conf"])).any() for o in other)

        # calibration: "looking at the exam" pose baseline + scene reference
        if pose is not None and self.base is None:
            if self.calib_t0 is None:
                self.calib_t0 = now
            self.calib.append(pose[:2])
            if now - self.calib_t0 >= r["calib_s"] and len(self.calib) >= 10:
                self.base = tuple(np.mean(np.array(self.calib), 0))   # same as the C code
                if thumb is not None:
                    self.ref_thumb = thumb.copy()

        away = down = False
        if pose is not None and self.base is not None:
            dp = (pose[1] - self.base[1]) * r.get("pitch_up_sign", 1)
            away = abs(pose[0] - self.base[0]) > r["yaw_thresh_deg"]
            away = away or (r.get("look_up_enabled", False) and dp > r["pitch_thresh_deg"])
            down = r["look_down_enabled"] and dp < -r["pitch_thresh_deg"]

        tamper = False
        if thumb is not None:
            tamper = thumb.mean() < r["tamper_dark"] or thumb.std() < r["tamper_flat"]
            if self.ref_thumb is not None:
                tamper = tamper or np.abs(thumb - self.ref_thumb).mean() > r["tamper_moved"]

        new = []
        for a, c in (("phone", phone and "phone" in r["forbidden_objects"]),
                     ("forbidden_object", obj),
                     ("multi_person", max(n_face, n_person) > r["max_persons"]),
                     ("no_face", n_face == 0),
                     ("look_away", away),
                     ("look_down", down),
                     ("camera_tamper", tamper)):
            if self._step(a, c, now):
                new.append(a)
        return new
