"""Teacher models that fill in missing labels, plus dataset-cleaning helpers.

No public dataset labels *all* our classes. COCO has no faces or headphones, Open Images is not
exhaustively labelled, and proctoring datasets label only phone/person. Training on missing
labels teaches the detector to *ignore* real objects. So every image goes through
LabelFiller: for each class that its source does not label exhaustively, strong teacher
models add the missing boxes:

  face                       -> InsightFace SCRFD-10G (fallback: OpenCV YuNet)
  person, phone, book, screen-> YOLOv8x (COCO, 68 mAP-class model)
  headphones (+ others)      -> YOLO-World v2 open-vocabulary (only for unlabelled video frames)

A teacher box is added only if no box of the same class already overlaps it (IoU > 0.5).
"""
import os

import cv2
import numpy as np

from proctor_common import download

YUNET = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
         "face_detection_yunet_2023mar.onnx")

COCO_TO_OURS = {"person": "person", "cell phone": "phone", "book": "book",
                "laptop": "screen", "tv": "screen"}

WORLD_PROMPTS = {
    "phone": ["mobile phone", "smartphone"],
    "headphones": ["headphones", "earphones", "earbuds", "headset"],
    "book": ["book", "notebook"],
    "screen": ["laptop", "tablet", "computer monitor"],
}

# names used by public datasets -> our classes (None = drop)
ALIASES = {
    "phone": "phone", "cell phone": "phone", "cellphone": "phone", "mobile": "phone",
    "mobile phone": "phone", "mobile-phone": "phone", "smartphone": "phone", "cell-phone": "phone",
    "using phone": "phone", "using_phone": "phone",
    "person": "person", "people": "person", "human": "person", "student": "person",
    "face": "face",
    "headphones": "headphones", "headphone": "headphones", "earphone": "headphones",
    "earphones": "headphones", "earbuds": "headphones", "earbud": "headphones",
    "headset": "headphones", "airpods": "headphones",
    "book": "book", "notebook": "book", "notes": "book", "cheat sheet": "book",
    "laptop": "screen", "tablet": "screen", "ipad": "screen", "monitor": "screen",
    "tv": "screen", "screen": "screen", "computer": "screen",
}


def iou_1n(b, bs):
    if len(bs) == 0:
        return np.zeros(0)
    bs = np.asarray(bs, np.float32)
    xx1, yy1 = np.maximum(b[0], bs[:, 0]), np.maximum(b[1], bs[:, 1])
    xx2, yy2 = np.minimum(b[2], bs[:, 2]), np.minimum(b[3], bs[:, 3])
    inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
    a = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a + (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]) - inter + 1e-9)


def dhash(bgr):
    """64-bit difference hash; identical value == visually (near-)identical image."""
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


class FaceTeacher:
    def __init__(self, thresh, cache_dir):
        self.thresh = thresh
        try:
            from insightface.app import FaceAnalysis
            app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                               providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_thresh=thresh, det_size=(640, 640))
            self.det, self.kind = app.det_model, "scrfd"
        except Exception as e:  # noqa: BLE001
            print(f"[teacher] InsightFace unavailable ({e}); falling back to OpenCV YuNet")
            path = download(YUNET, os.path.join(cache_dir, "yunet.onnx"))
            self.det = cv2.FaceDetectorYN.create(path, "", (320, 320), thresh, 0.3, 5000)
            self.kind = "yunet"
        print(f"[teacher] face = {self.kind}")

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        if self.kind == "scrfd":
            b, _ = self.det.detect(bgr, max_num=0, metric="default")
            b = b if b is not None else np.zeros((0, 5))
        else:
            self.det.setInputSize((w, h))
            _, f = self.det.detect(bgr)
            if f is None:
                return []
            b = np.stack([f[:, 0], f[:, 1], f[:, 0] + f[:, 2], f[:, 1] + f[:, 3], f[:, 14]], 1)
        return [("face", *r[:4]) for r in b if r[4] >= self.thresh]


class CocoTeacher:
    def __init__(self, weights, conf):
        from ultralytics import YOLO
        self.m, self.conf = YOLO(weights), conf
        self.ids = [i for i, n in self.m.names.items() if n in COCO_TO_OURS]

    def __call__(self, bgr):
        r = self.m(bgr, conf=self.conf, classes=self.ids, imgsz=640, verbose=False)[0]
        out = []
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            out.append((COCO_TO_OURS[self.m.names[int(c)]], *b[:4]))
        return out


class WorldTeacher:
    def __init__(self, weights, conf):
        from ultralytics import YOLOWorld
        self.m, self.conf = YOLOWorld(weights), conf
        self.prompts, self.map = [], []
        for ours, ps in WORLD_PROMPTS.items():
            for p in ps:
                self.prompts.append(p)
                self.map.append(ours)
        self.m.set_classes(self.prompts)

    def __call__(self, bgr):
        r = self.m.predict(bgr, conf=self.conf, imgsz=640, verbose=False)[0]
        return [(self.map[int(c)], *b[:4]) for b, c in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]


class LabelFiller:
    """Adds teacher boxes for classes a source does not label exhaustively."""

    def __init__(self, names, tcfg, cache_dir):
        self.names, self.t, self.cache = names, tcfg, cache_dir
        self._face = self._coco = self._world = None

    @property
    def face(self):
        if self._face is None:
            self._face = FaceTeacher(self.t["face_conf"], self.cache)
        return self._face

    @property
    def coco(self):
        if self._coco is None:
            self._coco = CocoTeacher(self.t["coco_weights"], self.t["coco_conf"])
        return self._coco

    @property
    def world(self):
        if self._world is None:
            self._world = WorldTeacher(self.t["world_weights"], self.t["world_conf"])
        return self._world

    def fill(self, bgr, boxes, exhaustive, use_world=False):
        """boxes: list of (class_name, x0, y0, x1, y1) in pixels. Returns the completed list."""
        boxes = list(boxes)
        need = [n for n in self.names if n not in exhaustive]
        if not need:
            return boxes
        cand = []
        if "face" in need:
            cand += self.face(bgr)
        if any(n in need for n in ("person", "phone", "book", "screen")):
            cand += self.coco(bgr)
        if use_world and any(n in need for n in WORLD_PROMPTS):
            cand += self.world(bgr)
        for c, *b in cand:
            if c not in need:
                continue
            same = [bb[1:] for bb in boxes if bb[0] == c]
            if len(same) and iou_1n(np.array(b), same).max() > 0.5:
                continue
            boxes.append((c, *b))
        return boxes


class DatasetWriter:
    """Writes a clean YOLO dataset: resize, dedupe, clip, drop tiny boxes, train/val leakage check."""

    def __init__(self, root, names, max_side=640, min_px=3):
        self.root, self.names, self.max_side, self.min_px = root, names, max_side, min_px
        self.hashes = {}            # hash -> (split, stem)
        self.stats = {}             # source -> Counter-like dict
        self.dupes = 0
        for s in ("train", "val"):
            os.makedirs(os.path.join(root, "images", s), exist_ok=True)
            os.makedirs(os.path.join(root, "labels", s), exist_ok=True)

    def add(self, split, bgr, boxes, source, stem):
        h = dhash(bgr)
        if h in self.hashes:
            self.dupes += 1
            if split == "val" and self.hashes[h][0] == "train":     # val wins: remove train copy
                self._remove(*self.hashes[h])
            else:
                return False
        H, W = bgr.shape[:2]
        k = min(1.0, self.max_side / max(H, W))
        if k < 1.0:
            bgr = cv2.resize(bgr, (int(round(W * k)), int(round(H * k))), interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]
        lines = []
        st = self.stats.setdefault(source, {})
        for c, x0, y0, x1, y1 in boxes:
            x0, x1 = max(0.0, x0 * k), min(float(W), x1 * k)
            y0, y1 = max(0.0, y0 * k), min(float(H), y1 * k)
            if x1 - x0 < self.min_px or y1 - y0 < self.min_px:
                continue
            ci = self.names.index(c)
            lines.append(f"{ci} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                         f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
            st[c] = st.get(c, 0) + 1
        stem = f"{source}_{stem}".replace(" ", "_").replace("/", "_")
        cv2.imwrite(os.path.join(self.root, "images", split, stem + ".jpg"), bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(self.root, "labels", split, stem + ".txt"), "w") as f:
            f.write("\n".join(lines))
        st[f"images_{split}"] = st.get(f"images_{split}", 0) + 1
        self.hashes[h] = (split, stem)
        return True

    def _remove(self, split, stem):
        for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
            p = os.path.join(self.root, sub, split, stem + ext)
            if os.path.exists(p):
                os.remove(p)


def iter_video_frames(path, every_s=2.0, max_frames=0):
    """Yield (t_seconds, bgr) every `every_s`, skipping near-identical consecutive frames."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * every_s)))
    i, n, last = 0, 0, None
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                if last is None or np.abs(small - last).mean() > 2.0:
                    last = small
                    yield i / fps, f
                    n += 1
                    if max_frames and n >= max_frames:
                        break
        i += 1
    cap.release()
