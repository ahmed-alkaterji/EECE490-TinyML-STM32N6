"""End-to-end test on the held-out MSU OEP subjects (never used for training).

For every held-out webcam video it runs the complete int8 pipeline + rule engine and compares
the alerts with the ground-truth cheating intervals in gt.txt:

  * interval recall   : share of cheating intervals with >= 1 alert inside [start-2 s, end+2 s]
  * false alarms / min: alerts raised outside every (padded) cheating interval, per minute

gt.txt: one interval per line, "start end type". Times are mm:ss written as mmss (e.g. 0135 =
1 min 35 s); plain seconds are also accepted. The first lines are printed so you can check
that the parsing is right.

Usage:  python 09_eval_oep.py [--fps 5]
"""
import argparse
import json
import os
import pickle
import re

import cv2
import numpy as np

from proctor_common import ProctorPipeline, ProctorRules, load_cfg

PAD = 2.0


def to_sec(tok):
    v = int(tok)
    if len(tok) >= 3 and v % 100 < 60:          # mmss
        return (v // 100) * 60 + v % 100
    return v


def read_gt(path):
    iv = []
    with open(path) as f:
        lines = f.read().strip().splitlines()
    for ln in lines:
        toks = re.findall(r"\d+", ln)
        if len(toks) >= 2:
            s, e = to_sec(toks[0]), to_sec(toks[1])
            iv.append((s, max(e, s), int(toks[2]) if len(toks) > 2 else -1))
    return iv, lines[:3]


def cache_path(cache_dir, v, tag, fps):
    return os.path.join(cache_dir, f"{os.path.basename(v)[:-4]}_{tag}_{fps:g}fps.pkl")


def run_models(job):
    """Run detector + head pose on one video at `fps` frames/s and cache the raw outputs.
    Cached outputs let a stopped run resume, and let rule settings be re-scored in seconds."""
    v, cache, det, hp, fps_eval, threads = job
    cfg = load_cfg()
    pipe = ProctorPipeline(cfg, det or None, hp or None, threads)
    name = os.path.basename(v)
    cap = cv2.VideoCapture(v)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / fps_eval)))
    i, frames = 0, []
    while cap.grab():
        if n_frames and i % int(fps * 120) == 0:
            print(f"  [{name}] {i / fps / 60:5.1f} / {n_frames / fps / 60:.1f} min", flush=True)
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                out = pipe(frame)
                frames.append((i / fps, out["dets"], out["pose"], out["thumb"].astype(np.uint8)))
        i += 1
    cap.release()
    with open(cache + ".tmp", "wb") as f:
        pickle.dump((frames, i / fps / 60.0), f)
    os.replace(cache + ".tmp", cache)                # only complete videos count as done
    print(f"  [{name}] done", flush=True)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second to process")
    ap.add_argument("--det", default="", help="detector .tflite (default: export/detector_int8.tflite)")
    ap.add_argument("--hp", default="", help="head-pose .tflite (default: export/headpose_int8.tflite)")
    ap.add_argument("--workers", type=int, default=1, help="videos processed in parallel")
    args = ap.parse_args()

    cfg = load_cfg()
    sp = os.path.join(cfg["paths"]["work_dir"], "oep_split.json")
    if not os.path.exists(sp):
        raise SystemExit("run 01_build_detection_dataset.py with the OEP source first")
    split = json.load(open(sp))
    names = cfg["detector"]["classes"]
    print(f"models: {args.det or 'detector_int8'} + {args.hp or 'headpose_int8'}")
    tag = "float" if "float" in (args.det + args.hp) else ("int8" if not (args.det or args.hp) else "custom")
    cache_dir = os.path.join(cfg["paths"]["work_dir"], "oep_cache")
    os.makedirs(cache_dir, exist_ok=True)

    vids = [v for v in split["test_videos"] if os.path.exists(os.path.join(os.path.dirname(v), "gt.txt"))]
    threads = max(1, (os.cpu_count() or 4) // max(1, args.workers))
    jobs = [(v, cache_path(cache_dir, v, tag, args.fps), args.det, args.hp, args.fps, threads)
            for v in vids if not os.path.exists(cache_path(cache_dir, v, tag, args.fps))]
    print(f"{len(vids)} test videos, {len(vids) - len(jobs)} already done, {len(jobs)} to run "
          f"({args.workers} at a time)")
    if jobs and args.workers > 1:
        from multiprocessing import Pool
        with Pool(min(args.workers, len(jobs))) as pool:
            for _ in pool.imap_unordered(run_models, jobs):
                pass
    else:
        for j in jobs:
            run_models(j)

    tot_iv = hit_iv = fa = 0
    tot_min = 0.0
    per_type = {}
    rows = []
    for v in vids:
        iv, head = read_gt(os.path.join(os.path.dirname(v), "gt.txt"))
        print(f"\n{os.path.basename(v)}: {len(iv)} intervals; gt.txt starts with {head} -> parsed {iv[:3]}")
        with open(cache_path(cache_dir, v, tag, args.fps), "rb") as f:
            frames, dur_min = pickle.load(f)

        engine = ProctorRules(cfg["rules"], names)
        events = []
        for t, dets, pose, thumb in frames:
            events += [(t, a) for a in engine.update(t, dets, pose, thumb.astype(np.float32))]

        hits = 0
        for s, e, typ in iv:
            h = any(s - PAD <= t <= e + PAD for t, _ in events)
            hits += h
            pt = per_type.setdefault(typ, [0, 0])
            pt[0] += h
            pt[1] += 1
        false = sum(1 for t, _ in events if not any(s - PAD <= t <= e + PAD for s, e, _ in iv))
        tot_iv += len(iv)
        hit_iv += hits
        fa += false
        tot_min += dur_min
        kinds = {}
        for _, a in events:
            kinds[a] = kinds.get(a, 0) + 1
        rows.append((os.path.basename(v), len(iv), hits, false, dur_min, kinds))
        print(f"  detected {hits}/{len(iv)} intervals, {false} false alarms in {dur_min:.1f} min, alerts {kinds}")

    print("\n================ OEP held-out results ================")
    print(f"interval recall      : {hit_iv}/{tot_iv} = {hit_iv / max(tot_iv, 1):.2%}")
    print(f"false alarms / minute: {fa / max(tot_min, 1e-9):.2f}")
    print("recall per cheat-type code: " +
          ", ".join(f"{k}: {h}/{n}" for k, (h, n) in sorted(per_type.items())))
    with open(os.path.join(cfg["paths"]["out_dir"], "oep_eval.json"), "w") as f:
        json.dump({"recall": hit_iv / max(tot_iv, 1), "false_alarms_per_min": fa / max(tot_min, 1e-9),
                   "per_type": per_type, "videos": rows}, f, indent=2, default=str)
    print("note: some OEP cheat types (e.g. talking, reading from a screen out of view) cannot be "
          "seen by this camera-only system; low recall on those codes is expected.")


if __name__ == "__main__":
    main()
