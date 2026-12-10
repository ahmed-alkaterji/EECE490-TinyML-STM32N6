"""Tune the proctoring rule settings (config.yaml -> rules) on the held-out MSU OEP videos.

Needs the cached model outputs written by 09_eval_oep.py (work_dir/oep_cache/*.pkl), so no model is
run here: one setting is scored on all 8 videos in about a second.

Only the *values* already in config.yaml are searched (thresholds, hold times, which alerts are on).
The rule engine itself is unchanged, so the result is still exactly what stm32/proctor_app.c does.

Honest scoring: leave-one-video-out. For each video, the setting is chosen on the OTHER 7 videos and
then scored on the left-out one. The summed result is what to report; the "best on all 8" setting is
what to deploy (it is slightly optimistic on these same videos).

Usage:
  python 10_tune_rules.py --diagnose            per-video / per-alert / per-cheat-type breakdown
  python 10_tune_rules.py                       search, print the recall vs false-alarm trade-off
  python 10_tune_rules.py --max-fa 0.3 --write  also write the chosen setting into config.yaml
"""
import argparse
import copy
import glob
import json
import os
import pickle
import random

import numpy as np
import yaml

from proctor_common import ProctorRules, load_cfg

PAD = 2.0


def read_gt(path):
    import re
    iv = []
    for ln in open(path).read().strip().splitlines():
        toks = re.findall(r"\d+", ln)
        if len(toks) >= 2:
            def sec(t):
                v = int(t)
                return (v // 100) * 60 + v % 100 if len(t) >= 3 and v % 100 < 60 else v
            s, e = sec(toks[0]), sec(toks[1])
            iv.append((s, max(e, s), int(toks[2]) if len(toks) > 2 else -1))
    return iv


def load_videos(cfg, tag, fps):
    split = json.load(open(os.path.join(cfg["paths"]["work_dir"], "oep_split.json")))
    cache_dir = os.path.join(cfg["paths"]["work_dir"], "oep_cache")
    vids = []
    for v in split["test_videos"]:
        c = os.path.join(cache_dir, f"{os.path.basename(v)[:-4]}_{tag}_{fps:g}fps.pkl")
        g = os.path.join(os.path.dirname(v), "gt.txt")
        if os.path.exists(c) and os.path.exists(g):
            frames, dur = pickle.load(open(c, "rb"))
            vids.append({"name": os.path.basename(v), "frames": frames, "dur": dur, "gt": read_gt(g)})
    return vids


def run_rules(rules, names, frames):
    eng = ProctorRules(rules, names)
    ev = []
    for t, dets, pose, thumb in frames:
        ev += [(t, a) for a in eng.update(t, dets, pose, thumb.astype(np.float32))]
    return ev


def score(ev, gt, dur):
    hit = [any(s - PAD <= t <= e + PAD for t, _ in ev) for s, e, _ in gt]
    fa = [(t, a) for t, a in ev if not any(s - PAD <= t <= e + PAD for s, e, _ in gt)]
    return hit, fa


def evaluate(rules, names, vids):
    out = []
    for v in vids:
        ev = run_rules(rules, names, v["frames"])
        hit, fa = score(ev, v["gt"], v["dur"])
        out.append({"hits": sum(hit), "n": len(hit), "fa": len(fa), "dur": v["dur"], "hit": hit,
                    "fa_ev": fa, "ev": ev})
    return out


def totals(res, idx=None):
    idx = range(len(res)) if idx is None else idx
    h = sum(res[i]["hits"] for i in idx)
    n = sum(res[i]["n"] for i in idx)
    fa = sum(res[i]["fa"] for i in idx)
    m = sum(res[i]["dur"] for i in idx)
    return h, n, fa, m


# ------------------------------------------------------------------ search space (values only)
SPACE = {
    "yaw_thresh_deg": [15, 20, 25, 30, 35],
    "pitch_thresh_deg": [12, 15, 20, 25],
    "look_down_enabled": [False, True],
    "look_up_enabled": [False, True],
    "phone_conf": [0.45, 0.55, 0.65, 0.75],
    "object_conf": [0.5, 0.6, 0.7],
    "book_forbidden": [False, True],
    "hold_s.look_away": [0.6, 1.0, 1.5, 2.0],
    "hold_s.look_down": [1.0, 2.0, 3.0, 4.0],
    "hold_s.phone": [0.4, 0.8, 1.2, 2.0],
    "hold_s.forbidden_object": [0.6, 1.0, 2.0],
    "hold_s.multi_person": [0.6, 1.0, 1.5],
    "hold_s.no_face": [1.0, 2.0, 3.0],
    "hold_s.camera_tamper": [1.0, 2.0, 4.0],
    "tamper_moved": [45, 60, 80, 120],
}


def apply(base, p):
    r = copy.deepcopy(base)
    for k, v in p.items():
        if k == "book_forbidden":
            fo = [o for o in r["forbidden_objects"] if o != "book"]
            r["forbidden_objects"] = fo + (["book"] if v else [])
        elif k.startswith("hold_s."):
            r["hold_s"][k[7:]] = v
        else:
            r[k] = v
    return r


def current(base):
    p = {}
    for k in SPACE:
        if k == "book_forbidden":
            p[k] = "book" in base["forbidden_objects"]
        elif k.startswith("hold_s."):
            p[k] = base["hold_s"][k[7:]]
        else:
            p[k] = base.get(k, SPACE[k][0])
    return p


def objective(h, n, fa, m, max_fa):
    """Most intervals caught while false alarms/min stay <= max_fa (penalised above it)."""
    rec, far = h / max(n, 1), fa / max(m, 1e-9)
    return rec - 5.0 * max(0.0, far - max_fa) - 0.01 * far


def search(base, names, vids, max_fa, n_random, seed=0):
    """Random search + greedy coordinate refinement. Returns [(params, per-video results)]."""
    rng = random.Random(seed)
    tried = {}

    def ev(p):
        key = json.dumps(p, sort_keys=True)
        if key not in tried:
            tried[key] = (p, evaluate(apply(base, p), names, vids))
        return tried[key][1]

    cands = [current(base)] + [{k: rng.choice(v) for k, v in SPACE.items()} for _ in range(n_random)]
    for i, p in enumerate(cands):
        ev(p)
        if (i + 1) % 25 == 0:
            print(f"  random search {i + 1}/{len(cands)}", flush=True)
    return tried


def best_on(tried, idx, max_fa):
    best, bo = None, -1e9
    for p, res in tried.values():
        o = objective(*totals(res, idx), max_fa)
        if o > bo:
            best, bo = p, o
    return best


def refine(base, names, vids, p, max_fa, tried):
    """Greedy: change one setting at a time while the objective (on all videos) improves."""
    def ev(q):
        key = json.dumps(q, sort_keys=True)
        if key not in tried:
            tried[key] = (q, evaluate(apply(base, q), names, vids))
        return tried[key][1]

    cur = dict(p)
    co = objective(*totals(ev(cur)), max_fa)
    improved = True
    while improved:
        improved = False
        for k, vals in SPACE.items():
            for v in vals:
                if v == cur[k]:
                    continue
                q = dict(cur, **{k: v})
                o = objective(*totals(ev(q)), max_fa)
                if o > co + 1e-9:
                    cur, co, improved = q, o, True
    return cur


def describe(res, vids, label):
    h, n, fa, m = totals(res)
    print(f"{label}: caught {h}/{n} = {h / max(n, 1):.1%}   false alarms {fa} in {m:.0f} min "
          f"= {fa / max(m, 1e-9):.2f}/min ({fa / max(m, 1e-9) * 60:.0f}/hour)")


def diagnose(base, names, vids):
    res = evaluate(base, names, vids)
    describe(res, vids, "current config.yaml rules")
    per_type, fa_kind, hit_kind = {}, {}, {}
    for v, r in zip(vids, res):
        kinds = {}
        for _, a in r["ev"]:
            kinds[a] = kinds.get(a, 0) + 1
        fk = {}
        for _, a in r["fa_ev"]:
            fk[a] = fk.get(a, 0) + 1
            fa_kind[a] = fa_kind.get(a, 0) + 1
        print(f"  {v['name']:<20} caught {r['hits']:>2}/{r['n']:<2} false {r['fa']:>3} in {v['dur']:.1f} min"
              f"   alerts {kinds}   false-by-type {fk}")
        for (s, e, typ), hflag in zip(v["gt"], r["hit"]):
            pt = per_type.setdefault(typ, [0, 0, 0.0])
            pt[0] += hflag
            pt[1] += 1
            pt[2] += e - s + 1
            if hflag:
                for t, a in r["ev"]:
                    if s - PAD <= t <= e + PAD:
                        hit_kind[a] = hit_kind.get(a, 0) + 1
                        break
    print("\ncaught per cheat-type code (code: caught/total, mean duration):")
    for k, (h, n, d) in sorted(per_type.items()):
        print(f"  type {k}: {h}/{n}  (mean {d / n:.1f} s)")
    print(f"\nwhich alert caught the interval: {hit_kind}")
    print(f"false alarms by alert type: {fa_kind}")

    # how long are the intervals? (an alert needs at least hold_s seconds of evidence)
    durs = [e - s + 1 for v in vids for s, e, _ in v["gt"]]
    print(f"\ninterval length: median {np.median(durs):.0f} s, <=2 s: {np.mean(np.array(durs) <= 2):.0%}")

    # what the models saw inside vs outside cheating intervals
    names_idx = {c: i for i, c in enumerate(names)}
    inside = {"yaw_dev": [], "pitch_dev": [], "phone": [], "book": [], "no_face": 0, "n": 0}
    outside = {"yaw_dev": [], "pitch_dev": [], "phone": [], "book": [], "no_face": 0, "n": 0}
    for v in vids:
        poses = [p for _, _, p, _ in v["frames"][:40] if p is not None]
        if not poses:
            continue
        y0, p0 = np.mean([p[0] for p in poses]), np.mean([p[1] for p in poses])
        for t, dets, pose, _ in v["frames"]:
            d = inside if any(s - PAD <= t <= e + PAD for s, e, _ in v["gt"]) else outside
            d["n"] += 1
            if pose is None:
                d["no_face"] += 1
            else:
                d["yaw_dev"].append(abs(pose[0] - y0))
                d["pitch_dev"].append(pose[1] - p0)
            for c in ("phone", "book"):
                sc = dets[dets[:, 5] == names_idx[c], 4] if len(dets) else np.zeros(0)
                d[c].append(sc.max() if len(sc) else 0.0)
    for lab, d in (("inside cheating", inside), ("outside", outside)):
        yd, pd = np.array(d["yaw_dev"]), np.array(d["pitch_dev"])
        print(f"{lab:>16}: frames {d['n']}, no face {d['no_face'] / max(d['n'], 1):.0%}, "
              f"|yaw-base|>20 {np.mean(yd > 20):.0%}, pitch-base<-15 {np.mean(pd < -15):.0%}, "
              f">+15 {np.mean(pd > 15):.0%}, phone>0.45 {np.mean(np.array(d['phone']) > 0.45):.1%}, "
              f"book>0.5 {np.mean(np.array(d['book']) > 0.5):.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="float")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--max-fa", type=float, default=0.3, help="target false alarms per minute")
    ap.add_argument("--random", type=int, default=300, help="random settings to try")
    ap.add_argument("--write", action="store_true", help="write the chosen rules into config.yaml")
    args = ap.parse_args()

    cfg = load_cfg()
    names = cfg["detector"]["classes"]
    vids = load_videos(cfg, args.tag, args.fps)
    if not vids:
        raise SystemExit("no cached videos: run 09_eval_oep.py (or run_eval_local.ps1) first")
    print(f"{len(vids)} videos, {sum(v['dur'] for v in vids):.0f} min, "
          f"{sum(len(v['gt']) for v in vids)} cheating intervals")
    base = cfg["rules"]
    if args.diagnose:
        diagnose(base, names, vids)
        return

    tried = search(base, names, vids, args.max_fa, args.random)
    allidx = list(range(len(vids)))
    best_all = refine(base, names, vids, best_on(tried, allidx, args.max_fa), args.max_fa, tried)

    # trade-off curve on all videos (for the report)
    print("\nrecall vs false alarms (best setting on all 8 videos for each target):")
    for tgt in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        p = best_on(tried, allidx, tgt)
        h, n, fa, m = totals(tried[json.dumps(p, sort_keys=True)][1])
        print(f"  target <= {tgt:.2f}/min: caught {h}/{n} = {h / n:.1%}, {fa / m:.2f} false/min")

    # honest number: leave one video out
    H = N = FA = 0
    M = 0.0
    for i in allidx:
        others = [j for j in allidx if j != i]
        p = best_on(tried, others, args.max_fa)
        r = tried[json.dumps(p, sort_keys=True)][1][i]
        H, N, FA, M = H + r["hits"], N + r["n"], FA + r["fa"], M + r["dur"]
    print(f"\nLEAVE-ONE-VIDEO-OUT (report this): caught {H}/{N} = {H / N:.1%}, "
          f"{FA / M:.2f} false alarms/min ({FA / M * 60:.0f}/hour)")

    before = evaluate(base, names, vids)
    describe(before, vids, "\nbefore (current config.yaml)")
    after = tried[json.dumps(best_all, sort_keys=True)][1]
    describe(after, vids, "after  (chosen setting, all 8)")
    cur = current(base)
    print("changed settings:")
    for k in SPACE:
        if best_all[k] != cur[k]:
            print(f"  {k}: {cur[k]} -> {best_all[k]}")

    out = os.path.join(cfg["paths"]["out_dir"], "rules_tuning.json")
    json.dump({"max_fa_target": args.max_fa, "chosen": best_all,
               "loo": {"caught": H, "total": N, "false_per_min": FA / M}}, open(out, "w"), indent=2)
    print(f"saved -> {out}")

    if args.write:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
        text = open(path, encoding="utf-8").read()
        new = apply(base, best_all)
        import re
        for k in ("yaw_thresh_deg", "pitch_thresh_deg", "look_down_enabled", "look_up_enabled",
                  "phone_conf", "object_conf", "tamper_moved"):
            val = str(new[k]).lower() if isinstance(new[k], bool) else new[k]
            text = re.sub(rf"(\n  {k}:\s*)([^\s#]+)", rf"\g<1>{val}", text, count=1)
        for a, v in new["hold_s"].items():
            text = re.sub(rf"(\n    {a}:\s*)([^\s#]+)", rf"\g<1>{v}", text, count=1)
        fo = "[" + ", ".join(new["forbidden_objects"]) + "]"
        text = re.sub(r"(\n  forbidden_objects:\s*)(\[[^\]]*\])", rf"\g<1>{fo}", text, count=1)
        open(path, "w", encoding="utf-8").write(text)
        print(f"config.yaml updated (mirror the same values in stm32/proctor_app.c)")


if __name__ == "__main__":
    main()
