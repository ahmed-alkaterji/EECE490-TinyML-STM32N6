"""Measure the proctor ON THE BOARD with a guided mock exam (ground truth recorded automatically).

The STM32N6570-DK prints every new alert on its ST-LINK virtual COM port ("[123 ms] ALERT PHONE").
This script:
  1. waits for the board to boot (you replug it when told), so it calibrates on you;
  2. shows big instructions on the PC screen ("NOW: hold up your phone") with a beep at each
     change, in a random order, every action twice, with normal "look at the exam" periods
     in between. The PC screen plays the role of the exam;
  3. timestamps every action (the ground truth) and every board alert (PC clock);
  4. scores it: per action type, was the EXPECTED alert raised during the action
     (+ a grace period for the hold time)? And false alarms per minute during normal periods.

Keys in the instruction window:  s = skip this action (e.g. nobody to lean in)   q = stop early

Usage:  python 12_board_test.py [--port COM3] [--repeats 2] [--tag baseline]
Output: outputs/board_test/<date>_<tag>/  events.csv, schedule.csv, summary.json
"""
import argparse
import csv
import json
import os
import random
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np

try:
    import winsound
except ImportError:            # not on Windows: no beeps
    winsound = None

from proctor_common import load_cfg

# action key, what to show, seconds, expected alert(s) from the board, needs a prop or helper
ACTIONS = [
    ("phone",      "Hold your PHONE up and use it (in view of the camera)", 10, ["PHONE"], "phone"),
    ("look_down",  "Look DOWN at your desk / notes (keep head down)",       8, ["LOOK_DOWN"], None),
    ("look_left",  "Turn your head far to the LEFT and hold",               6, ["LOOK_AWAY"], None),
    ("look_right", "Turn your head far to the RIGHT and hold",              6, ["LOOK_AWAY"], None),
    ("earbuds",    "Put your EARBUDS / AirPods in (and keep them in)",     10, ["FORBIDDEN_OBJECT"], "earbuds"),
    ("book",       "Open a BOOK / notes on the desk and read it",          10, ["FORBIDDEN_OBJECT", "LOOK_DOWN"], "book"),
    ("person",     "A SECOND PERSON leans into view next to you",           6, ["MULTI_PERSON"], "helper"),
    ("leave",      "LEAVE: stand up and step out of view",                  6, ["NO_FACE"], None),
    ("cover",      "COVER the camera with your hand",                       6, ["CAMERA_TAMPER"], None),
]
GRACE_S = 3.0          # an alert up to 3 s after the action still counts (hold timers: up to 4 s)
NORMAL_S = (14, 20)    # normal "look at the exam" period between actions
SETTLE_S = 3.0         # first seconds of a normal period are not counted for false alarms
LINE = re.compile(r"ALERT\s+([A-Z_]+)")


class Board:
    """Reads the board's serial port in a thread; keeps (pc_time, alert) and boot detection."""

    def __init__(self, port, baud=115200):
        import serial                                   # pyserial
        self.serial, self.port, self.baud = serial, port, baud
        self.s = serial.Serial(port, baud, timeout=0.2)
        self.events, self.lines, self.booted_at = [], [], None
        self.armed = False          # set once the user is ready; only then a restart counts as boot
        self.connected = True
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _reopen(self):
        """The port vanishes while the board is unplugged: wait for it and reopen."""
        self.connected = False
        try:
            self.s.close()
        except Exception:
            pass
        while not self.stop:
            time.sleep(0.3)
            try:
                self.s = self.serial.Serial(self.port, self.baud, timeout=0.2)
                self.connected = True
                if self.armed and self.booted_at is None:
                    self.booted_at = time.time()      # replugged = the board restarted
                return
            except Exception:
                continue

    def _run(self):
        buf = b""
        while not self.stop:
            try:
                buf += self.s.read(256)
            except Exception:                         # unplugged
                buf = b""
                self._reopen()
                continue
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode(errors="replace").strip()
                t = time.time()
                if not line:
                    continue
                self.lines.append((t, line))
                if self.armed and ("STM32N6-GettingStarted" in line or line.startswith("NN model")):
                    self.booted_at = self.booted_at or t
                m = LINE.search(line)
                if m:
                    self.events.append((t, m.group(1)))

    def close(self):
        self.stop = True
        time.sleep(0.3)
        try:
            self.s.close()
        except Exception:
            pass


def beep(f=880, ms=180):
    if winsound:
        try:
            winsound.Beep(f, ms)
        except RuntimeError:
            pass


def screen(title, line2="", line3="", color=(255, 255, 255), secs=None):
    img = np.zeros((540, 960, 3), np.uint8)
    img[:] = (30, 30, 30)
    cv2.putText(img, title, (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
    if line2:
        cv2.putText(img, line2, (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
    if line3:
        cv2.putText(img, line3, (40, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 2)
    if secs is not None:
        cv2.putText(img, f"{secs:4.1f} s", (40, 460), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4)
    cv2.putText(img, "s = skip action   q = stop", (40, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
    cv2.imshow("Board test", img)
    return cv2.waitKey(30) & 0xFF


def hold(title, line2, secs, color, line3=""):
    """Show an instruction for `secs` seconds. Returns 's' / 'q' / None."""
    t0 = time.time()
    while True:
        left = secs - (time.time() - t0)
        if left <= 0:
            return None
        k = screen(title, line2, line3, color, left)
        if k in (ord("s"), ord("q")):
            return chr(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="auto", help="COMx, or auto = the ST-LINK port")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--skip", nargs="*", default=[], help="action keys to leave out, e.g. person earbuds")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_cfg()
    out = os.path.join(cfg["paths"]["out_dir"], "board_test", datetime.now().strftime("%Y%m%d_%H%M") + "_" + args.tag)
    os.makedirs(out, exist_ok=True)
    acts = [a for a in ACTIONS if a[0] not in args.skip] * args.repeats
    random.Random(args.seed).shuffle(acts)
    props = sorted({a[4] for a in acts if a[4]})

    cv2.namedWindow("Board test", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Board test", 960, 540)

    # find the board's ST-LINK virtual COM port (waits until it is plugged in)
    from serial.tools import list_ports
    port = None
    while port is None:
        ports = list(list_ports.comports())
        st = [p.device for p in ports if "STLink" in (p.description or "") or "STLINK" in (p.description or "").upper()
              or (p.vid == 0x0483)]
        if args.port != "auto" and any(p.device == args.port for p in ports):
            port = args.port
        elif st:
            port = st[0]
        elif args.port == "auto" and ports:
            port = ports[0].device
        else:
            k = screen("Plug the board in", "USB-C cable in the ST-LINK port",
                       f"looking for the board's serial port ... (seen: {', '.join(p.device for p in ports) or 'none'})",
                       (0, 200, 255))
            if k == ord("q"):
                return
            time.sleep(0.5)
    print(f"board serial port: {port}")
    board = Board(port)

    # 1) props check, then replug the board so it calibrates on you
    while True:
        k = screen("Get ready", "Have nearby: " + (", ".join(props) or "nothing"),
                   "Board in BOOT-FROM-FLASH mode. Press SPACE when ready.")
        if k == ord(" "):
            board.armed = True
            break
        if k == ord("q"):
            board.close(); return
    while board.booted_at is None:
        k = screen("Now UNPLUG and REPLUG the board", "then look straight at this screen",
                   "waiting for the board to start ...", (0, 200, 255))
        if k == ord("q"):
            board.close(); return
    beep(660, 300)
    hold("Calibrating: look at this screen", "sit normally, as during an exam", 10, (0, 255, 0))
    t_start = time.time()
    events_before = len(board.events)

    # 2) the schedule
    schedule, stop = [], False
    for i, (key, text, secs, expected, _) in enumerate(acts):
        n0 = time.time()
        r = hold("Normal: look at the exam", f"next: {text}", random.uniform(*NORMAL_S), (0, 255, 0),
                 f"action {i + 1} of {len(acts)}")
        schedule.append({"kind": "normal", "start": n0, "end": time.time()})
        if r == "q":
            stop = True; break
        beep(880)
        a0 = time.time()
        r = hold("NOW: " + key.replace("_", " ").upper(), text, secs, (0, 80, 255))
        a1 = time.time()
        beep(520)
        if r == "q":
            stop = True; break
        if r == "s":
            continue
        schedule.append({"kind": key, "start": a0, "end": a1, "expected": "|".join(expected)})
    if not stop:
        n0 = time.time()
        hold("Normal: look at the exam", "last stretch", 20, (0, 255, 0))
        schedule.append({"kind": "normal", "start": n0, "end": time.time()})
    screen("Done", "saving results ...")
    cv2.waitKey(300)
    board.close()
    cv2.destroyAllWindows()

    # 3) score
    ev = [(t, a) for t, a in board.events[events_before:] if t >= t_start]
    per = {}
    for s in schedule:
        if s["kind"] == "normal":
            continue
        exp = s["expected"].split("|")
        win = [a for t, a in ev if s["start"] <= t <= s["end"] + GRACE_S]
        hit_exp = any(a in exp for a in win)
        hit_any = bool(win)
        s["alerts"] = " ".join(win)
        s["caught_expected"], s["caught_any"] = hit_exp, hit_any
        p = per.setdefault(s["kind"], {"n": 0, "expected": 0, "any": 0})
        p["n"] += 1; p["expected"] += hit_exp; p["any"] += hit_any
    normal_s, fa = 0.0, []
    acts_only = [s for s in schedule if s["kind"] != "normal"]
    for s in schedule:
        if s["kind"] != "normal":
            continue
        a, b = s["start"] + SETTLE_S, s["end"]
        if b <= a:
            continue
        normal_s += b - a
        for t, al in ev:
            # an alert right after an action (within the grace window) belongs to that action
            if a <= t <= b and not any(x["start"] <= t <= x["end"] + GRACE_S for x in acts_only):
                fa.append((t, al))
    n = sum(p["n"] for p in per.values())
    caught = sum(p["expected"] for p in per.values())
    summary = {
        "tag": args.tag, "date": datetime.now().isoformat(timespec="seconds"),
        "actions": n, "caught_expected": caught, "recall_expected": caught / max(n, 1),
        "caught_any": sum(p["any"] for p in per.values()),
        "normal_minutes": normal_s / 60, "false_alarms": len(fa),
        "false_alarms_per_min": len(fa) / max(normal_s / 60, 1e-9),
        "false_alarm_types": {k: sum(1 for _, a in fa if a == k) for k in {a for _, a in fa}},
        "per_action": per, "completed": not stop,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out, "schedule.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["kind", "start", "end", "expected", "alerts", "caught_expected", "caught_any"])
        w.writeheader()
        for s in schedule:
            w.writerow({k: (round(v - t_start, 2) if k in ("start", "end") else v) for k, v in s.items()})
    with open(os.path.join(out, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "alert"])
        for t, a in ev:
            w.writerow([round(t - t_start, 2), a])

    print(f"\n========== board test '{args.tag}' ==========")
    print(f"caught (expected alert): {caught}/{n} = {caught / max(n, 1):.0%}   any alert: {summary['caught_any']}/{n}")
    for k, p in sorted(per.items()):
        print(f"  {k:<11} {p['expected']}/{p['n']} expected   ({p['any']}/{p['n']} any alert)")
    print(f"false alarms: {len(fa)} in {normal_s / 60:.1f} min of normal behaviour "
          f"= {summary['false_alarms_per_min']:.2f}/min   {summary['false_alarm_types']}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
