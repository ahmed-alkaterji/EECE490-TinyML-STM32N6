"""Control music on the laptop with hand gestures detected on the STM32N6570-DK.

The board runs the gesture detector and prints one line per camera frame over the
ST-LINK USB cable (a virtual COM port):

    GES <gesture> <confidence>        e.g.  GES palm 0.91
    GES none 0                        when no gesture is detected in that frame

This script reads those lines, keeps only gestures that are held steadily, and presses
the laptop's media keys, so it works with Spotify, YouTube, VLC or any player that
reacts to keyboard media keys.

    like     -> volume up    (repeats while held)
    dislike  -> volume down  (repeats while held)
    palm     -> pause
    fist     -> previous track
    peace    -> next track
    ok       -> play

Usage:
    pip install pyserial
    python gesture_media_control.py                 # auto-detect the board's COM port
    python gesture_media_control.py --port COM5     # or name it
    python gesture_media_control.py --dry-run       # print actions, press no keys
    python gesture_media_control.py --stdin         # test without the board: type "GES palm 0.9"
"""

import argparse
import sys
import time
from collections import deque

# --------------------------------------------------------------------------------------
# Gesture -> action
# --------------------------------------------------------------------------------------
ACTIONS = {
    "like": "volume_up",
    "dislike": "volume_down",
    "palm": "pause",
    "fist": "previous",
    "peace": "next",
    "ok": "play",
}
REPEATING = {"volume_up", "volume_down"}  # fire again every --repeat seconds while held


# --------------------------------------------------------------------------------------
# Media keys
# --------------------------------------------------------------------------------------
class MediaKeys:
    """Presses keyboard media keys. Windows: built-in (ctypes). macOS/Linux: needs pynput."""

    VK = {  # Windows virtual-key codes
        "play_pause": 0xB3,
        "next": 0xB0,
        "previous": 0xB1,
        "volume_up": 0xAF,
        "volume_down": 0xAE,
    }

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self._press = None
        if dry_run:
            return
        if sys.platform == "win32":
            import ctypes

            user32 = ctypes.windll.user32
            KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP = 0x1, 0x2

            def press(name):
                vk = self.VK[name]
                user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY, 0)
                user32.keybd_event(vk, 0, KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP, 0)

            self._press = press
        else:
            try:
                from pynput.keyboard import Controller, Key
            except ImportError:
                sys.exit("On macOS/Linux install pynput:  pip install pynput")
            kb = Controller()
            keys = {
                "play_pause": Key.media_play_pause,
                "next": Key.media_next,
                "previous": Key.media_previous,
                "volume_up": Key.media_volume_up,
                "volume_down": Key.media_volume_down,
            }

            def press(name):
                kb.press(keys[name])
                kb.release(keys[name])

            self._press = press

    def press(self, name: str) -> None:
        if not self.dry_run:
            self._press(name)


class Player:
    """Turns actions into key presses.

    Keyboards have a single play/pause *toggle* key, so the script remembers whether music
    is playing: 'palm' only presses it when playing, 'ok' only when paused. If you pause
    with the mouse, the next palm/ok may be ignored once; the other gesture fixes it.
    """

    def __init__(self, keys: MediaKeys, playing: bool = True):
        self.keys = keys
        self.playing = playing

    def do(self, action: str) -> str:
        """Perform an action; return a short description of what was done."""
        if action == "pause":
            if not self.playing:
                return "pause (already paused, nothing sent)"
            self.keys.press("play_pause")
            self.playing = False
            return "pause"
        if action == "play":
            if self.playing:
                return "play (already playing, nothing sent)"
            self.keys.press("play_pause")
            self.playing = True
            return "play"
        self.keys.press(action)
        if action in ("next", "previous"):
            self.playing = True  # players start playing after a skip
        return action


# --------------------------------------------------------------------------------------
# Debouncing: only a gesture held steadily triggers an action
# --------------------------------------------------------------------------------------
class GestureFilter:
    """Decides when a stream of per-frame detections becomes an action.

    - A gesture must fill at least `agree` of the frames seen in the last `hold` seconds
      (and at least `min_frames` frames) to count as "held".
    - One-shot actions (play, pause, next, previous) fire once per hold: the hand must be
      lowered (or change gesture) before the same action can fire again, and no two
      one-shot actions fire within `cooldown` seconds.
    - Volume actions repeat every `repeat` seconds while the gesture stays held.
    """

    def __init__(self, hold=0.5, agree=0.7, min_frames=3, min_conf=0.6, cooldown=1.0, repeat=0.3):
        self.hold, self.agree, self.min_frames = hold, agree, min_frames
        self.min_conf, self.cooldown, self.repeat = min_conf, cooldown, repeat
        self.frames = deque()  # (time, gesture or None)
        self.active = None  # gesture currently held and already acted on
        self.last_fire = -1e9  # time of the last action of any kind
        self.last_oneshot = -1e9  # time of the last one-shot action

    def update(self, t: float, gesture, conf: float):
        """Feed one frame. Returns the action to perform now, or None."""
        if gesture not in ACTIONS or conf < self.min_conf:
            gesture = None  # unknown, no_gesture, none, or low confidence
        self.frames.append((t, gesture))
        while self.frames and self.frames[0][0] < t - self.hold:
            self.frames.popleft()

        # Judge only once the window covers (almost) the whole hold time; otherwise a gesture
        # could fire from its first 3 frames, and one misdetected frame would then re-arm it.
        window_full = t - self.frames[0][0] >= 0.8 * self.hold
        held = self._held() if window_full else None
        if held is None:
            self.active = None  # hand lowered or unclear: re-arm
            return None

        action = ACTIONS[held]
        if held != self.active:  # a newly held gesture
            if action not in REPEATING and t - self.last_oneshot < self.cooldown:
                return None
            self.active = held
            return self._fire(t, action)
        if action in REPEATING and t - self.last_fire >= self.repeat:
            return self._fire(t, action)
        return None

    def _held(self):
        n = len(self.frames)
        if n < self.min_frames:
            return None
        counts = {}
        for _, g in self.frames:
            if g is not None:
                counts[g] = counts.get(g, 0) + 1
        if not counts:
            return None
        best = max(counts, key=counts.get)
        return best if counts[best] >= self.min_frames and counts[best] / n >= self.agree else None

    def _fire(self, t, action):
        self.last_fire = t
        if action not in REPEATING:
            self.last_oneshot = t
        return action


# --------------------------------------------------------------------------------------
# Input: the board's serial port (or stdin for testing)
# --------------------------------------------------------------------------------------
def parse_line(line: str):
    """'GES palm 91' or 'GES palm 0.91' -> ('palm', 0.91). Other lines -> None (board log messages).

    The firmware prints the confidence as an integer percent (avoids float printf on the MCU).
    """
    parts = line.strip().split()
    if len(parts) != 3 or parts[0] != "GES":
        return None
    try:
        conf = float(parts[2])
    except ValueError:
        return None
    return parts[1], conf / 100 if conf > 1 else conf


def find_board_port():
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:  # ST-LINK virtual COM port: STMicroelectronics USB vendor id 0x0483
        if p.vid == 0x0483 or "stlink" in (p.description or "").lower().replace("-", ""):
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    sys.exit(f"No ST-LINK COM port found (ports seen: {names}). Plug in the board or pass --port.")


def serial_lines(port, baud):
    import serial

    with serial.Serial(port, baud, timeout=1) as ser:
        print(f"Listening on {port} at {baud} baud. Ctrl+C to stop.")
        while True:
            raw = ser.readline()
            if raw:
                yield raw.decode("ascii", errors="ignore")


def stdin_lines():
    print('Type lines like "GES palm 0.9" (each line = one frame). Ctrl+C to stop.')
    for line in sys.stdin:
        yield line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port, e.g. COM5 (default: auto-detect the ST-LINK)")
    ap.add_argument("--baud", type=int, default=115200, help="must match the board's UART (default 115200)")
    ap.add_argument("--stdin", action="store_true", help="read GES lines from the keyboard instead of the board")
    ap.add_argument("--dry-run", action="store_true", help="print actions without pressing media keys")
    ap.add_argument("--paused", action="store_true", help="music is paused when the script starts")
    ap.add_argument("--hold", type=float, default=0.5, help="seconds a gesture must be held (default 0.5)")
    ap.add_argument("--min-conf", type=float, default=0.6, help="ignore detections below this confidence")
    ap.add_argument("--cooldown", type=float, default=1.0, help="seconds between play/pause/skip actions")
    ap.add_argument("--repeat", type=float, default=0.3, help="seconds between volume steps while held")
    ap.add_argument("--verbose", action="store_true", help="print every frame received")
    args = ap.parse_args()

    player = Player(MediaKeys(dry_run=args.dry_run), playing=not args.paused)
    filt = GestureFilter(hold=args.hold, min_conf=args.min_conf, cooldown=args.cooldown, repeat=args.repeat)
    if args.stdin:
        filt.min_frames = 1  # typed lines arrive slowly: one line counts as a held gesture
        filt.hold = 0.0
        lines = stdin_lines()
    else:
        lines = serial_lines(args.port or find_board_port(), args.baud)

    try:
        for line in lines:
            parsed = parse_line(line)
            if parsed is None:
                if args.verbose and line.strip():
                    print(f"  (board) {line.strip()}")
                continue
            gesture, conf = parsed
            if args.verbose:
                print(f"  frame: {gesture} {conf:.2f}")
            action = filt.update(time.monotonic(), gesture, conf)
            if action:
                print(f"{time.strftime('%H:%M:%S')}  {gesture:<8} -> {player.do(action)}")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
