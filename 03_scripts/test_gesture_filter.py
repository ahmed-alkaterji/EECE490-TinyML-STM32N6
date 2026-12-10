"""Tests for the debouncing logic, using simulated frames at 25 frames per second.

Run:  python test_gesture_filter.py
"""

from gesture_media_control import GestureFilter, MediaKeys, Player, parse_line

FPS = 25


def run(segments, **kw):
    """segments: list of (gesture, seconds). Returns [(time, action), ...]."""
    f = GestureFilter(**kw)
    t, out = 0.0, []
    for gesture, secs in segments:
        for _ in range(round(secs * FPS)):
            a = f.update(t, gesture, 0.9)
            if a:
                out.append((round(t, 2), a))
            t += 1 / FPS
    return out


def actions(segments, **kw):
    return [a for _, a in run(segments, **kw)]


def test_brief_flash_is_ignored():
    assert actions([("none", 1), ("palm", 0.2), ("none", 1)]) == []


def test_held_palm_pauses_once():
    assert actions([("none", 0.5), ("palm", 3), ("none", 1)]) == ["pause"]


def test_one_shot_needs_release_before_repeating():
    seq = [("peace", 2), ("none", 1), ("peace", 2)]
    assert actions(seq) == ["next", "next"]


def test_volume_repeats_while_held():
    out = actions([("like", 2.0)])
    assert set(out) == {"volume_up"} and 4 <= len(out) <= 6, out


def test_noisy_frames_still_count():
    # palm with every 5th frame misdetected as fist: still a steady palm
    frames = [("fist" if i % 5 == 0 else "palm", 1 / FPS) for i in range(50)]
    assert actions(frames) == ["pause"]


def test_cooldown_between_one_shot_actions():
    times = run([("peace", 0.6), ("ok", 2)])
    assert [a for _, a in times] == ["next", "play"]
    assert times[1][0] - times[0][0] >= 1.0


def test_low_confidence_and_no_gesture_ignored():
    f = GestureFilter()
    assert all(f.update(i / FPS, "palm", 0.3) is None for i in range(50))
    assert all(f.update(2 + i / FPS, "no_gesture", 0.95) is None for i in range(50))


def test_play_pause_state():
    p = Player(MediaKeys(dry_run=True), playing=True)
    assert p.do("play").startswith("play (already")
    assert p.do("pause") == "pause"
    assert p.do("pause").startswith("pause (already")
    assert p.do("play") == "play"


def test_parse_line():
    assert parse_line("GES palm 0.91\r\n") == ("palm", 0.91)
    assert parse_line("GES palm 91") == ("palm", 0.91)
    assert parse_line("GES none 0") == ("none", 0.0)
    assert parse_line("Inference time: 9 ms") is None
    assert parse_line("GES palm abc") is None


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} tests passed")
