import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rig"))
from camera import CameraRig  # noqa: E402


def run(rig, secs, dt=1 / 60):
    for _ in range(int(secs / dt)):
        rig.update(dt)


def test_forward_motion_reaches_speed_and_stops_when_input_ends():
    rig = CameraRig((0, 0, 1), (1, 0, 1), speed=2.0)
    for _ in range(60):
        rig.set_intent((1, 0, 0))
        rig.update(1 / 60)
    assert 1.4 < rig.pos[0] < 2.0 and abs(rig.pos[1]) < 1e-6
    run(rig, 1.0)  # intents expire after 0.3 s, the camera coasts to a stop
    x = rig.pos[0]
    run(rig, 0.5)
    assert abs(rig.pos[0] - x) < 1e-3


def test_frame_rate_independent():
    a, b = CameraRig((0, 0, 0), (1, 0, 0), speed=1), CameraRig((0, 0, 0), (1, 0, 0), speed=1)
    for _ in range(30):
        a.set_intent((1, 1, 0)); a.update(1 / 30)
    for _ in range(120):
        b.set_intent((1, 1, 0)); b.update(1 / 120)
    assert math.dist(a.pos, b.pos) < 0.03


def test_glide_lands_exactly_on_bookmark():
    rig = CameraRig((5, 5, 2), (0, 0, 0))
    rig.glide_to((1, -1, 0.5), (0, 0, 0.3), focal=50, fstop=8)
    run(rig, 2.5)
    assert math.dist(rig.pos, (1, -1, 0.5)) < 1e-6
    assert abs(rig.focal - 50) < 0.1 and rig.fstop == 8
    eye, tgt = rig.eye_target()
    d = [tgt[i] - eye[i] for i in range(3)]
    want = [-1, 1, -0.2]
    n = math.sqrt(sum(x * x for x in want))
    assert math.dist(d, [x / n for x in want]) < 1e-6


def test_orbit_keeps_pivot_distance():
    rig = CameraRig((2, 0, 0), (0, 0, 0))
    rig.set_mode("orbit", pivot=(0, 0, 0))
    rig.look(400, 0)
    run(rig, 1.0)
    assert abs(math.dist(rig.pos, (0, 0, 0)) - 2) < 1e-6
    assert abs(rig.pos[1]) > 0.5  # it actually went round


def test_pitch_is_clamped():
    rig = CameraRig((0, 0, 0), (1, 0, 0))
    rig.look(0, -100000)
    run(rig, 1)
    assert rig.pitch < math.pi / 2


def test_settles_to_exactly_still():
    rig = CameraRig((0, 0, 0), (1, 0, 0))
    rig.set_intent((1, 0, 0)); rig.look(30, 10); rig.update(1 / 60)
    run(rig, 3)
    assert rig.update(1 / 60) is False
