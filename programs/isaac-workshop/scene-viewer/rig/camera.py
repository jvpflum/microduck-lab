"""Camera rig for the viewer: pure Python, no Kit imports, so it can be unit tested anywhere.

The client sends *intents* (move direction, look deltas, orbit drags), never positions. The rig integrates them every
rendered frame with critically damped smoothing, so the motion stays fluid even when network packets arrive unevenly.
Units are metres, Z up.
"""
import math

HALF_PI = math.pi / 2 - 1e-3


def _damp(cur, tgt, tau, dt):
    """Frame-rate independent exponential approach of cur toward tgt with time constant tau (s)."""
    if tau <= 0:
        return tgt
    return tgt + (cur - tgt) * math.exp(-dt / tau)


def _v(a, b, f):
    return [a[i] + (b[i] - a[i]) * f for i in range(3)]


def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _len(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _ease(x):  # smootherstep: zero velocity and acceleration at both ends
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (x * 6 - 15) + 10)


def yaw_pitch(eye, tgt):
    d = _sub(tgt, eye)
    yaw = math.atan2(d[1], d[0])
    pitch = math.atan2(d[2], math.hypot(d[0], d[1]))
    return yaw, pitch


def direction(yaw, pitch):
    cp = math.cos(pitch)
    return [cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)]


class CameraRig:
    def __init__(self, eye=(3, -3, 1.5), tgt=(0, 0, 0.5), focal=35.0, speed=1.0):
        self.mode = "fly"  # fly | orbit
        self.pos = list(eye)
        self.yaw, self.pitch = yaw_pitch(eye, tgt)
        self.yaw_t, self.pitch_t = self.yaw, self.pitch
        self.vel = [0.0, 0.0, 0.0]
        self.intent = [0.0, 0.0, 0.0]  # forward, right, up in -1..1
        self.boost = 1.0
        self.speed = speed  # m/s at intent 1
        self.focal = self.focal_t = focal
        self.fstop, self.focus = 0.0, _len(_sub(tgt, eye))
        self.look_sens = 0.0022  # radians per mouse pixel
        self.intent_age = 0.0
        # orbit state
        self.pivot = list(tgt)
        self.radius = self.radius_t = max(0.05, _len(_sub(tgt, eye)))
        # glide state
        self._glide = None
        self.moved = True

    # ---- inputs
    def set_intent(self, mv, boost=False):
        self.intent = [max(-1.0, min(1.0, float(x))) for x in mv[:3]]
        self.boost = 4.0 if boost else 1.0
        self.intent_age = 0.0
        if any(abs(x) > 1e-3 for x in self.intent):
            self._glide = None

    def look(self, dx, dy):
        if dx or dy:
            self._glide = None
        self.yaw_t -= dx * self.look_sens
        self.pitch_t = max(-HALF_PI, min(HALF_PI, self.pitch_t - dy * self.look_sens))

    def zoom(self, steps):
        """Mouse wheel: in orbit mode dolly toward the pivot; in fly mode change the travel speed."""
        if self.mode == "orbit":
            self.radius_t = max(0.03, self.radius_t * (1.12 ** steps))
            self._glide = None
        else:
            self.speed = max(0.02, min(60.0, self.speed * (1.2 ** -steps)))

    def set_mode(self, mode, pivot=None):
        if mode == self.mode and pivot is None:
            return
        fwd = direction(self.yaw, self.pitch)
        if mode == "orbit":
            if pivot is None:
                d = self.focus if self.focus > 0.05 else 1.0
                pivot = [self.pos[i] + fwd[i] * d for i in range(3)]
            self.pivot = list(pivot)
            self.radius = self.radius_t = max(0.03, _len(_sub(self.pivot, self.pos)))
            self.yaw, self.pitch = yaw_pitch(self.pos, self.pivot)
            self.yaw_t, self.pitch_t = self.yaw, self.pitch
        self.mode = mode

    def glide_to(self, eye, tgt, focal=None, fstop=None, focus=None, seconds=1.8):
        """Fly smoothly to a bookmark: position and aim ease together, the lens follows."""
        y1, p1 = yaw_pitch(eye, tgt)
        y0 = self.yaw
        dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi  # take the short way round
        dist = _len(_sub(eye, self.pos))
        seconds = seconds if dist > 1e-3 else 0.6
        self._glide = dict(
            t=0.0, T=max(0.2, seconds), p0=list(self.pos), p1=list(eye), y0=y0, y1=y0 + dy, pi0=self.pitch, pi1=p1,
            f0=self.focal, f1=float(focal or self.focal), tgt=list(tgt),
        )
        self.vel = [0.0, 0.0, 0.0]
        if fstop is not None:
            self.fstop = float(fstop)
        if focus is not None:
            self.focus = float(focus)
        else:
            self.focus = _len(_sub(tgt, eye))

    # ---- per frame
    def update(self, dt):
        dt = max(1e-4, min(0.1, dt))
        before = (tuple(self.pos), self.yaw, self.pitch, self.focal)
        self.intent_age += dt
        if self.intent_age > 0.3:  # lost packets must never leave the camera drifting
            self.intent = [0.0, 0.0, 0.0]
        if self._glide:
            g = self._glide
            g["t"] += dt
            u = _ease(g["t"] / g["T"])
            # arc slightly upward on long moves, like a crane, so we don't clip through props
            lift = 4 * u * (1 - u) * min(0.6, 0.12 * _len(_sub(g["p1"], g["p0"])))
            self.pos = _v(g["p0"], g["p1"], u)
            self.pos[2] += lift
            self.yaw = self.yaw_t = g["y0"] + (g["y1"] - g["y0"]) * u
            self.pitch = self.pitch_t = g["pi0"] + (g["pi1"] - g["pi0"]) * u
            self.focal = self.focal_t = g["f0"] + (g["f1"] - g["f0"]) * u
            if g["t"] >= g["T"]:
                self.pivot = g["tgt"]
                self.radius = self.radius_t = max(0.03, _len(_sub(self.pivot, self.pos)))
                self._glide = None
        elif self.mode == "orbit":
            self.yaw = _damp(self.yaw, self.yaw_t, 0.06, dt)
            self.pitch = _damp(self.pitch, self.pitch_t, 0.06, dt)
            self.radius = _damp(self.radius, self.radius_t, 0.09, dt)
            if abs(self.yaw - self.yaw_t) < 1e-5 and abs(self.pitch - self.pitch_t) < 1e-5 and abs(self.radius - self.radius_t) < 1e-5:
                self.yaw, self.pitch, self.radius = self.yaw_t, self.pitch_t, self.radius_t
            # WASD in orbit mode slides the pivot
            fwd = direction(self.yaw, 0)
            right = [math.sin(self.yaw), -math.cos(self.yaw), 0]
            sp = self.speed * self.boost * 0.6
            for i in range(3):
                self.pivot[i] += (fwd[i] * self.intent[0] + right[i] * self.intent[1]) * sp * dt
            self.pivot[2] += self.intent[2] * sp * dt
            d = direction(self.yaw, self.pitch)
            self.pos = [self.pivot[i] - d[i] * self.radius for i in range(3)]
            self.focus = self.radius
        else:
            self.yaw = _damp(self.yaw, self.yaw_t, 0.045, dt)
            self.pitch = _damp(self.pitch, self.pitch_t, 0.045, dt)
            if abs(self.yaw - self.yaw_t) < 1e-5 and abs(self.pitch - self.pitch_t) < 1e-5:
                self.yaw, self.pitch = self.yaw_t, self.pitch_t
            fwd = direction(self.yaw, self.pitch)
            right = [math.sin(self.yaw), -math.cos(self.yaw), 0]
            sp = self.speed * self.boost
            want = [(fwd[i] * self.intent[0] + right[i] * self.intent[1]) * sp for i in range(3)]
            want[2] += self.intent[2] * sp
            for i in range(3):
                self.vel[i] = _damp(self.vel[i], want[i], 0.14, dt)
                if want[i] == 0 and abs(self.vel[i]) < 0.004 * self.speed:
                    self.vel[i] = 0.0  # settle exactly, so "still" really is still and the path tracer can refine
                self.pos[i] += self.vel[i] * dt
        self.focal = _damp(self.focal, self.focal_t, 0.08, dt)
        if abs(self.focal - self.focal_t) < 1e-3:
            self.focal = self.focal_t
        after = (tuple(self.pos), self.yaw, self.pitch, self.focal)
        self.moved = any(abs(a - b) > 1e-6 for a, b in zip(before[0] + before[1:], after[0] + after[1:]))
        return self.moved

    def eye_target(self):
        d = direction(self.yaw, self.pitch)
        return list(self.pos), [self.pos[i] + d[i] for i in range(3)]

    def state(self):
        return dict(mode=self.mode, pos=[round(x, 3) for x in self.pos], yaw=round(math.degrees(self.yaw), 1),
                    pitch=round(math.degrees(self.pitch), 1), speed=round(self.speed, 3), focal=round(self.focal, 1),
                    fstop=round(self.fstop, 2), focus=round(self.focus, 3))
