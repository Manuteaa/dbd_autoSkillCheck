"""Low-latency, geometric DBD skill-check tracking.

A self-contained module: the runtime loop requires NumPy and OpenCV only.
Angles are clockwise from 12 o'clock. This is GPL-3.0-or-later derivative
research software for the Manuteaa/dbd_autoSkillCheck project.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


def cw_delta(a: float, b: float) -> float:
    """Clockwise angle from a to b, in [0, 360)."""
    return (b - a) % 360.0


def signed_delta(a: float, b: float) -> float:
    """Shortest signed angle difference b-a, in [-180,180)."""
    return (b - a + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Zone:
    start: float  # clockwise-first arc boundary
    width: float  # degrees clockwise; does not include a full revolution
    strength: float

    @property
    def end(self) -> float:
        return (self.start + self.width) % 360.0


@dataclass(frozen=True)
class VisionResult:
    needle_deg: float | None
    needle_confidence: float
    zones: tuple[Zone, ...]
    center: tuple[int, int]
    radius: int


class PolarDetector:
    """Sample only a thin polar grid, avoiding general-purpose neural inference.

    Angle and radius config may be changed to accommodate UI/HUD scaling. The
    default geometry matches the source repository's 224px centre crop at 1080p.
    """

    def __init__(
        self,
        width: int = 224,
        height: int = 224,
        *,
        center_x: int | None = None,
        center_y: int | None = None,
        radius: int = 65,
        white_value: int = 155,
        needle_score_min: int = 11,
    ) -> None:
        self.width, self.height = width, height
        self.cx = width // 2 if center_x is None else center_x
        self.cy = (height // 2 - 15) if center_y is None else center_y
        self.radius = radius
        self.white_value = white_value
        self.needle_score_min = needle_score_min
        self._make_maps()

    def update_geometry(self, cx: int, cy: int, radius: int) -> None:
        if (cx, cy, radius) != (self.cx, self.cy, self.radius):
            self.cx, self.cy, self.radius = cx, cy, radius
            self._make_maps()

    def _make_maps(self) -> None:
        # Polar lookup has only ~33k pixels, so the hot loop is vectorized.
        theta = np.deg2rad(np.arange(360, dtype=np.float32))
        self.sin_t, self.cos_t = np.sin(theta), np.cos(theta)

        self.needle_r = np.arange(max(15, round(self.radius * 0.38)),
                                  round(self.radius * 1.38) + 1, dtype=np.float32)
        self.zone_r = np.arange(max(5, self.radius - 7), self.radius + 9,
                                dtype=np.float32)
        self.n_x, self.n_y = self._coords(self.needle_r)
        self.z_x, self.z_y = self._coords(self.zone_r)
        self.inner = self.needle_r < self.radius * 0.92
        self.outer = self.needle_r >= self.radius * 0.92

    def _coords(self, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.rint(self.cx + radii[:, None] * self.sin_t).astype(np.int16)
        y = np.rint(self.cy - radii[:, None] * self.cos_t).astype(np.int16)
        return np.clip(x, 0, self.width - 1), np.clip(y, 0, self.height - 1)

    def detect(self, frame_bgr: np.ndarray, *, detect_zones: bool = True) -> VisionResult:
        """Return red needle angle and candidate bright ring arcs.

        The white arc is a *success* sector, not a guaranteed great-sector
        boundary. Calibrate `entry_offset_deg` in the caller for a specific
        rendering and mode before relying on great-hit accuracy.
        """
        if frame_bgr.shape[:2] != (self.height, self.width):
            raise ValueError(f"Expected {(self.height, self.width)} BGR crop; got {frame_bgr.shape}")
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        bgr = frame_bgr[self.n_y, self.n_x]
        sampled = hsv[self.n_y, self.n_x]
        h, s, v = sampled[:, :, 0], sampled[:, :, 1], sampled[:, :, 2]
        # Red hue + red-channel dominance reject orange scenery and clothing.
        red = (((h < 13) | (h > 173)) & (s >= 115) & (v >= 120)
               & (bgr[:, :, 2].astype(np.int16) > bgr[:, :, 1].astype(np.int16) * 1.4 + 15))
        inner = red[self.inner].sum(axis=0)
        outer = red[self.outer].sum(axis=0)
        raw = (inner + outer).astype(np.float32)
        raw[(inner < 3) | (outer < 3)] = 0
        scores = (np.roll(raw, 1) + 2 * raw + np.roll(raw, -1)) / 4
        peak = int(np.argmax(scores))
        confidence = float(scores[peak])
        needle = None
        if confidence >= self.needle_score_min:
            neighbors = (np.arange(peak - 4, peak + 5) % 360).astype(np.int32)
            weights = raw[neighbors] + 0.001
            offsets = signed_delta_array(peak, neighbors)
            needle = float((peak + np.dot(offsets, weights) / weights.sum()) % 360)

        zones: tuple[Zone, ...] = ()
        if detect_zones:
            z_hsv = hsv[self.z_y, self.z_x]
            # Bright, nearly neutral ring pixels. The baseline ring is thin;
            # success sectors are visually thicker and produce higher scores.
            value, saturation = z_hsv[:, :, 2], z_hsv[:, :, 1]
            white = (value >= self.white_value) & (saturation <= 115)
            occupancy = white.sum(axis=0).astype(np.float32)
            scores_z = (np.roll(occupancy, 2) + np.roll(occupancy, 1)
                        + 2 * occupancy + np.roll(occupancy, -1)
                        + np.roll(occupancy, -2)) / 6
            baseline = float(np.median(scores_z))
            # In screenshots the gray circle occupies only ~1 radial pixel,
            # while its white success arc occupies several.
            threshold = max(3.3, baseline + 1.5)
            active = scores_z >= threshold
            active = close_gaps(active, max_gap=2)
            ranges = circular_runs(active)
            found = []
            for start, length in ranges:
                if 7 <= length <= 100:
                    arc_scores = scores_z[np.arange(start, start + length) % 360]
                    strength = float(arc_scores.mean() - baseline)
                    if strength >= 1.5:
                        found.append(Zone(float(start), float(length), strength))
            zones = tuple(sorted(found, key=lambda z: z.strength, reverse=True))

        return VisionResult(needle, confidence, zones, (self.cx, self.cy), self.radius)


def signed_delta_array(peak: int, indices: np.ndarray) -> np.ndarray:
    return ((indices - peak + 180) % 360 - 180).astype(np.float32)


def close_gaps(mask: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Close short circular false gaps without scipy dependency."""
    result = mask.copy()
    if not np.any(mask) or np.all(mask):
        return result
    for start, size in circular_runs(~mask):
        if size <= max_gap:
            result[np.arange(start, start + size) % len(mask)] = True
    return result


def circular_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, length) for clockwise true runs in a circular mask."""
    n = len(mask)
    if not np.any(mask):
        return []
    if np.all(mask):
        return [(0, n)]
    # Break the circular sequence at a false sample.
    cut = int(np.flatnonzero(~mask)[0])
    ordered = np.roll(mask, -(cut + 1))
    padded = np.r_[False, ordered, False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    return [((int(s) + cut + 1) % n, int(e - s)) for s, e in zip(starts, ends)]


class MotionTracker:
    """Tiny, timestamp-aware least-squares motion estimator.

    Uses capture *midpoint* timestamps; unlike a fixed sleep, its prediction
    adapts to needle speed. Resets on stale or implausible measurements.
    """
    def __init__(self, history: int = 7, *, max_speed: float = 3000.0) -> None:
        self.samples: deque[tuple[float, float]] = deque(maxlen=history)
        self.max_speed = max_speed
        self.speed: float | None = None
        self.rms_error = math.inf

    def reset(self) -> None:
        self.samples.clear()
        self.speed = None
        self.rms_error = math.inf

    def update(self, angle: float, timestamp: float) -> float | None:
        if self.samples:
            last_t, last_deg = self.samples[-1]
            dt = timestamp - last_t
            change = signed_delta(last_deg % 360, angle)
            if dt <= 0 or dt > 0.12 or abs(change / dt) > self.max_speed:
                self.reset()
            elif self.speed is not None:
                # A duplicate frame (near zero delta) is not a new needle
                # observation; noisy optical reports are common around bloom.
                residual = change - self.speed * dt
                if abs(residual) > max(8, 0.40 * abs(self.speed * dt)):
                    self.reset()
        unwrapped = angle
        if self.samples:
            unwrapped = self.samples[-1][1] + signed_delta(self.samples[-1][1] % 360, angle)
        self.samples.append((timestamp, unwrapped))
        if len(self.samples) < 3:
            self.speed = None
            return None
        # The small constant-size regression avoids numpy allocations.
        t_ref = self.samples[0][0]
        count = len(self.samples)
        mt = sum(t - t_ref for t, _ in self.samples) / count
        ma = sum(a for _, a in self.samples) / count
        denom = sum(((t - t_ref) - mt) ** 2 for t, _ in self.samples)
        if denom <= 1e-10:
            return None
        slope = sum(((t - t_ref) - mt) * (a - ma) for t, a in self.samples) / denom
        if not 30 <= abs(slope) <= self.max_speed:
            self.speed = None
            return None
        self.rms_error = math.sqrt(sum((a - (ma + slope * ((t - t_ref) - mt))) ** 2
                                       for t, a in self.samples) / count)
        self.speed = slope
        return slope


@dataclass(frozen=True)
class Aim:
    deadline: float
    target_angle: float
    speed_deg_s: float
    zone: Zone
    remaining_deg: float
    nominal_error_deg: float


def predict_aim(
    *,
    angle: float,
    speed: float,
    captured_at: float,
    now: float,
    zones: tuple[Zone, ...],
    entry_offset_deg: float = 5.0,
    latency_ms: float = 10.0,
    max_horizon_ms: float = 350.0,
    max_late_ms: float = 2.0,
    motion_rms_deg: float = 0.0,
) -> Aim | None:
    """Estimate when needle hits early part of nearest forthcoming bright arc.

    `latency_ms` includes image age + OS input dispatch delay, and must be
    measured locally. This function is deterministic for offline testing.
    """
    if abs(speed) < 30.0 or not zones:
        return None
    direction = 1 if speed > 0 else -1
    options = []
    for zone in zones:
        # Enter the visible white sector in the direction of motion.
        entry = zone.start if direction > 0 else zone.end
        offset = min(max(entry_offset_deg, 1.5), zone.width * 0.40)
        target = (entry + direction * offset) % 360
        ahead = (direction * (target - angle)) % 360.0
        if ahead > 220.0:
            continue  # already passed; never schedule a second revolution
        travel = ahead / abs(speed)
        deadline = captured_at + travel - latency_ms / 1000.0
        if travel * 1000 > max_horizon_ms or deadline < now - max_late_ms / 1000.0:
            continue
        options.append(Aim(deadline, target, speed, zone, ahead, motion_rms_deg))
    return min(options, key=lambda a: a.deadline) if options else None
