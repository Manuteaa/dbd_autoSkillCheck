"""Offline geometry and high-speed timing regression tests (no game needed)."""
import math
import unittest

import cv2
import numpy as np

from dbd.inference.predictive_geometry import (
    MotionTracker, PolarDetector, Zone, circular_runs, cw_delta, predict_aim,
)


CX, CY, R = 112, 97, 65


def make_frame(needle_deg: float, zones: tuple[Zone, ...]) -> np.ndarray:
    frame = np.full((224, 224, 3), (28, 26, 23), dtype=np.uint8)
    cv2.circle(frame, (CX, CY), R, (112, 116, 116), 1, cv2.LINE_AA)
    # The highlighted sector is brighter and thicker than the ordinary ring.
    for zone in zones:
        for angle in np.arange(zone.start, zone.start + zone.width, 0.5):
            theta = math.radians(angle)
            x = round(CX + R * math.sin(theta))
            y = round(CY - R * math.cos(theta))
            cv2.circle(frame, (x, y), 3, (235, 240, 245), -1)
    theta = math.radians(needle_deg)
    inner = (round(CX + 35 * math.sin(theta)), round(CY - 35 * math.cos(theta)))
    outer = (round(CX + 94 * math.sin(theta)), round(CY - 94 * math.cos(theta)))
    cv2.line(frame, inner, outer, (6, 10, 245), 3, cv2.LINE_AA)
    return frame


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.detector = PolarDetector(center_x=CX, center_y=CY, radius=R)

    def test_detects_needle_and_white_arc(self):
        image = make_frame(225, (Zone(260, 28, 10),))
        result = self.detector.detect(image)
        self.assertIsNotNone(result.needle_deg)
        self.assertLess(abs(result.needle_deg - 225), 2.7)
        self.assertTrue(result.zones, 'highlighted white arc should be recognized')
        zone = min(result.zones, key=lambda z: abs(z.start-260))
        self.assertLess(abs(zone.start - 260), 6)
        self.assertTrue(18 <= zone.width <= 40, zone)

    def test_wraparound_and_two_sectors(self):
        image = make_frame(310, (Zone(340, 25, 10), Zone(215, 35, 10)))
        result = self.detector.detect(image)
        self.assertIsNotNone(result.needle_deg)
        self.assertLess(abs(result.needle_deg - 310), 3)
        self.assertGreaterEqual(len(result.zones), 2, result.zones)

    def test_no_false_needle_without_red(self):
        image = make_frame(225, (Zone(260, 28, 10),))
        image[:, :, 2] = np.minimum(image[:, :, 2], 80)
        result = self.detector.detect(image)
        self.assertIsNone(result.needle_deg)

    def test_circular_runs(self):
        mask = np.zeros(360, bool)
        mask[355:] = 1
        mask[:8] = 1
        self.assertEqual(circular_runs(mask), [(355, 13)])


class MotionTests(unittest.TestCase):
    def test_unwraps_high_speed_and_wraparound(self):
        tracker = MotionTracker()
        actual_speed = 1760.0
        t0, initial = 10.0, 340.0
        for i in range(15):
            t = t0 + i / 240
            deg = (initial + actual_speed * (t - t0) + 0.25 * math.sin(i)) % 360
            tracker.update(deg, t)
        self.assertIsNotNone(tracker.speed)
        self.assertAlmostEqual(tracker.speed, actual_speed, delta=35)
        self.assertLess(tracker.rms_error, 1.0)

    def test_resets_if_stale(self):
        t = MotionTracker()
        for i in range(6):
            t.update(i * 3, i * 0.004)
        self.assertIsNotNone(t.speed)
        t.update(50, 1.0)
        self.assertIsNone(t.speed)

    def test_predictive_latency_correction(self):
        t = 20.0
        speed = 1500.0
        angle = 240.0
        z = Zone(265.0, 30.0, 7.0)
        aim = predict_aim(angle=angle, speed=speed, captured_at=t,
                          now=t, zones=(z,), entry_offset_deg=5, latency_ms=10)
        self.assertIsNotNone(aim)
        # 30 degrees at 1500 deg/s = 20ms; subtract 10ms latency.
        self.assertAlmostEqual(aim.deadline, t + 0.010, places=5)
        self.assertAlmostEqual(aim.target_angle, 270)

    def test_reverse_motion_enters_sector_from_other_side(self):
        z = Zone(265, 30, 4)
        aim = predict_aim(angle=315, speed=-750, captured_at=1,
                          now=1, zones=(z,), entry_offset_deg=5, latency_ms=0)
        self.assertIsNotNone(aim)
        self.assertAlmostEqual(aim.target_angle, 290)
        self.assertAlmostEqual(aim.remaining_deg, 25)

    def test_no_second_lap_after_target(self):
        z = Zone(265, 30, 4)
        self.assertIsNone(predict_aim(angle=290, speed=1400,
                          captured_at=1, now=1, zones=(z,), latency_ms=10))

    def test_speed_500_to_2400_analytical_deadlines(self):
        for velocity in (500, 800, 1200, 1600, 2000, 2400):
            t0 = 14
            aim = predict_aim(angle=250, speed=velocity,
                              captured_at=t0, now=t0, zones=(Zone(270, 30, 9),),
                              latency_ms=8.0, entry_offset_deg=5.0)
            self.assertIsNotNone(aim)
            self.assertAlmostEqual((aim.deadline + .008-t0)*velocity, 25, places=5)


if __name__ == '__main__':
    unittest.main()
