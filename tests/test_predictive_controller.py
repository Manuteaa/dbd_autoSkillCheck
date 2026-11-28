"""Offline state-machine tests; stubs the Windows/input-only dependencies."""
import sys
import types
import unittest

from test_predictive_geometry import make_frame, Zone

if 'mss' not in sys.modules:
    try:
        import mss
    except ImportError:
        mod = types.ModuleType('mss')
        mod.MSS = object
        sys.modules['mss'] = mod
if 'pynput' not in sys.modules:
    try:
        import pynput
    except ImportError:
        mod = types.ModuleType('pynput')
        mod.keyboard = types.SimpleNamespace(Key=types.SimpleNamespace(f8='f8', f9='f9'))
        sys.modules['pynput'] = mod
try:
    from dbd.utils import directkeys
except ImportError:
    # The original repository supplies this when the add-on is installed.
    fakepkg = types.ModuleType('dbd.utils')
    fakepkg.__path__ = []
    sys.modules['dbd.utils'] = fakepkg
    fake = types.ModuleType('dbd.utils.directkeys')
    fake.SPACE = 'space'
    fake.PressKey = lambda key: None
    fake.ReleaseKey = lambda key: None
    sys.modules['dbd.utils.directkeys'] = fake

from dbd.inference.predictive_geometry import PolarDetector
from dbd.predictive_macro import PredictiveController, Settings


class ControllerTests(unittest.TestCase):
    def test_one_shot_and_rearm_after_disappearance(self):
        c = PredictiveController(PolarDetector(), Settings(auto_center=False))
        # Movement: 1200 deg/s, 5ms between camera frames.
        for i in range(4):
            t = 100 + .005*i
            angle = 222 + 6*i
            c.update(make_frame(angle, (Zone(268, 32, 7),)), t, t)
        self.assertIsNotNone(c.motion.speed)
        c.mark_fired(100.015)
        for i in range(8):
            t = 100.02 + .005*i
            self.assertIsNone(c.update(make_frame(244 + 6*i,
                                                   (Zone(268, 32, 7),)), t, t))
            self.assertTrue(c.latched)
        # Only a genuine disappearance permits a new shot.
        blank = make_frame(235, ())
        blank[:] = (25, 25, 25)
        for i in range(40):
            t = 100.40 + .005*i
            c.update(blank, t, t)
        self.assertFalse(c.latched)
        self.assertFalse(c.zones)

    def test_two_sectors_allow_two_distinct_shots(self):
        c = PredictiveController(PolarDetector(), Settings(auto_center=False))
        sectors = (Zone(260, 28, 8), Zone(90, 30, 8))
        first = None
        for i in range(4):
            t = 70 + .005*i
            first = c.update(make_frame(218 + 6*i, sectors), t, t)
        self.assertIsNotNone(first)
        self.assertLess(abs(first.zone.start - 260), 6)
        c.mark_fired(70.015, first.zone)
        self.assertFalse(c.latched, "the second white sector is still pending")
        next_aim = c.update(make_frame(248, sectors), 70.020, 70.020)
        self.assertIsNotNone(next_aim)
        self.assertLess(abs(next_aim.zone.start - 90), 6)
        c.mark_fired(70.020, next_aim.zone)
        self.assertTrue(c.latched)
        self.assertIsNone(c.update(make_frame(254, sectors), 70.025, 70.025))

    def test_requires_three_valid_needle_observations(self):
        c = PredictiveController(PolarDetector(), Settings(auto_center=False))
        for i in range(2):
            t = 10 + i*.006
            result = c.update(make_frame(210+i*6, (Zone(262, 28, 7),)), t, t)
            self.assertIsNone(result)


if __name__ == '__main__':
    unittest.main()
