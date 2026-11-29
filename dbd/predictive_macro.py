"""Predictive, single-shot screen macro based on dbd_autoSkillCheck.

Run from the original repository root:
    python -m dbd.predictive_macro --monitor 1 --dry-run
    python -m dbd.predictive_macro --monitor 1 --live

GPL-3.0-or-later; attribution and setup instructions in README_PREDICTIVE.md.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from mss import MSS
from pynput import keyboard

from dbd.inference.predictive_geometry import MotionTracker, PolarDetector, VisionResult, Zone, predict_aim, signed_delta
from dbd.utils.directkeys import SPACE, PressKey, ReleaseKey


@dataclass
class Settings:
    monitor: int = 1
    live: bool = False
    any_window: bool = False
    window_contains: str = "Dead by Daylight"
    latency_ms: float = 10.0
    entry_offset_deg: float = 5.0
    hold_ms: float = 3.0
    spin_ms: float = 1.3
    center_x: int | None = None
    center_y: int | None = None
    radius: int = 65
    white_value: int = 155
    auto_center: bool = True
    fast_start: bool = False
    debug_dir: Path | None = None


def is_allowed_window(settings: Settings) -> bool:
    """Fail closed if the requested application is not foreground."""
    if settings.any_window:
        return True
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    hwnd = user32.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, title, len(title))
    return settings.window_contains.casefold() in title.value.casefold()


@contextlib.contextmanager
def one_ms_windows_timer():
    """Improve the granularity of ordinary waits on Windows; always undo."""
    if sys.platform == "win32":
        import ctypes
        mm = ctypes.WinDLL("winmm")
        status = mm.timeBeginPeriod(1)
        try:
            yield
        finally:
            if status == 0:
                mm.timeEndPeriod(1)
    else:
        yield


def precise_wait_until(deadline: float, spin_s: float) -> None:
    """Coarse sleep then bounded micro-spin (not a permanently busy loop)."""
    while True:
        delta = deadline - time.perf_counter()
        if delta <= 0:
            return
        if delta > spin_s + 0.002:
            time.sleep(delta - spin_s - 0.001)
        elif delta > spin_s:
            time.sleep(delta - spin_s)
        else:
            # Short spin: avoids a multi-millisecond Windows sleep overshoot.
            while time.perf_counter() < deadline:
                pass
            return


def get_crop(sct: MSS, monitor_id: int) -> dict[str, int]:
    monitors = sct.monitors
    if not 1 <= monitor_id < len(monitors):
        raise ValueError(f"Monitor must be in 1..{len(monitors)-1}; got {monitor_id}")
    mon = monitors[monitor_id]
    side = round(224 * mon["height"] / 1080)
    return {
        "left": mon["left"] + (mon["width"] - side) // 2,
        "top": mon["top"] + (mon["height"] - side) // 2,
        "width": side,
        "height": side,
    }


def capture_bgr(sct: MSS, region: dict[str, int]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    bgra = np.asarray(sct.grab(region))
    t1 = time.perf_counter()
    if bgra.shape[0] != 224 or bgra.shape[1] != 224:
        bgra = cv2.resize(bgra, (224, 224), interpolation=cv2.INTER_LINEAR)
    # A color conversion, no PIL allocation / channel-wise np.flip.
    frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
    return frame, (t0 + t1) * 0.5


def auto_find_ring(frame: np.ndarray, detector: PolarDetector) -> tuple[int, int, int] | None:
    """Occasional reacquisition, never called inside the high-speed hot path."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=65,
        param1=100, param2=25, minRadius=35, maxRadius=88,
    )
    if circles is None:
        return None
    candidates = circles[0]
    preferred = (detector.width // 2, detector.height // 2 - 15)
    candidates = [tuple(map(int, np.rint(x))) for x in candidates
                  if abs(x[0] - preferred[0]) <= 27 and abs(x[1] - preferred[1]) <= 34]
    if not candidates:
        return None
    return min(candidates, key=lambda c: (c[0] - preferred[0]) ** 2
               + (c[1] - preferred[1]) ** 2 + 0.2 * (c[2] - detector.radius) ** 2)


class PredictiveController:
    """Tracks once, schedules once, waits for disappearance to rearm."""
    def __init__(self, detector: PolarDetector, settings: Settings) -> None:
        self.detector = detector
        self.settings = settings
        self.motion = MotionTracker()
        self.latched = False
        self.last_seen = 0.0
        self.missing_since: float | None = None
        self.fired_at = -1.0
        self.has_disappeared_since: float | None = None
        self.zones: tuple[Zone, ...] = ()
        self.zone_time = 0.0
        self.zone_last_scan = 0.0
        self.last_detection: VisionResult | None = None
        self.samples_seen = 0
        self.fired_zone_starts: list[float] = []

    def update(self, frame: np.ndarray, t_capture: float, now: float):
        # White-sector segmentation is comparatively costly and the sector is
        # static during a check. Update it ~20x/s; red needle is tracked always.
        scan_zones = now - self.zone_last_scan > 0.05 or not self.zones
        detection = self.detector.detect(frame, detect_zones=scan_zones)
        self.last_detection = detection
        if scan_zones:
            self.zone_last_scan = now
            if detection.zones:
                self.zones = detection.zones
                self.zone_time = now
        zone_valid = bool(self.zones) and now - self.zone_time <= 0.18
        needle_valid = detection.needle_deg is not None
        if not needle_valid or not zone_valid:
            if not needle_valid and self.has_disappeared_since is None:
                self.has_disappeared_since = now
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since > 0.09:
                self.motion.reset()
                self.samples_seen = 0
                self.zones = ()
                # Only rearm after actual needle disappearance, not a white
                # sector detection glitch while the same check is still active.
                if (self.has_disappeared_since is not None
                        and now - self.has_disappeared_since >= 0.12
                        and now - self.fired_at >= 0.30):
                    self.latched = False
                    self.fired_zone_starts.clear()
            return None
        self.missing_since = None
        self.has_disappeared_since = None
        self.last_seen = now
        if self.latched:
            return None
        self.samples_seen += 1
        speed = self.motion.update(detection.needle_deg, t_capture)
        estimated_error = self.motion.rms_error
        # Optional early estimate for extremely fast cursors: two observations
        # buy one frame of warning at the cost of higher velocity uncertainty.
        if (speed is None and self.settings.fast_start and len(self.motion.samples) == 2
                and detection.needle_confidence >= 14):
            (t0, a0), (t1, a1) = self.motion.samples
            provisional = (a1 - a0) / max(t1 - t0, 1e-6)
            if 1200 <= abs(provisional) <= 3000:
                speed = provisional
                estimated_error = 2.5
        if speed is None or estimated_error > 3.0:
            return None
        # Permit separate hits for dual-sector wiggle checks, but never send a
        # second press for the same sector, even if segmentation shifts a few
        # degrees between frames.
        available_zones = tuple(z for z in self.zones if not any(
            abs(signed_delta(z.start, hit_start)) < 14
            for hit_start in self.fired_zone_starts
        ))
        if not available_zones:
            return None
        return predict_aim(
            angle=detection.needle_deg,
            speed=speed,
            captured_at=t_capture,
            now=now,
            zones=available_zones,
            entry_offset_deg=self.settings.entry_offset_deg,
            latency_ms=self.settings.latency_ms,
            motion_rms_deg=estimated_error,
        )

    def mark_fired(self, now: float, zone: Zone | None = None) -> None:
        self.fired_at = now
        if zone is not None:
            self.fired_zone_starts.append(zone.start)
        # With two simultaneous sectors, keep tracking until each has been
        # targeted once. Single-sector checks remain single-shot.
        self.latched = len(self.zones) < 2 or len(self.fired_zone_starts) >= len(self.zones)


def draw_debug(frame: np.ndarray, detection: VisionResult | None, zones: tuple[Zone, ...],
               note: str) -> np.ndarray:
    out = frame.copy()
    if detection is None:
        return out
    cx, cy = detection.center
    r = detection.radius
    cv2.circle(out, (cx, cy), r, (125, 125, 125), 1)
    for z in zones:
        aa = np.deg2rad(np.arange(z.start, z.start + z.width + 1, 0.75))
        xx = cx + np.sin(aa) * r
        yy = cy - np.cos(aa) * r
        pts = np.stack([xx, yy], axis=1).astype(np.int32)
        cv2.polylines(out, [pts], False, (0, 230, 0), 2)
    if detection.needle_deg is not None:
        a = np.deg2rad(detection.needle_deg)
        x = int(cx + np.sin(a) * r * 1.2)
        y = int(cy - np.cos(a) * r * 1.2)
        cv2.line(out, (cx, cy), (x, y), (255, 255, 0), 2)
    cv2.putText(out, note[:37], (5, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
    return out


class HotkeyState:
    """One toggle per physical press; F9 always wins over F8."""
    def __init__(self) -> None:
        self.enabled = threading.Event()
        self.enabled.set()
        self.quitting = threading.Event()
        self.f8_down = False

    def update(self, f8_down: bool, f9_down: bool = False) -> None:
        if f9_down:
            self.quitting.set()
            self.enabled.clear()
            return
        if self.quitting.is_set():
            return
        if f8_down and not self.f8_down:
            if self.enabled.is_set():
                self.enabled.clear()
                print("PAUSED - F8 resumes, F9 exits", flush=True)
            else:
                self.enabled.set()
                print("RESUMED - F8 pauses, F9 exits", flush=True)
        self.f8_down = f8_down

    def active(self) -> bool:
        return self.enabled.is_set() and not self.quitting.is_set()


def windows_hotkey_poll(state: HotkeyState):
    """Use native Windows key state rather than repeated pynput keydown events."""
    import ctypes
    from ctypes import wintypes

    get_key = ctypes.WinDLL("user32", use_last_error=True).GetAsyncKeyState
    get_key.argtypes = (ctypes.c_int,)
    get_key.restype = wintypes.SHORT

    def poll() -> None:
        state.update(bool(get_key(0x77) & 0x8000),
                     bool(get_key(0x78) & 0x8000))
    return poll


def run(settings: Settings) -> None:
    if sys.platform != "win32" and settings.live:
        raise RuntimeError("Live keyboard injection is restricted to Windows; use --dry-run elsewhere")
    if not 0 <= settings.latency_ms <= 100:
        raise ValueError("latency_ms must be in 0..100")
    if settings.debug_dir is not None:
        settings.debug_dir.mkdir(parents=True, exist_ok=True)
    if settings.live and SPACE is None:
        raise RuntimeError("Keyboard backend not available")

    detector = PolarDetector(center_x=settings.center_x,
                             center_y=settings.center_y,
                             radius=settings.radius,
                             white_value=settings.white_value)
    controller = PredictiveController(detector, settings)
    hotkeys = HotkeyState()
    quitting, enabled = hotkeys.quitting, hotkeys.enabled
    listener = None
    if sys.platform == "win32":
        poll_hotkeys = windows_hotkey_poll(hotkeys)
    else:
        def poll_hotkeys():
            pass

        def on_key(key):
            if key == keyboard.Key.f8:
                hotkeys.update(True)
            elif key == keyboard.Key.f9:
                hotkeys.update(False, True)
                return False
            return None

        def on_release(key):
            if key == keyboard.Key.f8:
                hotkeys.update(False)

        listener = keyboard.Listener(on_press=on_key, on_release=on_release)
        listener.start()
    last_report = time.perf_counter()
    last_geometry_check = 0.0
    last_foreground_check = 0.0
    foreground_ok = False
    frames = 0
    successes = 0
    last_frame: np.ndarray | None = None
    try:
        with one_ms_windows_timer(), MSS() as sct:
            region = get_crop(sct, settings.monitor)
            print(f"Screen ROI: {region} | monitor={settings.monitor}")
            print(f"Mode: {'LIVE' if settings.live else 'DRY RUN'} | F8 pause/resume | F9 quit")
            print("For proper great-hit calibration, tune --latency-ms and --entry-offset-deg.")
            while not quitting.is_set():
                poll_hotkeys()
                if quitting.is_set():
                    break
                if not hotkeys.active():
                    # Pause all frame capture and vision processing, not only input.
                    controller.motion.reset()
                    controller.samples_seen = 0
                    controller.zones = ()
                    controller.zone_time = 0.0
                    controller.zone_last_scan = 0.0
                    controller.last_detection = None
                    controller.missing_since = None
                    controller.has_disappeared_since = None
                    frames = 0
                    last_report = time.perf_counter()
                    quitting.wait(0.01)
                    continue
                frame, captured_at = capture_bgr(sct, region)
                poll_hotkeys()
                if not hotkeys.active():
                    continue
                last_frame = frame
                now = time.perf_counter()
                frames += 1
                if now - last_foreground_check > 0.20:
                    foreground_ok = is_allowed_window(settings)
                    last_foreground_check = now

                if not controller.latched and settings.auto_center and now - last_geometry_check > 0.5:
                    last_geometry_check = now
                    if not controller.motion.samples:
                        geometry = auto_find_ring(frame, detector)
                        if geometry is not None:
                            detector.update_geometry(*geometry)

                if enabled.is_set():
                    aim = controller.update(frame, captured_at, now)
                    if aim is not None and aim.deadline <= now + 0.0030:
                        # If the game is unfocused, do not inject into other apps.
                        if not settings.live or (foreground_ok and is_allowed_window(settings)):
                            precise_wait_until(aim.deadline, settings.spin_ms / 1000)
                            # Cancel pending input if paused/stopped during the wait.
                            poll_hotkeys()
                            if not hotkeys.active():
                                continue
                            if settings.live and not is_allowed_window(settings):
                                continue
                            dispatched = time.perf_counter()
                            if settings.live:
                                try:
                                    PressKey(SPACE)
                                finally:
                                    # Always release, including after keyboard errors.
                                    precise_wait_until(dispatched + settings.hold_ms / 1000,
                                                       settings.spin_ms / 1000)
                                    ReleaseKey(SPACE)
                            controller.mark_fired(dispatched, aim.zone)
                            successes += 1
                            lateness = (dispatched - aim.deadline) * 1000
                            print(f"{'HIT' if settings.live else 'WOULD HIT'} "
                                  f"#{successes}: speed={aim.speed_deg_s:.0f}deg/s "
                                  f"late={lateness:+.2f}ms angle={aim.target_angle:.1f}deg "
                                  f"rms={aim.nominal_error_deg:.2f}deg")
                            if settings.debug_dir is not None:
                                filename = settings.debug_dir / f"shot_{successes:05d}.png"
                                cv2.imwrite(str(filename), draw_debug(frame,
                                    controller.last_detection, controller.zones, f"{lateness:+.1f}ms"))
                else:
                    controller.motion.reset()
                    controller.samples_seen = 0

                if now - last_report >= 1.0:
                    elapsed = now - last_report
                    needle = controller.last_detection
                    zone_ct = len(controller.zones)
                    print(f"fps={frames/elapsed:.0f} zones={zone_ct} "
                          f"needle={'yes' if needle and needle.needle_deg is not None else 'no'} "
                          f"speed={controller.motion.speed or 0:.0f}deg/s "
                          f"{'ARMED' if enabled.is_set() else 'PAUSED'} "
                          f"window={'ok' if foreground_ok else 'blocked'}")
                    last_report = now
                    frames = 0
    except KeyboardInterrupt:
        print("Stopping")
    finally:
        quitting.set()
        if listener is not None:
            listener.stop()
            listener.join(timeout=0.5)
        print("Macro stopped.", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predictive DBD skill-check macro, GPLv3")
    parser.add_argument("--monitor", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Enable actual key input")
    mode.add_argument("--dry-run", action="store_true", help="No key input (default)")
    parser.add_argument("--latency-ms", type=float, default=10.0)
    parser.add_argument("--entry-offset-deg", type=float, default=5.0)
    parser.add_argument("--hold-ms", type=float, default=3.0)
    parser.add_argument("--spin-ms", type=float, default=1.3)
    parser.add_argument("--center-x", type=int)
    parser.add_argument("--center-y", type=int)
    parser.add_argument("--radius", type=int, default=65)
    parser.add_argument("--white-value", type=int, default=155)
    parser.add_argument("--no-auto-center", action="store_true")
    parser.add_argument("--fast-start", action="store_true",
                        help="Allow two-frame provisional speed estimate above 1200deg/s")
    parser.add_argument("--window-contains", default="Dead by Daylight")
    parser.add_argument("--any-window", action="store_true",
                        help="Test in a simulator or custom test window")
    parser.add_argument("--debug-dir", type=Path, help="Save annotated image at each shot")
    args = parser.parse_args(argv)
    settings = Settings(
        monitor=args.monitor, live=args.live, any_window=args.any_window,
        window_contains=args.window_contains, latency_ms=args.latency_ms,
        entry_offset_deg=args.entry_offset_deg, hold_ms=args.hold_ms,
        spin_ms=args.spin_ms, center_x=args.center_x, center_y=args.center_y,
        radius=args.radius, white_value=args.white_value,
        auto_center=not args.no_auto_center, fast_start=args.fast_start,
        debug_dir=args.debug_dir,
    )
    run(settings)


if __name__ == "__main__":
    main()
