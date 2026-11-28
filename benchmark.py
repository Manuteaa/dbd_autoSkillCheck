"""Pure synthetic motion/scheduling benchmark, independent of the game.

Shows prediction error, NOT live gameplay accuracy. Run from repository root:
    python benchmark.py
"""
from __future__ import annotations

from collections import deque
import math
import random

from dbd.inference.predictive_geometry import MotionTracker, Zone, predict_aim


def run_benchmark(trials: int = 1000, seed: int = 1241) -> None:
    rng = random.Random(seed)
    print('Synthetic speed test: 240Hz observations, angular noise ±0.4deg, actual latency 10ms')
    print('Simulated scheduling ONLY; does not validate CV or real Windows dispatch.')
    print('speed(deg/s)  predicted <3deg  median_error_deg  p95_error_deg  no_prediction')
    for speed in (450, 900, 1400, 1800, 2400):
        errors: list[float] = []
        misses = 0
        for _ in range(trials):
            t0 = 100.0
            target_start = rng.uniform(260, 315)
            zone = Zone(target_start, 28, 8)
            initial = target_start - rng.uniform(26, 55)
            tracker = MotionTracker()
            best = None
            for i in range(8):
                t = t0 + i / 240
                actual = (initial + speed * (t - t0)) % 360
                measured = (actual + rng.uniform(-0.4, .4)) % 360
                v = tracker.update(measured, t)
                if v is not None:
                    aim = predict_aim(angle=measured, speed=v, captured_at=t,
                                      now=t, zones=(zone,), entry_offset_deg=5,
                                      latency_ms=10, max_horizon_ms=500)
                    if aim is not None:
                        best = aim
                        if aim.deadline - t <= 0.006:
                            break
            if best is None:
                misses += 1
                continue
            # Simulate perfect dispatcher, then 10ms to reach game. (Idealized)
            actual_at_processing = initial + speed * (best.deadline + .010 - t0)
            target = target_start + 5
            error = (actual_at_processing - target + 180) % 360 - 180
            errors.append(abs(error))
        errors.sort()
        if errors:
            median = errors[len(errors)//2]
            p95 = errors[math.floor(len(errors)*.95)]
            good = sum(x <= 3 for x in errors)/trials
            print(f'{speed:>12}  {good*100:>13.1f}%  {median:>16.2f}  {p95:>13.2f}  {misses:>13}')
        else:
            print(f'{speed:>12}  {0:>13.1f}%  {0:>16.2f}  {0:>13.2f}  {misses:>13}')


if __name__ == '__main__':
    run_benchmark()
