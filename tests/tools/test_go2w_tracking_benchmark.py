import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/go2w_reference"))

from analyze_tracking import dynamic_metrics, fields_to_slices, sustained, wilson, window_average
from tracking_cases import Condition, flat_cases, terrain_cases, time_budget

CONFIG = json.loads((ROOT / "docs/experiments/go2w_precision_benchmark/experiment_config.json").read_text())


def test_flat_full_grids_are_unique():
    cases = list(flat_cases(CONFIG))
    assert len(cases) == len({c.name for c in cases})
    assert sum(c.family == "single" for c in cases) == 261
    assert sum(c.family == "coupled" for c in cases) == 192
    assert sum(c.family == "dynamic" for c in cases) == 47


def test_stair_times_cover_low_speed_and_yaw_baselines():
    cases = list(terrain_cases(CONFIG, "stairs"))
    assert len(cases) == 108
    slow = next(c for c in cases if c.name == "up_5_0.05")
    fast = next(c for c in cases if c.name == "up_5_0.8")
    np.testing.assert_allclose(time_budget(slow, np.array([0.0, .1, -.1]), CONFIG), [117., 113., 121.])
    assert time_budget(fast, np.array([0.0]), CONFIG).item() == 15.
    assert sum(c.family == "yaw" for c in terrain_cases(CONFIG, "robust")) == 160


def test_signed_bias_and_fractional_window():
    errors = np.arange(13., dtype=float)[:, None]
    result = window_average(errors, 0.02, 0.25)
    assert result.shape == (1, 1)
    np.testing.assert_allclose(result[0], [(sum(range(12)) + 12*.5) / 12.5])
    assert sustained(np.array([False, True, True, False]), 2) == 1
    assert sustained(np.zeros(9, dtype=bool), 2) is None
    assert wilson(0, 20)[0] == 0 and wilson(20, 20)[1] == 1


def test_dynamic_censor_and_frequency_fit():
    s = fields_to_slices({"command": 3, "velocity_body": 3, "base_position": 3})
    case = Condition("step", "dynamic", seconds=10, profile="steps", phases=((0, 0, 0), (.3, 0, 0)))
    trace = np.zeros((500, 9))
    events = dynamic_metrics({"condition": "step", "seed": 0}, vars(case), trace, s, .02, CONFIG)
    assert not events[0]["reached_10pct"] and np.isnan(events[0]["response_latency_s"])
    sine = Condition("sine", "dynamic", seconds=20, command=(.25, 0, 0), profile="sine", sine_hz=.25)
    time = np.arange(1000)*.02
    trace = np.zeros((len(time), 9))
    trace[:, s["command"]] = sine.schedule(time)
    trace[:, 3] = .125*np.sin(2*np.pi*.25*time - np.pi/6)
    event, = dynamic_metrics({"condition": "sine", "seed": 0}, vars(sine), trace, s, .02, CONFIG)
    np.testing.assert_allclose([event["amplitude_ratio"], event["phase_lag_deg"]], [.5, 30.])
