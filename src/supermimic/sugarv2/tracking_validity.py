"""Per-lane numerical validity and native MuJoCo discontinuity detection."""

import torch


def finite_rows(*values):
    return torch.stack([value.flatten(1).isfinite().all(-1) for value in values]).all(0)


def valid_state(state, qpos, qvel):
    # Both packed root and tool orientations must be unit quaternions.
    orientations = torch.stack((state[:, 3:7], state[:, 72:76]), dim=1)
    unit = (orientations.square().sum(-1) - 1).abs().amax(-1) < 1e-3
    return finite_rows(state, qpos, qvel) & unit


class PhysicsMonitor:
    """MJBatch preserves per-simulation warning counters and integration time."""

    def __init__(self, lane):
        self.warnings = torch.from_numpy(lane.backend._pool.bind("warning"))
        self.time = torch.from_numpy(lane.backend._time_view)
        self.integration = torch.from_numpy(lane.backend._pool.bind("state"))
        self.dt = lane.model.opt.timestep * lane.decimation

    def before(self):
        return self.time.clone(), self.warnings.clone()

    def after(self, before):
        time, warnings = before
        # mjWarningStat stores lastinfo followed by the cumulative number.
        # MuJoCo may clear the counters on automatic reset, so detect both a
        # changed bad warning counter and a discontinuous integration clock.
        warning = (self.warnings[:, 3:, 1] != warnings[:, 3:, 1]).any(-1)
        reset = ~torch.isclose(self.time, time + self.dt, rtol=0., atol=1e-3)
        return warning, reset
