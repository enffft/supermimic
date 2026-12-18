"""Time-major CPU replay for continuous transitions and reconstructed histories."""

import torch

from supermimic.sugarv2.command_latent import HISTORY_FRAMES, OBSERVATION_DIM, physical_observation


class TrackingReplay:
    def __init__(self, frames, lanes, center, scale, floor):
        self.frames, self.lanes = frames, lanes
        self.center, self.scale, self.floor = center, scale, floor
        self.data = {}
        self.clock = 0
        self.depth = torch.zeros(lanes, dtype=torch.int16)

    @property
    def size(self):
        return min(self.clock, self.frames)

    @property
    def bytes(self):
        return sum(x.numel() * x.element_size() for x in self.data.values())

    def add(self, row):
        values = dict(row)
        valid = row.get("physics_valid", torch.ones_like(row["done"]))
        values["physics_valid"] = valid
        values["event_valid"] = row.get("event_valid", valid)
        values["motor"] = self.center + self.scale * row["motor"]
        values["previous"] = self.center + self.scale * row["previous"]
        values["history_depth"] = (self.depth + 1).clamp_max(HISTORY_FRAMES).masked_fill(~valid, 0)
        if not self.data:
            self.data = {
                key: value.new_zeros((self.frames, *value.shape)) for key, value in values.items()
            }
        slot = self.clock % self.frames
        for key, value in values.items():
            self.data[key][slot].copy_(value)
        self.depth = values["history_depth"].masked_fill(row["done"] | row["timeout"] | ~valid, 0)
        self.clock += 1

    def normalize_motor(self, value):
        return ((value - self.center) / self.scale).clamp(-1.0, 1.0)

    def sample_world_model(self, count, horizon, rng, *, indices=False):
        if self.size < horizon:
            raise ValueError("Replay does not yet contain a complete chronological window")
        time = torch.randint(
            self.clock - self.size, self.clock - horizon + 1, (count,), generator=rng
        )
        lane = torch.randint(self.lanes, (count,), generator=rng)
        index = (time[:, None] + torch.arange(horizon)) % self.frames, lane[:, None]
        keys = (
            "state",
            "next",
            "motor",
            "previous",
            "contacts",
            "next_contacts",
            "connected",
            "done",
            "timeout",
            "switch",
            "physics_valid",
            "event_valid",
        )
        batch = {key: self.data[key][index] for key in keys}
        physical = batch.pop("physics_valid")
        event = batch.pop("event_valid")
        boundary = batch.pop("done") | batch.pop("timeout") | batch.pop("switch") | ~physical
        # Include the transition that produced the event and the outgoing ball.
        prefix = (
            torch.cat((torch.ones_like(boundary[:, :1]), ~boundary[:, :-1]), 1).cumprod(1).bool()
        )
        batch["valid"] = prefix & physical
        batch["event_valid"] = prefix & event
        batch["motor"] = self.normalize_motor(batch["motor"])
        batch["previous"] = self.normalize_motor(batch["previous"])
        return (batch, torch.stack((time, lane), -1)) if indices else batch

    def actor_candidates(self):
        if self.size < HISTORY_FRAMES:
            return torch.empty(0, 2, dtype=torch.long)
        oldest = self.clock - self.size + HISTORY_FRAMES - 1
        time = torch.arange(oldest, self.clock)
        good = self.data["history_depth"][time % self.frames] == HISTORY_FRAMES
        indices = good.nonzero()
        indices[:, 0] += oldest
        return indices

    def sample_actor(self, count, candidates, rng, *, indices=False):
        pair = candidates[torch.randint(len(candidates), (count,), generator=rng)]
        time, lane = pair.unbind(-1)
        index = time % self.frames, lane
        keys = ("state", "previous", "contacts", "clip", "frame", "gate", "cleared", "touched")
        seed = {key: self.data[key][index] for key in keys}
        seed["previous"] = self.normalize_motor(seed["previous"])
        history = (time[:, None] + torch.arange(1 - HISTORY_FRAMES, 1)) % self.frames, lane[:, None]
        states = self.data["state"][history].flatten(0, 1)
        previous = self.normalize_motor(self.data["previous"][history]).flatten(0, 1)
        seed["history"] = physical_observation(states, previous, self.floor).reshape(
            count, HISTORY_FRAMES, OBSERVATION_DIM
        )
        return (seed, pair) if indices else seed

    def state_dict(self):
        return {
            "clock": self.clock,
            "depth": self.depth,
            "data": {name: value[: self.size] for name, value in self.data.items()},
        }

    def load_state_dict(self, saved):
        self.clock = saved["clock"]
        self.depth = saved["depth"].clone()
        self.data = {
            name: value.new_zeros((self.frames, *value.shape[1:]))
            for name, value in saved["data"].items()
        }
        for name, value in saved["data"].items():
            self.data[name][: self.size].copy_(value)
