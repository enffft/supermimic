"""Fixed-capacity CPU rings for verified single-ball physics states."""

import torch

POOL_PHASES = ("approached", "grasped", "lifted", "transport", "at_opening")
TRACKING_POOL_PHASES = ("locomotion", "manipulation")


class BallStatePool:
    def __init__(self, capacity=512, phases=POOL_PHASES):
        if capacity < 1:
            raise ValueError("PSPI capacity must be positive")
        self.capacity = capacity
        self.phases = phases
        self.sizes = torch.zeros(len(phases), dtype=torch.long)
        self.cursors = torch.zeros_like(self.sizes)
        self.storage = {}

    def __len__(self):
        return int(self.sizes.sum())

    def add(self, fields, phase, eligible, *, training, assisted):
        if assisted or not training:
            raise ValueError("PSPI accepts only unassisted training physics")
        if not eligible.any():
            return
        if not self.storage:
            self.storage = {
                name: tensor.new_empty((len(self.phases), self.capacity, *tensor.shape[1:]))
                for name, tensor in fields.items()
            }
        for stage in range(len(self.phases)):
            rows = (eligible & (phase == stage)).nonzero(as_tuple=True)[0][-self.capacity :]
            slots = (self.cursors[stage] + torch.arange(len(rows))) % self.capacity
            for name, storage in self.storage.items():
                storage[stage, slots] = fields[name][rows]
            self.cursors[stage] = (self.cursors[stage] + len(rows)) % self.capacity
            self.sizes[stage] = min(self.capacity, int(self.sizes[stage]) + len(rows))

    def sample(self, count, rng):
        active = (self.sizes > 0).nonzero(as_tuple=True)[0]
        if not len(active):
            raise ValueError("Cannot sample an empty PSPI pool")
        stages = active[torch.randint(len(active), (count,), generator=rng)]
        slots = (torch.rand(count, generator=rng) * self.sizes[stages]).long()
        return {name: storage[stages, slots] for name, storage in self.storage.items()}
