"""Time-major replay ring with independent held-out simulator worlds."""

import torch


class Replay:
    def __init__(self, capacity, worlds, device):
        if capacity < 2 or worlds < 2:
            raise ValueError("Replay requires at least two steps and worlds")
        self.capacity, self.count, self.index = capacity, 0, 0
        self.data = {}
        self.device = device
        ids = torch.arange(worlds, device=device)
        self.worlds = (ids[ids % 8 != 0], ids[ids % 8 == 0])

    @property
    def bytes(self):
        return sum(field.numel() * field.element_size() for field in self.data.values())

    @torch.no_grad()
    def append(self, transition):
        if not self.data:
            self.data = {
                key: value.new_empty((self.capacity, *value.shape))
                for key, value in transition.items()
            }
        for key, value in transition.items():
            self.data[key][self.index].copy_(value)
        self.index = (self.index + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)

    def sample(self, batch, horizon, *, validation=False, stratify=True):
        if not 1 <= horizon <= self.count:
            raise ValueError("Sample horizon must fit in available replay")
        worlds = self.worlds[validation]
        n = batch * (8 if stratify and not validation else 1)
        time = torch.randint(self.count - horizon + 1, (n,), device=self.device)
        time = (time + self.index - self.count) % self.capacity
        env = worlds[torch.randint(worlds.numel(), (n,), device=self.device)]
        d = self.data
        T = torch.arange(horizon, device=self.device)

        def indices(t, e):
            return (t[:, None] + T) % self.capacity, e[:, None]

        if stratify and not validation:
            ix = indices(time, env)
            consistent = d["episode"][ix] == d["episode"][time, env, None]
            mani = d["context"][time, env] > 0
            has_support = d["found"][ix][:, :, 1].any(-1)
            press = d["press"][ix]
            rich = ((has_support | press) & consistent).any(1)
            has_press = (press & consistent).any(1)
            stratum = mani.long() * (1 + rich.long())
            weights = (torch.arange(3, device=self.device)[:, None] == stratum).float()
            # A small fallback retains useful windows when a stratum is absent.
            weights = (weights + 0.015) * (1 + has_press)
            draws = torch.multinomial(weights, (batch + 2) // 3, replacement=False)
            idx = draws.T.reshape(-1)[:batch]
            time, env = time[idx], env[idx]

        ix = indices(time, env)
        result = {name: value[ix] for name, value in d.items()}
        done = result["terminated"] | result["truncated"]
        prev_done = torch.cat((torch.zeros_like(done[:, :1]), done[:, :-1]), 1)
        same = (result["episode"] == result["episode"][:, :1]) & (
            result["context"] == result["context"][:, :1]
        )
        result["mask"] = (same & ~prev_done).long().cumprod(1).bool()
        return result
