"""Forward state collection and control-step allocation for Mani."""

import math

import numpy as np
import torch

NODES = ("standing", "approach", "adjust", "single", "dual", "stable")
OUTCOMES = (
    "episodes",
    "success",
    "advance",
    "first",
    "dual",
    "stable2",
    "stable5",
    "collision",
    "head",
    "calf",
    "fall",
    "timeout",
    "peak_seconds",
    "precise5",
)
SNAPSHOT = {
    "state": (37,),
    "history": (5, 42),
    "target": (12,),
    "force": (2, 4, 3),
    "goal": (),
    "node": (),
    "level": (),
    "update": (),
}


class PSPI:
    def __init__(self, levels, worlds, cfg, device, generator, fixed_level, fixed_node):
        self.cfg = cfg
        self.device = device
        self.generator = generator
        self.worlds = worlds
        self.levels = levels
        self.groups = len(NODES) * levels
        self.fixed_level = fixed_level
        self.fixed_node = fixed_node
        self.frontier = 0
        self.streak = 0
        self.capacity = cfg["capacity_per_node"]
        self.count = torch.zeros(self.groups, device=device, dtype=torch.long)
        self.pool = {
            name: torch.zeros(
                (self.groups, self.capacity, *shape),
                device=device,
                dtype=torch.long if not shape else torch.float32,
            )
            for name, shape in SNAPSHOT.items()
        }
        self.proposed = torch.zeros(worlds, device=device, dtype=torch.long)
        self.steps = torch.zeros(self.groups, device=device, dtype=torch.long)
        self.resets = torch.zeros_like(self.count)
        self.first_visit = torch.full_like(self.count, -1)
        self.window = torch.zeros((self.groups, len(OUTCOMES)), device=device)
        self.totals = torch.zeros_like(self.window)
        self.recent = np.zeros((self.groups, 2))
        self.promotion = np.zeros(2)
        self.order = torch.randperm(worlds, generator=generator, device=device)
        self.assign()

    def capture(self, level, node, valid, snapshot, update):
        # Limit duplication from a single time slice. The ring also bounds memory.
        groups = level * len(NODES) + node
        for group in groups[valid].unique().tolist():
            rows = (valid & (groups == group)).nonzero().flatten()
            n = min(len(rows), 4, self.capacity)
            rows = rows[torch.randperm(len(rows), device=self.device, generator=self.generator)[:n]]
            slots = (self.count[group] + torch.arange(n, device=self.device)) % self.capacity
            self.count[group] += n
            if self.first_visit[group] < 0:
                self.first_visit[group] = update
            for name, value in snapshot.items():
                self.pool[name][group, slots] = value[rows]
            self.pool["update"][group, slots] = update

    def assign(self):
        if self.fixed_level is not None:
            self.proposed.fill_(self.fixed_level * len(NODES) + self.fixed_node)
            return
        count = self.count.cpu().numpy()
        recent = self.recent
        mastered = round(self.worlds * self.cfg["mastered_fraction"]) if self.frontier else 0
        budgets = [
            mastered // self.frontier + int(i < mastered % self.frontier)
            for i in range(self.frontier)
        ]
        budgets.append(self.worlds - mastered)
        groups = []
        for level, budget in enumerate(budgets):
            standing = level * len(NODES)
            options = [
                standing + i
                for i in range(1, len(NODES))
                if count[standing + i] >= self.cfg["min_snapshots"]
            ]
            extra = min(
                budget - math.ceil(budget * self.cfg["minimum_standing_fraction"]),
                len(options) * math.ceil(budget * 0.25),
            )
            groups += [standing] * (budget - extra if options else budget)
            if not options or extra == 0:
                continue
            allocation = np.zeros(len(options), dtype=int)
            # Difficulty matters once there is evidence of onward progress. Stalled nodes retain a base weight.
            weights = 0.12 + (1 - recent[options, 0]) * np.sqrt(recent[options, 1])
            cap = math.ceil(budget * 0.25)
            for _ in range(extra):
                priority = weights / (allocation + 1)
                priority[allocation >= cap] = -1
                allocation[priority.argmax()] += 1
            for group, size in zip(options, allocation, strict=True):
                groups += [group] * size
        self.proposed[self.order] = torch.tensor(groups, device=self.device)

    def process(self, update):
        window = self.window.cpu().numpy().copy()
        self.window.zero_()
        self.totals += torch.as_tensor(window, device=self.device)
        nonempty = window[:, 0] > 0
        self.recent[nonempty] = (
            0.9 * self.recent[nonempty] + 0.1 * window[nonempty, 1:3] / window[nonempty, :1]
        )
        if self.fixed_level is None and self.frontier < self.levels - 1:
            self.promotion += window[self.frontier * len(NODES), :2]
            if self.promotion[0] >= self.cfg["promotion_episodes"]:
                rate = self.promotion[1] / self.promotion[0]
                self.streak = self.streak + 1 if rate >= self.cfg["promotion_success"] else 0
                self.promotion[:] = 0
                if self.streak >= self.cfg["promotion_windows"]:
                    self.frontier += 1
                    self.streak = 0
                    self.assign()
        if update % self.cfg["allocation_interval"] == 0 and self.fixed_level is None:
            self.assign()
        return window

    def state_dict(self):
        names = ("count", "pool", "steps", "resets", "first_visit", "totals", "order", "proposed")
        # Compact primitive-only checkpoint compatible with weights_only loading.
        return {name: getattr(self, name) for name in names} | {
            "frontier": self.frontier,
            "streak": self.streak,
            "recent": self.recent.tolist(),
            "promotion": self.promotion.tolist(),
        }

    def load(self, state, *, pool_only=False):
        self.pool = {key: value.to(self.device) for key, value in state["pool"].items()}
        self.count.copy_(state["count"])
        if not pool_only:
            for name in ("steps", "resets", "first_visit", "totals", "order", "proposed"):
                getattr(self, name).copy_(state[name])
            self.frontier = state["frontier"]
            self.streak = state["streak"]
            self.recent[:] = state["recent"]
            self.promotion[:] = state["promotion"]
