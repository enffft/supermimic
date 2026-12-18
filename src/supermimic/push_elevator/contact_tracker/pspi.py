"""Forward state collection and allocation by slope and physical progress."""

import math

import numpy as np
import torch

OUTCOMES = (
    "episodes",
    "success",
    "advance",
    "first",
    "dual",
    "stable1",
    "stable2",
    "stable3",
    "stable5",
    "collision",
    "head",
    "calf",
    "fall",
    "timeout",
    "peak_seconds",
    "precise5",
    "final_active",
    "physical_progress",
    "final_foot_error_m",
    "final_FL_error_m",
    "final_FR_error_m",
    "final_RL_error_m",
    "final_RR_error_m",
    "terminal_stable",
    "safe_stable3",
    "safe_stable5",
    "safe_precise5",
)
SNAPSHOT = {
    "state": (37,),
    "history": (5, 46),
    "target": (12,),
    "force": (2, 4, 3),
    "goal": (),
    "node": (),
    "active_index": (),
    "reached_index": (),
    "level": (),
    "update": (),
}


def episode_rates(totals, *, final_course):
    count = max(totals["episodes"], 1)
    rates = {
        f"{name}_rate": totals[name] / count
        for name in (
            "safe_stable3",
            "safe_stable5",
            "terminal_stable",
            "precise5",
            "safe_precise5",
            "collision",
            "fall",
        )
    }
    rates["ever_stable3_rate"] = totals["stable3"] / count
    rates["ever_stable5_rate"] = totals["stable5"] / count
    rates["correct_contact_rate"] = totals["dual"] / count
    rates["success_rate"] = rates["safe_stable5_rate" if final_course else "safe_stable3_rate"]
    return rates


class PSPI:
    def __init__(self, ground_counts, worlds, cfg, device, generator, fixed_level, fixed_node):
        self.cfg = cfg
        self.device = device
        self.generator = generator
        self.worlds = worlds
        self.ground_counts = ground_counts
        self.counts_by_level = torch.tensor(ground_counts, device=device)
        self.nodes = (
            "standing",
            *(f"ground_{i + 1}" for i in range(max(ground_counts))),
            "near_wall",
            "single",
            "dual",
            "stable",
        )
        self.levels = len(ground_counts)
        self.groups = len(self.nodes) * self.levels
        self.fixed_level = fixed_level
        self.fixed_node = fixed_node
        self.frontier = 0
        self.evaluation = {}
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
        self.order = torch.randperm(worlds, generator=generator, device=device)
        self.assign()

    def validate_entries(self, groups, snapshot):
        level, node = groups // len(self.nodes), groups % len(self.nodes)
        counts = self.counts_by_level[level]
        active, reached = snapshot["active_index"], snapshot["reached_index"]
        wall = node > max(self.ground_counts)
        valid = (
            (snapshot["level"] == level)
            & (snapshot["node"] == node)
            & (reached >= -1)
            & (reached < counts)
            & torch.where(
                wall,
                active == counts,
                (node > 0)
                & (node <= counts)
                & (active >= 0)
                & (active < counts)
                & (reached + 1 >= node),
            )
        )
        if not valid.all():
            raise RuntimeError(
                "PSPI snapshot slope, node, or contact command disagrees with its pool"
            )

    def capture(self, level, node, valid, snapshot, update):
        # Limit duplication from a single time slice. The ring also bounds memory.
        groups = level * len(self.nodes) + node
        captured = torch.zeros_like(valid)
        for group in groups[valid].unique().tolist():
            rows = (valid & (groups == group)).nonzero().flatten()
            n = min(len(rows), 4, self.capacity)
            rows = rows[torch.randperm(len(rows), device=self.device, generator=self.generator)[:n]]
            slots = (self.count[group] + torch.arange(n, device=self.device)) % self.capacity
            self.validate_entries(
                groups[rows],
                {
                    key: snapshot[key][rows]
                    for key in ("level", "node", "active_index", "reached_index")
                },
            )
            self.count[group] += n
            if self.first_visit[group] < 0:
                self.first_visit[group] = update
            for name, value in snapshot.items():
                self.pool[name][group, slots] = value[rows]
            self.pool["update"][group, slots] = update
            captured[rows] = True
        return captured

    def assign(self):
        if self.fixed_level is not None:
            node = self.nodes.index(self.fixed_node)
            if self.ground_counts[self.fixed_level] < node <= max(self.ground_counts):
                raise ValueError("Requested ground node does not exist at this slope")
            self.proposed.fill_(self.fixed_level * len(self.nodes) + node)
            return
        count = self.count.cpu().numpy()
        recent = self.recent
        history = round(self.worlds * self.cfg["history_fraction"]) if self.frontier else 0
        preview = (
            round(self.worlds * self.cfg["preview_fraction"])
            if self.frontier < self.levels - 1
            else 0
        )
        budgets = [
            history // self.frontier + int(i < history % self.frontier)
            for i in range(self.frontier)
        ]
        budgets.append(self.worlds - history - preview)
        if preview:
            budgets.append(preview)
        groups = []
        for level, budget in enumerate(budgets):
            standing = level * len(self.nodes)
            options = [
                standing + i
                for i in range(1, len(self.nodes))
                if count[standing + i] >= self.cfg["min_snapshots"]
            ]
            cap = math.ceil(budget * self.cfg["node_cap_fraction"])
            extra = min(
                budget - math.ceil(budget * self.cfg["minimum_standing_fraction"]),
                len(options) * cap,
            )
            groups += [standing] * (budget - extra)
            if not extra:
                continue
            allocation = np.zeros(len(options), dtype=int)
            weights = 0.12 + 1 - recent[options, 1]
            uniform = min(extra, round(budget * self.cfg["uniform_fraction"]))
            for i in range(extra):
                priority = (1 if i < uniform else weights) / (allocation + 1)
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
        if update % self.cfg["allocation_interval"] == 0 and self.fixed_level is None:
            self.assign()
        return window

    def promote(self, successes, episodes, *, threshold, minimum_episodes):
        rate = successes / max(episodes, 1)
        if (
            self.fixed_level is None
            and self.frontier < self.levels - 1
            and episodes >= minimum_episodes
            and rate >= threshold
        ):
            self.frontier += 1
            self.assign()
            return True
        return False

    def state_dict(self):
        names = ("count", "pool", "steps", "resets", "first_visit", "totals", "order", "proposed")
        # Compact primitive-only checkpoint compatible with weights_only loading.
        return {name: getattr(self, name) for name in names} | {
            "frontier": self.frontier,
            "evaluation": self.evaluation,
            "recent": self.recent.tolist(),
        }

    def load(self, state, *, pool_only=False):
        self.pool = {key: value.to(self.device) for key, value in state["pool"].items()}
        self.count.copy_(state["count"])
        if not pool_only:
            for name in ("steps", "resets", "first_visit", "totals", "order", "proposed"):
                getattr(self, name).copy_(state[name])
            self.frontier = state["frontier"]
            self.evaluation = dict(state["evaluation"])
            self.recent[:] = state["recent"]
