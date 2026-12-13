"""Track mastery by reference ID and drain retired handles before compacting the live bank."""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass
class ReferenceStats:
    ball_count: int
    admission_iteration: int
    sample_count: int = 0
    completed_episode_count: int = 0
    full_start_episode_count: int = 0
    full_start_success_count: int = 0
    rsi_episode_count: int = 0
    rsi_success_count: int = 0
    assist_used_count: int = 0
    unassisted_success_count: int = 0
    grasp_count: int = 0
    placement_count: int = 0
    first_ball_count: int = 0
    partial_task_count: int = 0
    fall_count: int = 0
    timeout_count: int = 0
    last_sample_iteration: int = 0
    last_verification_at: int = -5
    mastered: bool = False
    status: str = "active"
    recent: tuple = ()
    seed: int | None = None
    layout_hash: str | None = None

    def finish(self, full_start, success, assist, grasps, placements, fall, timeout):
        self.completed_episode_count += 1
        self.full_start_episode_count += full_start
        self.rsi_episode_count += not full_start
        self.full_start_success_count += full_start and success
        self.rsi_success_count += not full_start and success
        self.assist_used_count += assist
        self.unassisted_success_count += full_start and success and not assist
        self.grasp_count += grasps
        self.placement_count += placements
        self.first_ball_count += placements > 0
        self.partial_task_count += 0 < placements < self.ball_count
        self.fall_count += fall
        self.timeout_count += timeout
        if full_start:
            self.recent = (*self.recent[-4:], (success, fall))

    @property
    def candidate(self):
        return (self.status == "active" and not self.mastered and len(self.recent) == 5
                and sum(success for success, _ in self.recent) >= 4 and not any(fall for _, fall in self.recent)
                and self.full_start_episode_count - self.last_verification_at >= 5)


class DynamicCurriculum:
    def __init__(self, bank, capacity, saved=None):
        self.capacity = capacity
        self.stats = {key: ReferenceStats(**{k: v for k, v in values.items() if k != "recent_success_rate"}) for key, values in (saved or {}).get("statistics", {}).items()}
        # Resume builds fresh simulator state and Replay. The saved bank contains only active paths.
        for stats in self.stats.values():
            stats.recent = tuple(stats.recent)
            if stats.status == "retiring":
                stats.status = "reclaimed"
        self.admit(bank.records, 0)
        self.disk_bytes = {key: self.reference_bytes(path) for key, path in zip(bank.ids, bank.paths, strict=True)}

    @staticmethod
    def reference_bytes(path):
        return sum(file.stat().st_size for file in Path(path).iterdir() if file.is_file())

    def admit(self, records, iteration):
        for record in records:
            self.stats.setdefault(record["id"], ReferenceStats(len(record["scene"]["balls"]), iteration,
                                                                seed=record["seed"], layout_hash=record.get("layout_hash")))

    def sample(self, bank, handles, iteration):
        ids = list(bank.ids)
        for handle, count in Counter(handles.tolist()).items():
            stats = self.stats[ids[handle]]
            stats.sample_count += count
            stats.last_sample_iteration = iteration

    def finish(self, bank, episodes):
        ids = list(bank.ids)
        for handle, *data in episodes:
            self.stats[ids[handle]].finish(*data)

    def candidate(self):
        return next((key for key, value in self.stats.items() if value.candidate), None)

    def verified(self, key, passed):
        stats = self.stats[key]
        stats.last_verification_at = stats.full_start_episode_count
        stats.mastered = bool(passed)

    def retire(self, cpu_bank, bank):
        if len(cpu_bank.records) < self.capacity or cpu_bank.retiring:
            return
        floors = [max(1, round(self.capacity * probability * .1)) for probability in cpu_bank.probabilities]
        candidates = []
        for group, floor in zip(cpu_bank.classes, floors, strict=True):
            keys = [cpu_bank.records[handle]["id"] for handle in group.tolist()]
            mastered = [key for key in keys if self.stats[key].mastered]
            if len(mastered) > floor and len(keys) > 1:
                candidates.extend(mastered)
        if candidates:
            key = max(candidates, key=lambda candidate: self.stats[candidate].sample_count)
            self.stats[key].status = "retiring"
            for target in (cpu_bank,) if bank is cpu_bank else (cpu_bank, bank):
                target.retiring.add(key)
                target.refresh_sampling()

    def reclaim(self, cpu_bank, bank, lane, replay):
        if not cpu_bank.retiring:
            return
        if cpu_bank.ids != bank.ids or cpu_bank.retiring != bank.retiring:
            raise RuntimeError("CPU and learner reference handles diverged")
        real = lane.reference
        cached = replay.reference_handles() if replay is not None else None
        occupied = set(real.unique().tolist())
        if cached is not None:
            occupied.update(cached.unique().tolist())
        removed = {cpu_bank.ids[key] for key in cpu_bank.retiring} - occupied
        if not removed:
            return
        keep = torch.tensor([i for i in range(len(cpu_bank.ids)) if i not in removed], dtype=torch.long)
        remap = torch.full((len(cpu_bank.ids),), -1, dtype=torch.long)
        remap[keep] = torch.arange(len(keep))
        real_next = remap[real]
        cached_next = None if cached is None else remap.to(cached.device)[cached]
        if (real_next < 0).any() or (cached_next is not None and (cached_next < 0).any()):
            raise RuntimeError("Retired reference is still referenced")
        for i in removed:
            self.stats[cpu_bank.records[i]["id"]].status = "reclaimed"
        cpu_bank.compact(keep)
        if bank is not cpu_bank:
            bank.compact(keep)
        real.copy_(real_next)
        if cached is not None:
            cached.copy_(cached_next)

    def snapshot(self, bank):
        return dict(capacity=self.capacity, active_handles={key: handle for handle, key in enumerate(
                    key for key in bank.ids if key not in bank.retiring)},
                    statistics={key: {**asdict(value), "recent_success_rate":
                                      sum(win for win, _ in value.recent) / max(1, len(value.recent))}
                                for key, value in self.stats.items()})

    def metrics(self, bank):
        counts = Counter(entry.status for entry in self.stats.values())
        full = sum(x.full_start_episode_count for x in self.stats.values())
        return dict(bank_active=counts["active"], bank_retiring=counts["retiring"], bank_reclaimed=counts["reclaimed"],
                    bank_eviction_count=counts["reclaimed"] + counts["retiring"],
                    bank_mastered=sum(x.mastered for x in self.stats.values()),
                    bank_full_start_success_rate=sum(x.full_start_success_count for x in self.stats.values()) / max(1, full),
                    bank_unassisted_success_rate=sum(x.unassisted_success_count for x in self.stats.values()) / max(1, full),
                    bank_reference_disk_bytes=sum(self.disk_bytes.values()),
                    **{f"bank_count_{i}_ball": len(group) for i, group in enumerate(bank.classes, 1)})

    def generation_count(self, bank):
        return max(range(1, 5), key=lambda i: self.capacity * bank.probabilities[i - 1] - len(bank.classes[i - 1]))
