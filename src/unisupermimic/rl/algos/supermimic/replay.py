"""Fixed-size device-resident replay laid out as ``(time, environment)``."""

from __future__ import annotations

import torch

from unisupermimic.rl.contracts.layout import StateLayout


def _make_fields(
    num_joints: int,
    context_dim: int,
    state_layout: StateLayout | None = None,
) -> dict[str, tuple[int | tuple[()], torch.dtype]]:
    layout = state_layout or StateLayout.legacy(num_joints)
    state_dim = layout.state_dim
    return {
        "s": (state_dim, torch.float32),
        "s1": (state_dim, torch.float32),
        "a": (layout.action_dim, torch.float32),
        "a_prev": (layout.action_dim, torch.float32),
        "xi": (context_dim, torch.float32),
        "r": ((), torch.float32),
        "f": ((), torch.long),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
    }


FIELDS = _make_fields(29, 33)


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str | torch.device,
        num_joints: int = 29,
        context_dim: int = 33,
        goal_dim: int = 0,
        terrain_metadata: bool = False,
        command_metadata: bool = False,
        state_layout: StateLayout | None = None,
        level_count: int = 8,
        domain_count: int = 6,
        extra_fields=None,
        history_capacity: int = 0,
        history_fraction: float = 0.5,
        history_window: int = 8,
        contact_sampling=None,
        severe_archive_capacity: int = 0,
    ):
        self.T = T
        self.N = N
        self.device = torch.device(device)
        self.level_count, self.domain_count = level_count, domain_count
        if not 0 <= history_fraction <= 1:
            raise ValueError("History fraction must lie in [0,1]")
        self.history_fraction = history_fraction
        self.history = None
        self.history_actual = [0, 0]
        self.protected_success_fraction = 0.0
        self.protected_actual = 0
        self.actor_three_axis_weight = 0.0
        self.actor_review_fraction = 0.0
        self.actor_ordinary_bias = 0.0
        self.wm_reference_bias = 0.0
        if history_capacity:
            from .history import HistoricalWindowBank

            self.history = HistoricalWindowBank(history_capacity, history_window)
        self.contact_sampling = contact_sampling
        self.severe_history = None
        self._severe_pending_rows = 0
        if contact_sampling is not None:
            if (
                len(contact_sampling) not in (4, 5) or not all(0 <= x <= 1 for x in contact_sampling)
                or abs(sum(contact_sampling) - 1) > 1e-6
            ):
                raise ValueError("Expected four or five contact replay fractions summing to one")
            if len(contact_sampling) == 5:
                from .history import SevereCollisionBank

                self.severe_history = SevereCollisionBank(
                    severe_archive_capacity, history_window, seed=2028, protocol="go2w_severe_v2"
                )
            elif severe_archive_capacity:
                raise ValueError("A severe collision archive requires five contact sampling fractions")
            self.contact_history = (
                HistoricalWindowBank(history_capacity, history_window, seed=2027, protocol="go2w_contact_v1")
                if history_capacity else None
            )
            self.contact_mix_counts = [0] * len(contact_sampling)
            self.last_contact_mix_counts = self.contact_mix_counts.copy()
            self.contact_mix_scopes = torch.zeros(
                len(contact_sampling), domain_count, level_count, dtype=torch.long, device=self.device
            )
        self.fields = _make_fields(num_joints, context_dim, state_layout)
        if goal_dim:
            self.fields["g"] = (goal_dim, torch.float32)
        if terrain_metadata:
            self.fields.update(
                terrain_type=((), torch.long),
                terrain_level=((), torch.long),
                terrain_probe=((), torch.bool),
            )
        if command_metadata:
            self.fields.update(
                command_domain=((), torch.long),
                command_mode=((), torch.long),
                crossing_episode=((), torch.bool),
                term=((), torch.bool),
                command_speed_level=((), torch.long),
            )
        if extra_fields:
            self.fields.update(extra_fields)
        self.sampling_counts = {
            k: torch.zeros(6, dtype=torch.long, device=self.device)
            for k in ("wm_modes", "actor_modes")
        }
        self.wm_scope_counts = torch.zeros(
            2, self.domain_count, self.level_count, dtype=torch.long, device=self.device
        )
        self.last_actor_sampling = {}
        self.data = {}
        for key, (shape, dtype) in self.fields.items():
            field_shape = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[key] = torch.zeros(field_shape, dtype=dtype, device=self.device)
        self.ptr = 0
        self.size = 0
        # Opt-in collector metadata admission, never an observation feature.
        self.start_scope_mask = None
        # Opt-in WM-only tail sampling; Actor admission remains independent.
        self.wm_rare_fraction = 0.0
        self.wm_rare_min_level = 5
        self.wm_rare_balance_levels = False
        self.wm_level_counts = torch.zeros(self.level_count, device=self.device, dtype=torch.long)

    def mark_reset_boundary(self, reset_mask: torch.Tensor) -> None:
        """Close prior transitions after an explicit reset outside env.step().

        Auto-resets already carry done. This opt-in also handles data-collection
        resets and tile reassignment without changing legacy flat/G1 paths.
        """
        if self.size:
            self.data["done"][(self.ptr - 1) % self.T].logical_or_(reset_mask)

    def add(self, transition: dict[str, torch.Tensor], *, completed_skills=None) -> None:
        for key in self.fields:
            if key == "command_speed_level" and key not in transition:
                self.data[key][self.ptr].fill_(-1)  # Explicit unknown historical label.
            else:
                self.data[key][self.ptr] = transition[key]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        if self.severe_history is not None:
            self._severe_pending_rows += 1
            if self._severe_pending_rows == min(16, self.T):
                self._archive_severe(self._severe_pending_rows)
                self._severe_pending_rows = 0
        if completed_skills is not None and completed_skills.numel():
            # Only rows of the completed target and episode may receive skill credit.
            env = completed_skills.to(self.device)
            age = torch.arange(min(self.size, 900), device=self.device)[:, None]
            row = (self.ptr - 1 - age) % self.T
            step = transition["ep_step"][env]
            target = transition["target_id"][env]
            valid = (
                (self.data["target_id"][row, env] == target)
                & (self.data["ep_step"][row, env] == step - age)
                & (age <= step)
                & (self.data["collection_source"][row, env] == 0)
            )
            self.data["actor_skill_success"][row, env] |= valid
        if self.history is not None and self.size >= self.history.k and self.ptr % 16 == 0:
            if self.contact_sampling is None:
                self.history.add(self._sample_recent_windows(256, self.history.k, record=False))
            else:
                self._archive_contacts()

    def state_dict(self):
        contact_state = {}
        if self.contact_sampling is not None:
            contact_state = {
                "contact_history": None if self.contact_history is None else self.contact_history.state_dict(),
                "contact_mix_counts": self.contact_mix_counts,
                "contact_mix_scopes": self.contact_mix_scopes,
            }
        if self.severe_history is not None:
            contact_state["severe_history"] = self.severe_history.state_dict()
            contact_state["severe_pending_rows"] = self._severe_pending_rows
        return {
            **contact_state,
            "history": None if self.history is None else self.history.state_dict(),
            "history_actual": self.history_actual,
            "protected_actual": self.protected_actual,
            "wm_scope_counts": self.wm_scope_counts,
            "T": self.T,
            "N": self.N,
            "ptr": self.ptr,
            "size": self.size,
            "data": self.data,
            "sampling_counts": self.sampling_counts,
            "start_scope_mask": self.start_scope_mask,
            "wm_rare_fraction": self.wm_rare_fraction,
            "wm_rare_min_level": self.wm_rare_min_level,
            "wm_rare_balance_levels": self.wm_rare_balance_levels,
            "wm_level_counts": self.wm_level_counts,
        }

    def load_state_dict(self, values, *, infer_command_metadata=False):
        if ("severe_history" in values) != (self.severe_history is not None):
            raise ValueError("Severe collision Replay protocol differs")
        if self.severe_history is not None:
            self.severe_history.load_state_dict(values["severe_history"])
            self._severe_pending_rows = int(values["severe_pending_rows"])
            if not 0 <= self._severe_pending_rows < min(16, self.T):
                raise ValueError("Invalid pending severe archive rows")
        if self.contact_sampling is not None:
            if self.contact_history is not None:
                self.contact_history.load_state_dict(values["contact_history"])
            self.contact_mix_counts = list(values["contact_mix_counts"])
            self.contact_mix_scopes.copy_(values["contact_mix_scopes"])
        self.protected_actual = int(values.get("protected_actual", 0))
        if self.history is not None:
            if values.get("history") is None:
                raise ValueError("Missing historical bank")
            self.history.load_state_dict(values["history"])
            self.history_actual = list(values.get("history_actual", [0, 0]))
        self.wm_scope_counts.copy_(
            values.get("wm_scope_counts", torch.zeros_like(self.wm_scope_counts))
        )
        values = dict(values)
        values["data"] = dict(values["data"])
        if "command_speed_level" in self.fields and "command_speed_level" not in values["data"]:
            values["data"]["command_speed_level"] = torch.full_like(values["data"]["f"], -1)
        self.wm_rare_fraction = float(values.get("wm_rare_fraction", 0.0))
        self.wm_rare_min_level = int(values.get("wm_rare_min_level", 5))
        self.wm_rare_balance_levels = bool(values.get("wm_rare_balance_levels", False))
        self.wm_level_counts.copy_(
            values.get("wm_level_counts", torch.zeros_like(self.wm_level_counts))
        )
        if not 0 <= self.wm_rare_fraction <= 1:
            raise ValueError("Invalid WM rare sampling fraction")
        if infer_command_metadata:
            from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

            old = values["data"]
            if "command_mode" not in old:
                old["command_mode"] = command_modes(old["g"])
                old["command_domain"] = torch.where(
                    old["terrain_level"] == 0, 0, old["terrain_type"] + 1
                )
                old["term"] = old["done"] & (old["ep_step"] < 499)
                old["crossing_episode"] = (old["command_mode"] == 1) & (old["command_domain"] != 0)

        if (values["T"], values["N"]) != (self.T, self.N) or values[
            "data"
        ].keys() != self.data.keys():
            raise ValueError("Replay layout mismatch; use explicit fresh-data resume")
        for name, tensor in values["data"].items():
            if tensor.shape != self.data[name].shape or tensor.dtype != self.data[name].dtype:
                raise ValueError(f"Replay field mismatch: {name}")
            self.data[name].copy_(tensor)
        self.ptr, self.size = values["ptr"], values["size"]
        scope = values.get("start_scope_mask")
        if scope is not None:
            if (
                scope.ndim != 2
                or scope.shape[0] != self.domain_count
                or not 5 <= scope.shape[1] <= self.level_count
                or scope.dtype != torch.bool
            ):
                raise ValueError("Invalid imagination domain/terrain-level admission")
            self.start_scope_mask = scope.to(self.device).clone()
        for name, count in values.get("sampling_counts", {}).items():
            self.sampling_counts[name].copy_(count)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time indices (zero is oldest) to storage rows."""
        return (self.ptr - self.size + age) % self.T

    def _sample_recent_windows(self, B: int, k: int, *, record=True) -> dict[str, torch.Tensor]:
        """Sample ``k``-step windows and mask transitions after episode ends."""
        if not 1 <= k <= self.size:
            raise ValueError(f"window length must be in [1, {self.size}], got {k}")
        start = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        rare_n = int(B * self.wm_rare_fraction)
        if rare_n:
            if "terrain_level" not in self.fields:
                raise ValueError("WM tail sampling requires terrain metadata")
            pool = max(4096, B * 32)
            rare_age = torch.randint(0, self.size - k + 1, (pool,), device=self.device)
            rare_env = torch.randint(0, self.N, (pool,), device=self.device)
            candidate_rows = self._row(rare_age)
            levels = self.data["terrain_level"][candidate_rows, rare_env]
            rare_mask = levels >= self.wm_rare_min_level
            if "command_domain" in self.fields:
                rare_mask &= self.data["command_domain"][candidate_rows, rare_env] >= 4
            rare_age, rare_env = rare_age[rare_mask], rare_env[rare_mask]
            if len(rare_age):
                if self.wm_rare_balance_levels:
                    scopes = levels[rare_mask]
                    counts = torch.bincount(scopes, minlength=self.level_count)
                    weights = (counts > 0).float()
                    targets = torch.multinomial(weights, rare_n, replacement=True)
                    offsets = counts.cumsum(0) - counts
                    pick = torch.argsort(scopes)[
                        offsets[targets]
                        + (torch.rand(rare_n, device=self.device) * counts[targets]).long()
                    ]
                else:
                    pick = torch.randint(len(rare_age), (rare_n,), device=self.device)
                start[:rare_n], env[:rare_n] = rare_age[pick], rare_env[pick]
        ages = start.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        envs = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, envs] for key in self.fields}
        for key in ("g", "command_mode", "command_domain"):
            if key in self.fields:
                out[key] = self.data[key][rows, envs]
        if record and "terrain_level" in self.fields:
            self.wm_level_counts.add_(
                torch.bincount(
                    self.data["terrain_level"][rows[:, 0], env], minlength=self.level_count
                )
            )
        done = out["done"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(B, 1, device=self.device), 1 - done[:, :-1]), -1),
            -1,
        )
        out["mask"] = mask
        if record and "command_mode" in out:
            self.sampling_counts["wm_modes"].scatter_add_(
                0, out["command_mode"].flatten(), mask.long().flatten()
            )
        return out

    def _window_at(self, end_age, env, k):
        rows = self._row(end_age[:, None] - torch.arange(k - 1, -1, -1, device=self.device))
        out = {key: values[rows, env[:, None]] for key, values in self.data.items()}
        out["mask"] = torch.ones_like(out["done"], dtype=torch.float32)
        return out

    def _archive_contacts(self):
        k = self.history.k
        # Inspect recent terminal labels directly so brief successful crossings reach history.
        width = min(16, self.size - k + 1)
        ages = torch.arange(self.size - width, self.size, device=self.device)
        rows = self._row(ages)
        success = self.data["traversal_success"][rows]
        end, env = success.nonzero(as_tuple=True)
        if len(end):
            sample = torch.randperm(len(end), device=self.device)[:64]
            end_age, env = ages[end[sample]], env[sample]
            offsets = torch.tensor([0, 16, 32, 64, 96, 128], device=self.device)
            ends = end_age[:, None] - offsets
            envs = env[:, None].expand_as(ends)
            target = self.data["target_id"][self._row(end_age), env]
            same_target = self.data["target_id"][self._row(ends.clamp_min(0)), envs] == target[:, None]
            safe = (ends >= k - 1) & same_target
            windows = self._window_at(ends[safe], envs[safe], k)
            forward = windows["s1"][:, -1, 0] - windows["s"][:, 0, 0]
            near_obstacle = windows["s1"][:, -1, 0] - windows["traversal"][:, 0, 3] > -1.5
            keep = windows["traversal_success"].any(-1) | ((forward >= 0.01) & near_obstacle)
            self.history.add({key: value[keep] for key, value in windows.items()})
        recent = self._sample_recent_windows(256, k, record=False)
        moved = (recent["s1"][:, -1, :2] - recent["s"][:, 0, :2]).norm(dim=-1) > 0.025
        rare = recent["nonwheel_collision"][..., 1].any(-1) | (
            recent["contact_event"].any(-1) & moved
        )
        if self.severe_history is not None:
            rare &= ~recent["nonwheel_collision"][..., 1].any(-1)
        self.contact_history.add({key: value[rare] for key, value in recent.items()})

    def _archive_severe(self, width):
        k = self.severe_history.k
        ages = torch.arange(max(0, self.size - width), self.size, device=self.device)
        rows = self._row(ages)
        eligible = (
            self.data["nonwheel_collision"][rows, :, 1]
            & self.data["contact_valid"][rows]
            & self.data["term"][rows]
        )
        event, env = eligible.nonzero(as_tuple=True)
        if not len(event):
            return
        # Keep the gather bounded even during a synchronous failure of many environments.
        selection = torch.randperm(len(event), device=self.device)[:256]
        end, env = ages[event[selection]], env[selection]
        episode_length = self.data["ep_step"][self._row(end), env].long() + 1
        length = torch.minimum(episode_length.clamp(1, k), end + 1)
        offset = torch.arange(k, device=self.device)[None]
        mask = offset < length[:, None]
        start = end - length + 1
        window_rows = self._row(start[:, None] + torch.minimum(offset, length[:, None] - 1))
        windows = {name: value[window_rows, env[:, None]] for name, value in self.data.items()}
        # The suffix is inert padding. The genuine terminal stays at length - 1.
        windows["mask"] = mask.float()
        for field in ("done", "term", "contact_valid", "contact_event"):
            windows[field] &= mask
        windows["nonwheel_collision"] &= mask[..., None]
        self.severe_history.add(windows)

    def _sample_contact_windows(self, B, k):
        pool = self._sample_recent_windows(max(B * 2, 256), k, record=False)
        valid = (pool["mask"] == 1).all(-1)
        valid &= (pool["ep_step"][:, 1:] - pool["ep_step"][:, :-1] == 1).all(-1)
        ids = valid.nonzero().flatten()
        if not len(ids):
            if self.severe_history is None:
                raise ValueError("No episode-contiguous physical WM windows available")
            # Early V2 warmup can contain only short episodes. The recent sampler
            # already masks every state after the first terminal transition.
            ids = torch.arange(len(valid), device=self.device)
        event = (valid & pool["contact_event"].any(-1)).nonzero().flatten()
        _, difficult, success, rare, *severe_fraction = [
            int(B * fraction) for fraction in self.contact_sampling
        ]
        difficult = difficult if len(event) else 0
        success = success if self.history is not None and self.history.size else 0
        rare = rare if self.contact_history is not None and self.contact_history.size else 0
        severe = severe_fraction[0] if self.severe_history is not None and self.severe_history.size else 0
        regular = B - difficult - success - rare - severe
        selected = ids[torch.randint(len(ids), (regular,), device=self.device)]
        if difficult:
            selected = torch.cat((selected, event[torch.randint(len(event), (difficult,), device=self.device)]))
        result = {key: value[selected] for key, value in pool.items()}
        for count, bank in (
            (success, self.history), (rare, self.contact_history), (severe, self.severe_history)
        ):
            if count:
                old = bank.sample(count, self.device)
                result = {key: torch.cat((value, old[key]), 0) for key, value in result.items()}
        self.last_history_split = regular + difficult
        self.history_actual[0] += regular + difficult
        self.history_actual[1] += success + rare + severe
        self.protected_actual += success
        scopes = result["command_domain"][:, 0] * self.level_count + result["terrain_level"][:, 0]
        counts = [regular, difficult, success, rare]
        if self.severe_history is not None:
            counts.append(severe)
        self.last_contact_mix_counts = counts
        groups = torch.arange(len(counts), device=self.device).repeat_interleave(
            torch.tensor(counts, device=self.device), output_size=B
        )
        self.contact_mix_scopes.view(-1).scatter_add_(
            0, groups * self.domain_count * self.level_count + scopes, torch.ones_like(scopes)
        )
        for index, count in enumerate(counts):
            self.contact_mix_counts[index] += count
        self.wm_level_counts.add_(torch.bincount(result["terrain_level"][:, 0], minlength=self.level_count))
        self.sampling_counts["wm_modes"].add_(torch.bincount(result["command_mode"][result["mask"].bool()], minlength=6))
        return result

    def _actor_start_validity(self, fields, valid_start_fn):
        domain, level, modes = (fields[key] for key in ("command_domain", "terrain_level", "command_mode"))
        valid = (
            (domain >= 0) & (domain < self.domain_count)
            & (level >= 0) & (level < self.level_count)
            & (modes >= 0) & (modes < 6)
        )
        valid &= ~fields["done"] & ~fields["term"]
        valid &= torch.isfinite(fields["s"]).all(-1) & torch.isfinite(fields["a_prev"]).all(-1)
        goal = fields["g"]
        valid &= torch.isfinite(goal).all(-1)
        if self.start_scope_mask is not None:
            ni, nl = self.start_scope_mask.shape
            valid &= (domain < ni) & (level < nl) & self.start_scope_mask[
                domain.clamp(0, ni - 1), level.clamp(0, nl - 1)
            ]
        if goal.shape[-1] == 7 and self.domain_count == 8:
            mapping = domain.new_tensor([0, 1, 2, 2, 3, 3, 3, 3])[domain.clamp(0, 7)]
            valid &= (goal[..., 3:] == torch.nn.functional.one_hot(mapping, 4)).all(-1)
        if self.contact_sampling is not None:
            from unisupermimic.tasks.velocity.go2.command_sampler import command_modes

            valid &= modes == command_modes(goal)
            valid &= torch.isfinite(fields["traversal"]).all(-1)
            valid &= (fields["traversal"][..., 8] > 0)
        if valid_start_fn is not None:
            valid &= valid_start_fn(fields["f"])
        return valid

    def successful_actor_starts(self, count, hist, valid_start_fn=None):
        # Draw candidates from the real archived windows before choosing any start.
        windows = self.history.sample(max(16, 2 * count), self.device)
        keys = ("s", "a_prev", "xi", "f")
        start_keys = (*keys, "g", "command_mode", "command_domain", "terrain_level",
                      "command_speed_level", "traversal", "target_id", "success_peak")
        continuous = ~windows["done"][:, :-1].any(-1)
        continuous &= (windows["ep_step"].diff(dim=1) == 1).all(-1)
        continuous &= windows["mask"].bool().all(-1)
        for key in ("target_id", "command_domain", "terrain_level", "command_mode"):
            values = windows[key]
            continuous &= (values == values[:, :1]).all(-1)
        continuous &= (windows["g"] == windows["g"][:, :1]).all((-1, -2))
        continuous &= torch.isfinite(windows["s"]).all((-1, -2))
        continuous &= torch.isfinite(windows["a_prev"]).all((-1, -2))
        valid = self._actor_start_validity(windows, valid_start_fn) & continuous[:, None]
        rows, last = valid.nonzero(as_tuple=True)
        if rows.numel() == 0:
            return None
        sample = torch.randint(len(rows), (count,), device=self.device)
        rows, last = rows[sample], last[sample]
        indices = (last[:, None] - torch.arange(hist - 1, -1, -1, device=self.device)).clamp_min(0)
        return (
            {key: windows[key][rows, last] for key in start_keys},
            {key: windows[key][rows[:, None], indices] for key in keys},
        )

    def sample_windows(self, B: int, k: int):
        if self.contact_sampling is not None:
            return self._sample_contact_windows(B, k)
        if self.history is None:
            return self._sample_recent_windows(B, k)
        # Reject full windows crossing reset rather than merely masking their suffix.
        pool = self._sample_recent_windows(max(B * 4, 1024), k, record=False)
        valid = (pool["mask"] == 1).all(-1)
        valid &= (pool["ep_step"][:, 1:] - pool["ep_step"][:, :-1] == 1).all(-1)
        if "target_id" in pool:
            valid &= (pool["target_id"] == pool["target_id"][:, :1]).all(-1)
        if "collection_source" in pool:
            valid &= (pool["collection_source"] == pool["collection_source"][:, :1]).all(-1)
        ids = valid.nonzero().flatten()
        if not len(ids):
            raise ValueError("No continuous WM windows available")
        historical = int(B * self.history_fraction) if self.history.size else 0
        protected = 0
        if historical and self.protected_success_fraction:
            stored = self.history.protected[: self.history.size]
            if stored.any():
                protected = min(historical, int(B * self.protected_success_fraction))
                if stored.all():
                    historical = protected
        recent = B - historical
        buckets = self.history.sampling_bucket({key: v[ids] for key, v in pool.items()})
        counts = torch.bincount(buckets)
        weights = 1 / counts[buckets].float()
        if "collection_source" in pool:
            weights *= 1 + self.wm_reference_bias * (pool["collection_source"][ids, 0] >= 2)
        selected = ids[torch.multinomial(weights, recent, replacement=True)]
        result = {key: value[selected] for key, value in pool.items()}
        if historical > protected:
            old = self.history.sample(historical - protected, self.device)
            result = {key: torch.cat((value, old[key]), 0) for key, value in result.items()}
        if protected:
            old = self.history.sample(protected, self.device, protected=True)
            result = {key: torch.cat((value, old[key]), 0) for key, value in result.items()}
        self.protected_actual += protected
        self.wm_level_counts.add_(
            torch.bincount(result["terrain_level"][:, 0], minlength=self.level_count)
        )
        self.sampling_counts["wm_modes"].add_(
            torch.bincount(result["command_mode"][result["mask"].bool()], minlength=6)
        )
        self.history_actual[0] += recent
        self.history_actual[1] += historical
        for part, lo, hi in ((0, 0, recent), (1, recent, B)):
            scopes = (
                result["command_domain"][lo:hi, 0] * self.level_count
                + result["terrain_level"][lo:hi, 0]
            )
            self.wm_scope_counts[part].view(-1).add_(
                torch.bincount(scopes, minlength=self.domain_count * self.level_count)
            )
        self.last_history_split = recent
        if "collection_source" in result:
            self.last_wm_sources = torch.bincount(
                result["collection_source"][:, 0].long(), minlength=4
            )
        return result

    def sample_starts(
        self,
        B: int,
        hist: int,
        command_bucket_weights=None,
        actor_domain_weights=None,
        valid_start_fn=None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample imagination starts and oldest-first, boundary-padded histories."""
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if hist < 1:
            raise ValueError(f"history length must be positive, got {hist}")
        if actor_domain_weights is not None:
            age, env = self._domain_starts(
                B, command_bucket_weights, actor_domain_weights, valid_start_fn
            )
            return self._start_and_history(age, env, hist)
        pool = (
            B
            if command_bucket_weights is None and self.start_scope_mask is None
            else max(8192, B * 32)
        )
        age = torch.randint(0, self.size, (pool,), device=self.device)
        env = torch.randint(0, self.N, (pool,), device=self.device)
        if self.start_scope_mask is not None:
            if not {"command_domain", "terrain_level"} <= self.fields.keys():
                raise ValueError("Scope admission requires command and terrain metadata")
            rows = self._row(age)
            valid = self.start_scope_mask[
                self.data["command_domain"][rows, env], self.data["terrain_level"][rows, env]
            ]
            age, env = age[valid], env[valid]
            if not len(age):
                raise ValueError("No admitted imagination starts in sampled replay pool")
            if command_bucket_weights is None:
                selected = torch.randint(len(age), (B,), device=self.device)
                age, env = age[selected], env[selected]
        if command_bucket_weights is not None:
            if "command_mode" not in self.fields:
                raise ValueError("Stratified starts require explicit command metadata")
            weights = torch.as_tensor(command_bucket_weights, device=self.device)
            if (
                weights.shape != (6,)
                or not torch.isfinite(weights).all()
                or (weights < 0).any()
                or weights.sum() <= 0
            ):
                raise ValueError("Expected six finite nonnegative start weights")
            modes = self.data["command_mode"][self._row(age), env]
            counts = torch.bincount(modes, minlength=6)
            weights = weights * (counts > 0)
            target = torch.multinomial(weights, B, replacement=True)
            offsets = counts.cumsum(0) - counts
            chosen = torch.argsort(modes)[
                offsets[target] + (torch.rand(B, device=self.device) * counts[target]).long()
            ]
            age, env = age[chosen], env[chosen]
        return self._start_and_history(age, env, hist)

    def _domain_starts(self, B, command_weights, domain_weights, valid_start_fn):
        required = {"command_domain", "command_mode", "terrain_level", "term", "g"}
        if not required <= self.fields.keys():
            raise ValueError("Domain-stratified starts require recorded physical metadata")
        weights = torch.as_tensor(domain_weights, device=self.device, dtype=torch.float32)
        if (
            weights.shape != (self.domain_count,)
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("Invalid actor domain weights")
        command_weights = (
            torch.ones(6, device=self.device)
            if command_weights is None
            else torch.as_tensor(command_weights, device=self.device, dtype=torch.float32)
        )
        if (
            command_weights.shape != (6,)
            or not torch.isfinite(command_weights).all()
            or (command_weights < 0).any()
            or command_weights.sum() <= 0
        ):
            raise ValueError("Invalid command weights")
        pool = max(8192, B * 32)
        ages = torch.randint(self.size, (pool,), device=self.device)
        envs = torch.randint(self.N, (pool,), device=self.device)
        # Deduplicate candidate IDs without copying the full ring.
        ids = torch.unique(self._row(ages) * self.N + envs)
        rows, envs = ids // self.N, ids % self.N
        ages = (rows - (self.ptr - self.size)) % self.T
        domain = self.data["command_domain"][rows, envs]
        modes = self.data["command_mode"][rows, envs]
        goal = self.data["g"][rows, envs]
        validity_keys = ("command_domain", "terrain_level", "command_mode", "done", "term",
                         "s", "a_prev", "f", "g")
        if self.contact_sampling is not None:
            validity_keys += ("traversal",)
        validity_fields = {key: self.data[key][rows, envs] for key in validity_keys}
        valid = self._actor_start_validity(validity_fields, valid_start_fn)
        ages, envs, domain, modes = ages[valid], envs[valid], domain[valid], modes[valid]
        valid_goals = goal[valid]
        counts = torch.bincount(domain, minlength=self.domain_count)
        available = counts > 0
        effective = weights * available
        if effective.sum() <= 0:
            raise ValueError("No valid physical starts in requested domains")
        expected = B * effective / effective.sum()
        budgets = expected.floor().long()
        remainder = B - int(budgets.sum())
        budgets[torch.argsort(expected - budgets, descending=True, stable=True)[:remainder]] += 1
        chosen = []
        fallback = []
        for d, n in enumerate(budgets.cpu().tolist()):
            if not n:
                continue
            indices = (domain == d).nonzero().flatten()
            local_modes = modes[indices]
            if d == 0 and self.protected_success_fraction:
                from unisupermimic.tasks.velocity.go2w.motion_prior import (
                    CATEGORY_WEIGHTS,
                    command_keys,
                    command_speed_bins,
                )

                _, local_modes = command_keys(valid_goals[indices, :3])
                signs = torch.arange(27, device=self.device)
                bits = ((signs[:, None] // signs.new_tensor([1, 3, 9])) % 3) != 1
                categories = (bits * signs.new_tensor([1, 2, 4])).sum(-1)
                present = torch.bincount(local_modes, minlength=27) > 0
                signs_per_category = torch.zeros(8, device=self.device).scatter_add_(
                    0, categories, present.float()
                )
                desired = (*CATEGORY_WEIGHTS[:7], self.actor_three_axis_weight)
                configured = goal.new_tensor(desired)[categories] / signs_per_category[
                    categories
                ].clamp_min(1)
            else:
                configured = command_weights
            local_counts = torch.bincount(local_modes, minlength=len(configured))
            w = configured * (local_counts > 0)
            use_fallback = bool(w.sum() <= 0)
            if use_fallback:
                w = (local_counts > 0).float()
            target = torch.multinomial(w, n, replacement=True)
            offsets = local_counts.cumsum(0) - local_counts
            selected = torch.argsort(local_modes)[
                offsets[target] + (torch.rand(n, device=self.device) * local_counts[target]).long()
            ]
            if d == 0 and "collection_source" in self.fields:
                row, env = self._row(ages[indices]), envs[indices]
                source = self.data["collection_source"][row, env]
                success = self.data["actor_skill_success"][row, env]
                speed = command_speed_bins(valid_goals[indices, :3])
                buckets = local_modes * 3 + speed
                sizes = torch.bincount(buckets, minlength=len(configured) * 3)
                present = (sizes > 0).view(-1, 3).sum(-1)
                sample_weights = w[local_modes] / (sizes[buckets] * present[local_modes]).clamp_min(
                    1
                )
                sample_weights *= 1 + self.actor_ordinary_bias * (source == 0)
                selected = torch.multinomial(sample_weights, n, replacement=True)
                review_n = int(n * self.actor_review_fraction)
                review = success & (source == 0)
                if review_n and review.any():
                    review_counts = torch.bincount(buckets[review], minlength=len(sizes))
                    review_weights = review.float() / review_counts[buckets].clamp_min(1)
                    selected[:review_n] = torch.multinomial(
                        review_weights, review_n, replacement=True
                    )
            chosen.append(indices[selected])
            fallback.append(d if use_fallback else -1)
        chosen = torch.cat(chosen)
        chosen = chosen[torch.randperm(B, device=self.device)]
        unique = torch.unique(self._row(ages[chosen]) * self.N + envs[chosen]).numel()
        self.last_actor_sampling = dict(
            candidate_domain_counts=counts,
            actual_domain_counts=budgets,
            requested_weights=weights / weights.sum(),
            missing_domains=(~available) & (weights > 0),
            candidate_shortage=counts < budgets,
            duplicate_fraction=1 - unique / B,
            command_fallback_domains=[d for d in fallback if d >= 0],
            candidate_pool_size=pool,
        )
        return ages[chosen], envs[chosen]

    def _start_and_history(self, age, env, hist):
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        history_rows = self._row(age.unsqueeze(-1) - back)
        history_envs = env.unsqueeze(-1).expand_as(history_rows)
        # Protect manual reset boundaries as well as ordinary ep_step padding.
        done = self.data["done"][history_rows, history_envs]
        boundaries = torch.where(done[:, :-1], torch.arange(1, hist, device=self.device), 0)
        earliest = boundaries.amax(-1) if hist > 1 else torch.zeros_like(age)
        if self.contact_sampling is not None:
            actual_step = self.data["ep_step"][history_rows, history_envs]
            expected_step = ep_step[:, None] - back
            wrong_episode = actual_step != expected_step
            earliest = torch.maximum(
                earliest,
                torch.where(wrong_episode, torch.arange(1, hist + 1, device=self.device), 0)
                .amax(-1).clamp_max(hist - 1),
            )
        if "target_id" in self.fields:
            targets = self.data["target_id"][history_rows, history_envs]
            mismatch = targets != self.data["target_id"][row, env, None]
            earliest = torch.maximum(
                earliest,
                torch.where(mismatch, torch.arange(1, hist + 1, device=self.device), 0)
                .amax(-1)
                .clamp_max(hist - 1),
            )
        index = torch.maximum(torch.arange(hist, device=self.device)[None], earliest[:, None])
        history_rows = history_rows.gather(1, index)
        start = {key: self.data[key][row, env] for key in ("s", "a_prev", "xi", "f")}
        if "g" in self.fields:
            start["g"] = self.data["g"][row, env]
        for key in (
            "command_mode",
            "command_domain",
            "terrain_level",
            "command_speed_level",
            "traversal",
            "target_id",
            "success_peak",
            "reference_clip",
            "reference_phase",
            "collection_source",
            "actor_skill_success",
        ):
            if key in self.fields:
                start[key] = self.data[key][row, env]
        if "command_mode" in start:
            self.sampling_counts["actor_modes"].add_(
                torch.bincount(start["command_mode"], minlength=6)
            )
        history = {
            key: self.data[key][history_rows, history_envs] for key in ("s", "a_prev", "xi", "f")
        }
        return start, history


__all__ = ["FIELDS", "ReplayBuffer"]
