"""Reference-free latent policy and bounded online DAgger supervision."""

import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from supermimic.sugarv2.command_latent import (
    ACTION_GROUPS,
    INPUT_CONTRACT,
    NETWORK_CONTRACT,
)
from supermimic.sugarv2.command_latent_cvae import (
    ARCHITECTURE_ID as CVAE_TEACHER_ARCHITECTURE,
    NETWORK_CONTRACT as CVAE_TEACHER_NETWORK,
    PRIOR_HIDDEN,
    CVAECommandLatentTeacher,
    shared_condition_features,
)
from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.tracking_control import (
    GRIPPER_CONTROL,
    PD_CONTROL,
    POLICY_ACTION_CONTRACT,
    new_cvae_actor,
    new_pd_actor,
)
from supermimic.sugarv2.tracking_model_train import read_teacher
from supermimic.world_model.dynamics import MLP

SCHEMA = "m1_online_latent_dagger"
STUDENT_HIDDEN = (512, 256, 128)
STUDENT_CONTRACT = {
    "input": {
        key: INPUT_CONTRACT[key]
        for key in (
            "observation_fields",
            "history_frames",
            "history_order",
            "task_fields",
            "command_fields",
            "latent_dim",
        )
    },
    "encoder_hidden": list(STUDENT_HIDDEN),
    "latent_activation": "tanh",
    "gripper_hidden": 128,
    "gripper": "student_position",
    "assistance": GRIPPER_CONTROL,
    "control": PD_CONTROL,
    "policy_action": POLICY_ACTION_CONTRACT,
    "decoder_contract": NETWORK_CONTRACT,
}
CVAE_STUDENT_CONTRACT = STUDENT_CONTRACT | {
    "architecture_id": "m1_cvae_prior_student_v1",
    "encoder_hidden": list(PRIOR_HIDDEN),
    "latent_activation": "tanh_prior_mean",
    "encoder_output": "pre_tanh_mu_and_log_std",
    "decoder_contract": CVAE_TEACHER_NETWORK,
}


def load_teacher(controller, checkpoint, lane, device):
    """Require the audited stance/PD/reference-gripper Teacher contract."""
    path = Path(checkpoint)
    if path.is_dir():
        path /= "teacher.pt"
    identity = {
        "controller": digest(controller),
        "control": lane.bank.prior_identity["control"],
        "execution": PD_CONTROL,
        "gripper": GRIPPER_CONTROL,
        "policy_action": POLICY_ACTION_CONTRACT,
    }
    header = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    architecture = header.get("architecture_id", "m1_command_latent_deterministic_v1")
    if architecture == CVAE_TEACHER_ARCHITECTURE:
        teacher = new_cvae_actor(lane.bank.execution_spec, device)
    elif architecture == "m1_command_latent_deterministic_v1":
        teacher = new_pd_actor(lane.bank.execution_spec, device)
    else:
        raise ValueError(f"Unknown DAgger Teacher architecture {architecture}")
    saved = read_teacher(path, teacher, identity)
    return teacher.eval().requires_grad_(False), identity | {"teacher_sha256": digest(path)}, saved


class LatentStudent(nn.Module):
    """Only deployable tensors can enter this module."""

    def __init__(self, teacher):
        super().__init__()
        self.decoder = deepcopy(teacher.decoder).requires_grad_(False).eval()
        self.uses_prior = isinstance(teacher, CVAECommandLatentTeacher)
        self.contract = CVAE_STUDENT_CONTRACT if self.uses_prior else STUDENT_CONTRACT
        contract = self.contract["input"]
        width = contract["history_frames"] * len(contract["observation_fields"])
        width += len(contract["task_fields"]) + len(contract["command_fields"])
        latent_dim = contract["latent_dim"]
        self.encoder = (
            deepcopy(teacher.prior).requires_grad_(True)
            if self.uses_prior else MLP(width, STUDENT_HIDDEN, latent_dim, last_gain=0.035)
        )
        self.gripper = MLP(width + latent_dim, (128,), 1, last_gain=0.035).to(
            self.decoder.action_center.device
        )

    def train(self, mode=True):
        super().train(mode)
        self.decoder.eval()
        return self

    def forward(self, history, task, command):
        decoder = self.decoder
        features = shared_condition_features(decoder, history, task, command)
        encoded = self.encoder(features)
        if self.uses_prior:
            encoded, _ = encoded.chunk(2, dim=-1)
        latent = encoded.tanh()
        raw = decoder.logits(history, task, command, latent)
        jaw = self.gripper(torch.cat((features, latent), -1)).sigmoid()
        jaw = decoder.action_lower[-1:] + jaw * (
            decoder.action_upper[-1:] - decoder.action_lower[-1:]
        )
        motion = torch.cat((decoder.motion(raw)[..., :-1], jaw), -1)
        return latent, motion, raw

    def learned_state(self):
        return {"encoder": self.encoder.state_dict(), "gripper": self.gripper.state_dict()}

    def load_learned_state(self, state):
        self.encoder.load_state_dict(state["encoder"])
        self.gripper.load_state_dict(state["gripper"])


def warm_start_student(student, path, identity):
    """Transfer learned deployable modules from an exported Student policy."""
    path = Path(path)
    if path.is_dir():
        path /= "student.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != SCHEMA or saved["contract"] != student.contract:
        raise ValueError("Incompatible warm-start Student network contract")
    old_identity = saved["identity"]
    if student.uses_prior and old_identity != identity:
        raise ValueError("CVAE Student warm start requires the same frozen Teacher identity")
    if {k: v for k, v in old_identity.items() if k != "teacher_sha256"} != {
        k: v for k, v in identity.items() if k != "teacher_sha256"
    }:
        raise ValueError("Warm-start Student physical execution contract changed")
    # These buffers define the coordinates shared by the copied encoder and jaw.
    coordinates = (
        student.decoder.state_dict().items() if student.uses_prior else student.decoder.named_buffers()
    )
    if not all(torch.equal(value.cpu(), saved["student"]["decoder." + name])
               for name, value in coordinates):
        raise ValueError("Warm-start Student decoder contract changed")
    learned = {
        name: {key.removeprefix(name + "."): tensor
               for key, tensor in saved["student"].items() if key.startswith(name + ".")}
        for name in ("encoder", "gripper")
    }
    student.load_learned_state(learned)
    return {"source": str(path.resolve()), "source_sha256": digest(path),
            "old_teacher": old_identity["teacher_sha256"],
            "new_teacher": identity["teacher_sha256"],
            "inherited": ["encoder", "gripper"],
            "fresh": ["optimizer", "replay", "physics", "difficulty", "rng"]}


@torch.no_grad()
def teacher_labels(teacher, bank, history, task, command, future, clip, frame, gate):
    if isinstance(teacher, CVAECommandLatentTeacher):
        _, _, latent = teacher.encode_posterior(history, task, command, future, sample=False)
    else:
        _, latent = teacher.encode(command, future)
    motion = teacher.decoder(history, task, command, latent)
    return latent, torch.cat(
        (motion[..., :-1], bank.reference_jaw(clip, frame, gate).to(motion)), -1
    )


def imitation_loss(student, batch, *, phase_metrics=False, latent_weight=0.1, motion_only=False):
    latent, motion, _ = student(batch["history"], batch["task"], batch["command"])
    width = student.decoder.action_upper - student.decoder.action_lower
    error = (motion - batch["teacher_motion"]) / width
    terms = {
        group: error[:, list(indices)].square().mean() for group, indices in ACTION_GROUPS.items()
    }
    terms["action"] = torch.stack([terms[k] for k in ("leg", "wheel", "arm")]).mean()
    terms["latent"] = (latent - batch["teacher_latent"]).square().mean()
    total = terms["action"] + latent_weight * terms["latent"]
    if not motion_only:
        total = total + terms["jaw"]
    if phase_metrics:
        per_action = sum(error[:, list(ACTION_GROUPS[k])].square().mean(-1)
                         for k in ("leg", "wheel", "arm")) / 3
        per_latent = (latent - batch["teacher_latent"]).square().mean(-1)
        per_jaw = error[:, -1].square()
        if "turn_entry" in batch:
            rows = batch["turn_entry"]
            count = rows.sum().clamp_min(1)
            terms["turn_entry_action"] = (per_action.detach() * rows).sum() / count
            terms["turn_entry_latent"] = (per_latent.detach() * rows).sum() / count
        if "recovery_source" in batch:
            per_leg = error[:, list(ACTION_GROUPS["leg"])].square().mean(-1)
            for code, name in ((2, "ordinary"), (3, "gait_window"), (4, "teacher_recovery")):
                rows = batch["recovery_source"] == code
                count = rows.sum().clamp_min(1)
                for key, value in (("leg", per_leg), ("latent", per_latent), ("action", per_action)):
                    terms[f"{name}_{key}"] = (value.detach() * rows).sum() / count
        if "data_pool" in batch:
            for i, name in enumerate(("normal", "disturbed", "online")):
                mask = batch["data_pool"] == i
                for key, value in (("action", per_action), ("latent", per_latent)):
                    terms[f"{name}_{key}"] = (value.detach() * mask).sum() / mask.sum().clamp_min(1)
        if "expert_sample" in batch:
            expert = batch["expert_sample"]
            for source, rows in (("expert", expert), ("online", ~expert)):
                count = rows.sum()
                for label, value in (("action", per_action), ("latent", per_latent), ("jaw", per_jaw)):
                    terms[f"{source}_{label}"] = (value.detach() * rows).sum() / count.clamp_min(1)
        if "anchor_sample" in batch:
            mask = batch["anchor_sample"]
            per_total = per_action + latent_weight * per_latent
            if not motion_only:
                per_total = per_total + per_jaw
            denominator = mask.sum().clamp_min(1)
            terms["anchor_loss"] = (per_total.detach() * mask).sum() / denominator
            physical_square = (motion.detach() - batch["teacher_motion"]).square()
            for group in ("leg", "wheel", "arm"):
                group_square = physical_square[:, list(ACTION_GROUPS[group])].mean(-1)
                terms[f"anchor_{group}_rmse"] = ((group_square * mask).sum() / denominator).sqrt()
            terms["anchor_latent_mse"] = (per_latent.detach() * mask).sum() / denominator
            terms["online_loss"] = (per_total.detach() * ~mask).sum() / (~mask).sum().clamp_min(1)
        for stage in range(-1, 8):
            mask = batch["phase"] == stage
            count = mask.sum()
            for label, value in (("action", per_action), ("latent", per_latent), ("jaw", per_jaw)):
                terms[f"phase_{stage}_{label}_sum"] = (value.detach() * mask).sum()
            terms[f"phase_{stage}_count"] = count
    return total, terms


def select_motor(teacher_motion, student_motion, teacher_rows, spec):
    # Discrete selection per environment. Labels remain the queried expert targets.
    motion = torch.where(teacher_rows[:, None], teacher_motion, student_motion)
    return motion_to_motor23(motion, spec)


class DaggerReplay:
    """CPU ring of valid online labels and their actual behavior commands."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.clock = 0
        self.data = {}

    @property
    def size(self):
        return min(self.clock, self.capacity)

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.data.values())

    def add(self, batch):
        count = len(batch["history"])
        if not count:
            return
        if count > self.capacity:
            self.clock += count - self.capacity
            batch = {k: v[-self.capacity :] for k, v in batch.items()}
            count = self.capacity
        if not self.data:
            self.data = {k: v.new_empty((self.capacity, *v.shape[1:])) for k, v in batch.items()}
        rows = torch.arange(self.clock, self.clock + count) % self.capacity
        for k, v in batch.items():
            self.data[k][rows] = v
        self.clock += count

    METADATA = {"phase": -1, "target": -1, "event_offsets": -2147483648,
                "grasp_window": False, "lift_window": False, "release_window": False}

    def migrate_metadata(self):
        if not self.data or "phase" in self.data:
            return
        for key, fill in self.METADATA.items():
            shape = (self.capacity, 3) if key == "event_offsets" else (self.capacity,)
            self.data[key] = torch.full(shape, fill)

    def sample(self, count, recent, rng, recent_fraction=0.5, *, grasp_fraction=0.,
               lift_release_fraction=0., anchor=None, anchor_fraction=0.):

        if not self.size:
            raise ValueError("Online replay is empty")
        anchor_count = round(count * anchor_fraction)
        grasp_quota = round(count * grasp_fraction)
        lift_quota = round(count * lift_release_fraction)
        if anchor_count and anchor is None:
            raise ValueError("Anchor sampling requires a loaded Anchor")
        if anchor_count + grasp_quota + lift_quota > count:
            raise ValueError("Rounded sampling quotas exceed batch size")
        recent = max(1, min(recent, self.size))
        extra = []
        stats = {}
        used = torch.empty(0, dtype=torch.long)
        if grasp_fraction or lift_release_fraction:
            for name, mask, quota in (
                ("grasp", self.data["grasp_window"], grasp_quota),
                ("lift_release", self.data["lift_window"] | self.data["release_window"],
                 lift_quota),
            ):
                mask = mask[:self.size].clone()
                mask[used] = False
                candidates = mask.nonzero(as_tuple=True)[0]
                # Share sampling weight among repetitions of the same
                # reference frame and target so frozen frames do not dominate.
                if len(candidates) and quota:
                    clip = self.data["clip"][candidates]
                    target = self.data["target"][candidates]
                    frame = self.data["frame"][candidates]
                    groups = torch.stack((clip, target, frame), -1)
                    _, inv, sizes = torch.unique(groups, dim=0, return_inverse=True, return_counts=True)
                    weight = sizes[inv].float().reciprocal()
                    selected = candidates[torch.multinomial(weight, min(quota, len(candidates)),
                                                            replacement=False, generator=rng)]
                else:
                    selected = candidates[:0]
                used = torch.cat((used, selected))
                extra.append(selected)
                age = (self.clock - 1 - selected) % self.capacity
                stats[name] = {"quota": quota, "count": len(selected), "unique": len(selected),
                               "mean_age": float(age.float().mean()) if len(age) else 0.}
        ordinary = count - anchor_count - len(used)
        fresh = round(ordinary * recent_fraction)
        index = (
            torch.cat(
                (
                    torch.randint(self.clock - recent, self.clock, (fresh,), generator=rng),
                    torch.randint(
                        self.clock - self.size, self.clock, (ordinary - fresh,), generator=rng
                    ),
                )
            )
            % self.capacity
        )
        if extra:
            index = torch.cat((index, *extra))
        batch = {k: v[index] for k, v in self.data.items()}
        unique_anchor = 0
        if anchor_count:
            historical, unique_anchor = anchor.sample(anchor_count, rng)
            batch = {k: torch.cat((v, historical[k])) for k, v in batch.items()}
        if anchor is not None:
            batch["anchor_sample"] = torch.arange(count) >= len(index)
        stats.update(anchor_sample_count=anchor_count, anchor_fraction_actual=anchor_count / count,
                     anchor_unique_samples=unique_anchor, online_sample_count=len(index),
                     recent_draws=fresh, full_ring_draws=ordinary - fresh,
                     ordinary_count=ordinary, grasp_quota=grasp_quota,
                     grasp_sample_count=stats.get("grasp", {}).get("count", 0),
                     lift_release_quota=lift_quota,
                     lift_release_sample_count=stats.get("lift_release", {}).get("count", 0))
        self.last_sampling = stats
        return batch

    def state_dict(self):
        return {"clock": self.clock, "data": {k: v[: self.size] for k, v in self.data.items()}}

    def sample_adaptive(self, count, recent, rng, recent_fraction, version, *,
                        turn_entry=None, turn_fraction=0., gait_quota=0, fill_gait_quota=False):
        chronological = torch.arange(self.clock - self.size, self.clock)
        indices = chronological % self.capacity
        eligible = ~self.data["teacher_executed"][indices] & self.data["recoverable_window"][indices]
        if not eligible.any():
            raise RuntimeError("No recoverable Student-only labels in the online ring")
        deviation = self.data["significant_deviation"][indices]
        recent_rows = chronological >= self.clock - recent
        draws = []
        gait_count = 0
        if gait_quota:
            candidates = indices[eligible & self.data["gait_window"][indices]]
            gait_count = min(count, gait_quota, len(candidates))
            draws.append(candidates[torch.randperm(len(candidates), generator=rng)[:gait_count]])
            if fill_gait_quota and gait_count < gait_quota:
                if not gait_count:
                    raise RuntimeError("Persistent Recovery Replay requires actual gait-window labels")
                draws.append(candidates[torch.randint(gait_count, (gait_quota - gait_count,), generator=rng)])
                gait_count = gait_quota
            count -= gait_count
        fresh = round(count * recent_fraction)
        preferred_draws = 0
        priority = turn_entry[indices] & eligible if turn_fraction else eligible & False
        for number, mask in ((fresh, recent_rows & eligible), (count - fresh, eligible)):
            if not mask.any():
                mask = eligible
            quota = round(number * turn_fraction)
            if quota:
                preferred = indices[mask & priority]
                if not len(preferred):
                    preferred = indices[priority]
                if len(preferred):
                    draws.append(preferred[torch.randint(len(preferred), (quota,), generator=rng)])
                    number -= quota
                    preferred_draws += quota
            hard = indices[mask & deviation]
            stressed = number // 2 if len(hard) else 0
            ordinary = indices[mask]
            if stressed:
                draws.append(hard[torch.randint(len(hard), (stressed,), generator=rng)])
            draws.append(ordinary[torch.randint(len(ordinary), (number - stressed,), generator=rng)])
        index = torch.cat(draws)
        self.last_sampling = dict(online_sample_count=len(index),
                                  recent_draws=int((((self.clock - 1 - index) % self.capacity) < recent).sum()),
                                  deviation_fraction=float(self.data["significant_deviation"][index].float().mean()),
                                  mean_policy_age=float((version - self.data["policy_version"][index]).float().mean()),
                                  by_target=self.data["target"][index].bincount(minlength=4).tolist())
        batch = {key: value[index] for key, value in self.data.items()}
        if gait_quota:
            batch["gait_sample"] = torch.arange(len(index)) < gait_count
        if turn_fraction:
            batch["turn_entry"] = turn_entry[index]
            self.last_sampling["turn_entry_reserved"] = preferred_draws
            self.last_sampling["turn_entry_sample_count"] = int(batch["turn_entry"].sum())
        return batch

    def load_state_dict(self, state):
        self.clock = state["clock"]
        if any(len(v) != self.size for v in state["data"].values()):
            raise ValueError("Replay capacity/state differs")
        self.data = {
            k: v.new_empty((self.capacity, *v.shape[1:])) for k, v in state["data"].items()
        }
        for k, v in state["data"].items():
            self.data[k][: self.size].copy_(v)


class AnchorReplay:
    """Fixed CPU copy of the effective rows from a verified online replay."""

    def __init__(self, data, *, balanced=False, copy=True):
        self._data = {key: value.detach().cpu().clone() for key, value in data.items()} if copy else data
        if not self.size or any(len(value) != self.size for value in self._data.values()):
            raise ValueError("Anchor requires a nonempty, aligned replay")
        self.groups = []
        if balanced:
            targets, phases = (self._data[key] for key in ("target", "phase"))
            for target in targets.unique().tolist():
                rows = (targets == target).nonzero().flatten()
                self.groups.append([rows[phases[rows] == phase] for phase in phases[rows].unique().tolist()])

    @property
    def size(self):
        return len(self._data["history"])

    @property
    def bytes(self):
        return sum(value.numel() * value.element_size() for value in self._data.values())

    @property
    def fields(self):
        return {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for key, value in self._data.items()}

    def sample(self, count, rng):
        if self.groups:
            slots = (torch.arange(count) + torch.randint(len(self.groups), (), generator=rng)) % len(self.groups)
            parts = []
            for target, phases in enumerate(self.groups):
                number = int((slots == target).sum())
                draw = torch.randint(len(phases), (number,), generator=rng)
                for phase, rows in enumerate(phases):
                    n = int((draw == phase).sum())
                    parts.append(rows[torch.randint(len(rows), (n,), generator=rng)])
            index = torch.cat(parts)
        else:
            index = torch.randint(self.size, (count,), generator=rng)
        return {key: value[index] for key, value in self._data.items()}, len(index.unique())

    @classmethod
    def create(cls, replay, output, source, iteration, contract, *, bank=None):
        data = replay.state_dict()["data"]
        audit = {}
        if bank is not None:
            from supermimic.sugarv2.tracking_validity import finite_rows

            clip, frame, target, phase = (data[key] for key in ("clip", "frame", "target", "phase"))
            if not ((clip >= 0) & (clip < len(contract["references"]))).all():
                raise ValueError("Anchor replay contains a clip outside the ordered training catalogue")
            valid = (~data["teacher_executed"] & data["recoverable_window"]
                     & (frame >= 0) & (frame < bank.length[clip])
                     & (target >= 0) & (target < bank.ball_count[clip]) & (phase >= 0) & (phase < 8))
            for start in range(0, len(clip), 4096):
                rows = slice(start, start + 4096)
                valid[rows] &= finite_rows(*(data[key][rows] for key in (
                    "history", "task", "command", "teacher_latent", "teacher_motion", "tracking")))
            audit = {"source_rows": len(clip), "discarded_rows": int((~valid).sum()),
                     "by_target_phase": (target[valid] * 8 + phase[valid]).bincount(minlength=32).reshape(4, 8).tolist(),
                     "training_clips": clip[valid].unique().tolist()}
            data = {key: value[valid] for key, value in data.items()}
        anchor = cls(data, balanced=bank is not None, copy=bank is None)
        output = Path(output).resolve()
        path = output / "anchor_replay.pt"
        manifest_path = output / "anchor_manifest.json"
        if path.exists() or manifest_path.exists():
            raise FileExistsError("An Anchor already exists in this run")
        temporary = path.with_suffix(".tmp")
        torch.save(anchor._data, temporary)
        temporary.replace(path)
        manifest = {
            "source_checkpoint": str(Path(source).resolve()),
            "source_sha256": digest(source),
            "source_teacher_sha256": contract["identity"]["teacher_sha256"],
            "identity": contract["identity"],
            "references": contract["references"],
            "pool": contract["pool"],
            "iteration": iteration,
            "size": anchor.size,
            "fields": anchor.fields,
            "data_sha256": digest(path),
            "data_file": path.name,
            "selection": contract.get("gait_anchor"),
            "audit": audit,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        reference = {"manifest": str(manifest_path), "sha256": digest(manifest_path)}
        return anchor, reference

    @classmethod
    def load(cls, reference, contract, replay):
        manifest_path = Path(reference["manifest"])
        if digest(manifest_path) != reference["sha256"]:
            raise ValueError("Anchor manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text())
        for key in ("identity", "references", "pool"):
            if manifest[key] != json.loads(json.dumps(contract[key])):
                raise ValueError(f"Anchor {key} mismatch")
        if manifest["source_teacher_sha256"] != contract["identity"]["teacher_sha256"]:
            raise ValueError("Anchor Teacher mismatch")
        path = manifest_path.parent / manifest["data_file"]
        if digest(path) != manifest["data_sha256"]:
            raise ValueError("Anchor data hash mismatch")
        if manifest.get("selection") != contract.get("gait_anchor"):
            raise ValueError("Anchor selection contract mismatch")
        anchor = cls(torch.load(path, map_location="cpu", weights_only=True, mmap=True),
                     balanced=bool(manifest.get("selection")), copy=False)
        if anchor.size != manifest["size"] or anchor.fields != manifest["fields"]:
            raise ValueError("Anchor fields or size mismatch")
        online = replay.state_dict()["data"]
        if set(online) != set(anchor._data) or any(
            value.dtype != online[key].dtype or value.shape[1:] != online[key].shape[1:]
            for key, value in anchor._data.items()
        ):
            raise ValueError("Anchor and online replay fields differ")
        return anchor
