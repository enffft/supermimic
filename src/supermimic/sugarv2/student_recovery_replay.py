"""Bounded, checkpointed supervision indexed by the physical Failure RSI state."""

import json
from pathlib import Path

import torch

from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.dynamic_reference import TASK
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.tracking_validity import finite_rows

RECOVERY_REPLAY_CONTRACT = {
    "version": 1, "capacity": 128, "rows_per_case": 768, "active": 8,
    "quota": 256, "mastered_quota": 32, "first_swing_fraction": .30,
    "mastery_passes": 2, "online_collection_interval": 256,
    "batch_mix": [614, 410, 384, 256, 256, 128],
}
METADATA = {"target": "ball_index", "clip": "reference_clip", "frame": "reference_frame"}
REPLAY_FIELDS = (*LABEL_SHAPES, *METADATA)
VALIDATION_EXAMPLES = {730481, 730578, 730744}


def validate_snapshot(case, catalogue, forbidden):
    clip, frame, target, phase = (case[key] for key in ("clip", "frame", "target", "phase"))
    if not 0 <= clip < len(catalogue):
        raise ValueError("Recovery snapshot clip out of range")
    layout = catalogue[clip]
    if layout["split"] != "train" or layout["episode_id"] in forbidden:
        raise ValueError("Recovery Replay requires a training-only physical state")
    snap = case["snapshot"]
    if (case.get("episode", layout["episode_id"]) != layout["episode_id"]
            or int(snap["reference"][0]) != clip or int(snap["frame"][0]) != frame
            or int(snap["gate"][0, TASK]) != target or not 0 <= phase < 8
            or not 0 <= target < 4 or not bool(snap["history_ready"][0])):
        raise ValueError("Recovery snapshot provenance differs from the physical state")
    if not all(value.shape[0] == 1 and value.isfinite().all() for value in snap.values()):
        raise ValueError("Invalid physical recovery snapshot")


def same_snapshot(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


class RecoveryReplay:
    """Keep whole case trajectories separate from the online rings."""

    def __init__(self, catalogue, validation_ids, seed):
        self.catalogue = catalogue
        self.forbidden = set(validation_ids) | VALIDATION_EXAMPLES
        self.rng = torch.Generator().manual_seed(seed)
        self.cases = {}
        self.index = {}
        self.panel = []
        self.controls = []
        self.import_reference = None
        self.evictions = 0
        self.admissions = 0
        self.boundary = None

    def _trajectory(self, case, rows, source):
        label_keys = (*LABEL_SHAPES, *METADATA)
        data = {key: rows[METADATA.get(key, key)] for key in label_keys}
        n = len(data["history"])
        first = rows["first_swing"]
        if (any(value.shape != (n, *LABEL_SHAPES.get(key, ())) or value.dtype !=
                (torch.long if key in ("phase", *METADATA) else torch.float32)
                for key, value in data.items()) or first.shape != (n,) or first.dtype != torch.bool
                or not finite_rows(*(data[key] for key in LABEL_SHAPES if key != "phase")).all() or rows["source"].shape != (n,)
                or not (rows["source"] == source).all() or rows["teacher_recoverable"].shape != (n,)
                or not rows["teacher_recoverable"].all()
                or not (rows["snapshot_id"] == case["id"]).all()
                or not (data["target"] == case["target"]).all()
                or not (data["clip"] == case["clip"]).all()
                or not ((case["frame"] <= data["frame"]) & (data["frame"] <= case["turn_last"])).all()
                or not ((data["phase"] >= 0) & (data["phase"] < 8)).all()
                or len(data["frame"].unique()) != n):
            raise ValueError("Invalid recovery supervision or row provenance")
        return data | {"first_swing": first}

    def _index(self, case_id):
        item = self.cases[case_id]
        self.index[case_id] = [rows["first_swing"].nonzero().flatten() for rows in item["trajectories"]]

    def add(self, case_id, rsi_entry, case, rows, *, cohort="online", active=False):
        if case_id in self.cases:
            return False
        validate_snapshot(case, self.catalogue, self.forbidden)
        if not same_snapshot(case["snapshot"], rsi_entry["snapshot"]):
            return False  # Near-duplicate RSI hits cannot authenticate a different trajectory.
        if case["direction"] not in (-1, 1) or not 0 < case["turn_last"] - case["frame"] < 300:
            raise ValueError("Invalid rotation case window")
        trajectories = [self._trajectory(case, data, source) for source, data in enumerate(rows)]
        if (len(trajectories) != 2 or sum(len(x["history"]) for x in trajectories) >
                RECOVERY_REPLAY_CONTRACT["rows_per_case"]):
            raise ValueError("Recovery case exceeds its two-trajectory budget")
        teacher = trajectories[0]
        if (len(teacher["frame"]) != case["turn_last"] - case["frame"] + 1
                or not len(teacher["first_swing"].nonzero()) or not
                torch.equal(teacher["frame"], torch.arange(case["frame"], case["turn_last"] + 1))):
            raise ValueError("Recovery case needs a complete verified Teacher window and first swing")
        for key, field in (("teacher_latent", "first_z"), ("teacher_motion", "first_motion"),
                           ("command", "first_command")):
            torch.testing.assert_close(teacher[key][:1], case[field], rtol=0,
                                       atol=1e-6 if key == "command" else 5e-5)
        if active and sum(item["status"] == "active" for item in self.cases.values()) >= RECOVERY_REPLAY_CONTRACT["active"]:
            raise ValueError("Too many initial Active cases")
        if len(self.cases) >= RECOVERY_REPLAY_CONTRACT["capacity"]:
            # Unpracticed Pending cases can rotate out. Keep repeat failures
            # queued and protect the fixed evaluation panel and every Active case.
            replaceable = [i for i, item in self.cases.items() if i not in self.panel
                           and item["status"] == "pending" and item["recovery_attempts"] == 0]
            if not replaceable:
                replaceable = [i for i, item in self.cases.items() if i not in self.panel
                               and item["status"] == "mastered"]
            if not replaceable:
                return False
            def rank(i):
                other = self.cases[i]
                group = (other["case"]["target"], other["case"]["direction"])
                crowding = sum((j["case"]["target"], j["case"]["direction"]) == group
                               for j in self.cases.values())
                return (-crowding, other["admission"])
            victim = min(replaceable, key=rank)
            del self.cases[victim], self.index[victim]
            self.evictions += 1
        self.admissions += 1
        self.cases[case_id] = {
            "failure_rsi_id": case_id, "case": case, "cohort": cohort, "admission": self.admissions,
            "status": "active" if active else "pending", "trajectories": trajectories,
            "drawn": [torch.zeros(len(x["history"]), dtype=torch.bool) for x in trajectories],
            "total_supervised_draws": 0, "teacher_draws": 0, "student_draws": 0,
            "first_swing_draws": 0, "optimization_updates_with_case": 0,
            "recovery_attempts": 0, "recovery_successes": 0, "pass_streak": 0,
            "last_evaluation": None,
        }
        self._index(case_id)
        return True

    def _apportion(self, ids, count):
        if not ids or not count:
            return []
        order = torch.randperm(len(ids), generator=self.rng).tolist()
        return [(ids[i], count // len(ids) + (rank < count % len(ids)))
                for rank, i in enumerate(order) if count // len(ids) or rank < count % len(ids)]

    def sample(self):
        active, mastered = ([i for i, item in self.cases.items() if item["status"] == group]
                            for group in ("active", "mastered"))
        if not active and not mastered:
            raise RuntimeError("No validated Recovery Replay supervision")
        cfg = RECOVERY_REPLAY_CONTRACT
        history_quota = (cfg["mastered_quota"] if active else cfg["quota"]) if mastered else 0
        draws, tokens = [], []
        for case_id, count in (self._apportion(active, cfg["quota"] - history_quota)
                               + self._apportion(mastered, history_quota)):
            item = self.cases[case_id]
            sources = [i for i, rows in enumerate(item["trajectories"]) if len(rows["history"])]
            for source, quota in self._apportion(sources, count):
                rows = item["trajectories"][source]
                first = self.index[case_id][source]
                n = round(cfg["first_swing_fraction"] * quota) if len(first) else 0
                indices = torch.randint(len(rows["history"]), (quota,), generator=self.rng)
                if n:
                    indices[:n] = first[torch.randint(len(first), (n,), generator=self.rng)]
                draws.append({key: rows[key][indices] for key in REPLAY_FIELDS})
                tokens.append((case_id, source, indices))
        return {key: torch.cat([row[key] for row in draws]) for key in REPLAY_FIELDS}, tokens

    def commit(self, tokens):
        """Count rows only after their optimizer step succeeds."""
        summary = {}
        for case_id, source, indices in tokens:
            item = self.cases[case_id]
            if case_id not in summary:
                item["optimization_updates_with_case"] += 1
                summary[case_id] = {"teacher": 0, "student": 0, "first_swing": 0}
            item["drawn"][source][indices] = True
            name = ("teacher", "student")[source]
            first = int(item["trajectories"][source]["first_swing"][indices].sum())
            item[f"{name}_draws"] += len(indices)
            item["total_supervised_draws"] += len(indices)
            item["first_swing_draws"] += first
            summary[case_id][name] += len(indices)
            summary[case_id]["first_swing"] += first
        return summary

    def record_evaluations(self, iteration, evaluated, *, boundary):
        if boundary and self.boundary == iteration:
            raise ValueError("Recovery case boundary already evaluated")
        for case_id, metrics in evaluated.items():
            item = self.cases[case_id]
            item["last_evaluation"] = {"iteration": iteration, **metrics}
            if not boundary:
                continue
            ok = metrics["completed"] and metrics["first_swing_success"]
            item["recovery_attempts"] += 1
            item["recovery_successes"] += int(ok)
            item["pass_streak"] = item["pass_streak"] + 1 if ok else 0
            if item["status"] == "active" and item["pass_streak"] >= RECOVERY_REPLAY_CONTRACT["mastery_passes"]:
                item["status"] = "mastered"
            elif item["status"] == "mastered" and not ok:
                item["status"] = "pending"
        if not boundary:
            return
        active = [item for item in self.cases.values() if item["status"] == "active"]
        pending = [item for item in self.cases.values() if item["status"] == "pending"]
        while len(active) < RECOVERY_REPLAY_CONTRACT["active"] and pending:
            represented = {(item["case"]["target"], item["case"]["direction"]) for item in active}
            pick = max(pending, key=lambda item: (
                item["recovery_attempts"] > 0 and item["pass_streak"] == 0,
                (item["case"]["target"], item["case"]["direction"]) not in represented,
                -item["admission"]))
            pending = [item for item in pending if item is not pick]
            pick["status"] = "active"
            pick["pass_streak"] = 0
            active.append(pick)
        self.boundary = iteration

    def report(self, rsi):
        result = {}
        for i, item in self.cases.items():
            case = item["case"]
            entry = rsi.entries[1].get(i)
            result[i] = {key: value for key, value in item.items()
                         if key not in ("case", "drawn", "trajectories")} | {
                "source_snapshot_id": case["id"], "layout": self.catalogue[case["clip"]]["episode_id"],
                "ball_index": case["target"], "phase": case["phase"], "direction": case["direction"],
                "reference_clip": case["clip"], "reference_frame": case["frame"],
                "rows": [len(rows["history"]) for rows in item["trajectories"]],
                "unique_supervised_rows": sum(int(seen.sum()) for seen in item["drawn"]),
                "rsi": {key: entry[key] for key in ("starts", "results", "failures")} if entry else None,
            }
        return {"cases": result, "panel": self.panel, "admissions": self.admissions,
                "evictions": self.evictions, "last_boundary": self.boundary}

    def state_dict(self):
        return {key: getattr(self, key) for key in ("cases", "panel", "controls", "import_reference",
                                                   "evictions", "admissions", "boundary")} | {"rng": self.rng.get_state()}

    def load_state_dict(self, state):
        if state.keys() != self.state_dict().keys() or len(state["cases"]) > RECOVERY_REPLAY_CONTRACT["capacity"]:
            raise ValueError("Invalid Recovery Replay checkpoint")
        for key, value in state.items():
            if key != "rng":
                setattr(self, key, value)
        self.rng.set_state(state["rng"])
        self.index.clear()
        for i, item in self.cases.items():
            validate_snapshot(item["case"], self.catalogue, self.forbidden)
            if i != item["failure_rsi_id"]:
                raise ValueError("Recovery Replay Failure RSI ID mismatch")
            self._index(i)
        for item in self.controls:
            validate_snapshot(item["case"], self.catalogue, self.forbidden)


def import_assets(path, replay, rsi, contract, source_path, iteration):
    from supermimic.sugarv2.student_rsi import STUDENT_RSI_CONTRACT

    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    source_sha = digest(source_path)
    if (data["version"] != 1 or data["historical_iteration"] != iteration or
            data["historical_sha256"] != source_sha or data["student_rsi_contract"] != STUDENT_RSI_CONTRACT
            or any(data[key] != contract[key] for key in ("identity", "references", "pool"))):
        raise ValueError("Recovery assets are incompatible with the complete resume state")
    if len(data["initial"]) != RECOVERY_REPLAY_CONTRACT["active"] or len(data["controls"]) != 4:
        raise ValueError("Recovery assets need eight paired cases and four controls")
    anchor = data["anchor"]
    manifest_path = Path(anchor["manifest"])
    if digest(manifest_path) != anchor["sha256"]:
        raise ValueError("Fixed Anchor manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest["source_sha256"] != source_sha or manifest["iteration"] != iteration:
        raise ValueError("Fixed Anchor must originate from the same complete recovery resume")

    entries = data["failure_entries"]
    if len(entries) > 2048:
        raise ValueError("Failure RSI import exceeds the original physical inventory contract")
    for item in data["initial"]:
        case = item["case"]
        if not same_snapshot(case["snapshot"], entries[case["id"]]["snapshot"]):
            raise ValueError("Initial recovery case differs from archived Failure RSI")
        historical, teacher = item["historical"], item["teacher"]
        if (not teacher["completed"] or not teacher["first_swing_success"]
                or (historical["completed"] and historical["first_swing_success"])):
            raise ValueError("An initial case did not pass paired physical screening")
        serial = rsi.import_failure(case["id"], entries[case["id"]])
        if serial is None or not replay.add(serial, rsi.entries[1][serial], case, item["rows"],
                                           cohort=item["cohort"], active=True):
            raise ValueError("Unable to link initial recovery case to its exact Failure RSI state")
        replay.panel.append(serial)
    for item in data["controls"]:
        validate_snapshot(item["case"], replay.catalogue, replay.forbidden)
        if item["case"]["clip"] in {x["case"]["clip"] for x in replay.cases.values()}:
            raise ValueError("An evaluation control also appears in Recovery Replay")
    replay.controls = data["controls"]
    fixed = {item["case"]["id"] for item in data["initial"]}
    for original_id, entry in entries.items():
        if original_id not in fixed:
            validate_snapshot(entry, replay.catalogue, replay.forbidden)
            rsi.import_failure(original_id, entry)
    rsi.refresh()
    replay.import_reference = {"path": str(path.resolve()), "sha256": digest(path),
                               "failure_sha256": data["failure_sha256"],
                               "failure_iteration": data["failure_iteration"],
                               "imported_failure_states": len(rsi.entries[1])}
    return anchor
