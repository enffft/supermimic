"""Physical collection and fixed-window scoring for persistent Recovery Replay."""

from pathlib import Path

import torch
from audit_m1_student_rotation import reference_turns
from m1_student_local_physics import diagnostic_candidates, rollout
from prepare_m1_recovery_replay import collect_rows, passed

from supermimic.sugarv2.student_recovery_replay import RECOVERY_REPLAY_CONTRACT, same_snapshot


class RecoveryCases:
    def __init__(self, args, original, catalogue, teacher, student, replay, rsi):
        self.args, self.original, self.catalogue = args, original, catalogue
        self.teacher, self.student, self.replay, self.rsi = teacher, student, replay, rsi
        self.recovery = {"steps": args.severe_steps, "xy": args.severe_xy,
                         "orientation": args.severe_orientation, "tcp": args.severe_tcp}
        self.references = [reference_turns(Path(row["path"])) for row in catalogue]
        self.plan = torch.nn.utils.rnn.pad_sequence(
            [contact for _, contact in self.references], batch_first=True)
        self.scene = args.output / "recovery_cases"
        self.scene.mkdir()
        self.excluded = {item["case"]["clip"] for item in replay.controls}

    def collect(self, iteration, jobs, admissions):
        if iteration % RECOVERY_REPLAY_CONTRACT["online_collection_interval"]:
            return None
        exact = {}
        for job, serial in zip(jobs, admissions, strict=True):
            entry = self.rsi.entries[1].get(serial)
            if (entry is not None and job["clip"] not in self.excluded and serial not in self.replay.cases
                    and same_snapshot(job["snapshot"], entry["snapshot"])):
                exact[serial] = entry
        candidates, _ = diagnostic_candidates(exact, self.catalogue, references=self.references,
                                               plan=self.plan)
        if not candidates:
            return None
        cases = self.replay.cases
        case = min(candidates, key=lambda c: (
            sum((x["case"]["target"], x["case"]["direction"]) == (c["target"], c["direction"])
                for x in cases.values()),
            not c["entry"], c["id"]))
        serial = case["id"]
        [result] = collect_rows(self.args, self.original, self.catalogue, [case], self.plan,
                                self.teacher, self.student, self.recovery, self.scene, max_probes=20)
        teacher, student, teachers, students = result
        accepted = bool(passed(teacher) and not passed(student) and self.replay.add(
            serial, exact[serial], case, (teachers, students)))
        return {"failure_rsi_id": serial, "admitted": accepted, "teacher": teacher, "student": student,
                "rows": [len(teachers["history"]), len(students["history"])]}

    def evaluate(self, iteration, folder, *, boundary):
        ids = list(self.replay.panel)
        ids.extend(i for i, item in self.replay.cases.items()
                   if i not in self.replay.panel and item["status"] in ("active", "mastered"))
        records = [self.replay.cases[i] for i in ids] + self.replay.controls
        measured = []
        for start in range(0, len(records), 16):
            chunk = records[start:start + 16]
            results, _ = rollout(self.args, self.original, self.catalogue,
                                 [item["case"] for item in chunk], self.plan, self.teacher,
                                 self.student, self.recovery, folder / f"recovery_{start:02d}.xml")
            measured.extend(result for result, _ in results)
        outcomes = dict(zip(ids, measured[:len(ids)], strict=True))
        self.replay.record_evaluations(iteration, outcomes, boundary=boundary)
        return {"boundary": boundary, "cases": outcomes,
                "controls": [{"id": item["case"]["id"], "cohort": item["cohort"], **metrics}
                             for item, metrics in zip(self.replay.controls, measured[len(ids):], strict=True)]}
