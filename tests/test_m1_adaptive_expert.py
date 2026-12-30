from types import SimpleNamespace

import pytest
import torch

from supermimic.sugarv2.student_adaptive_expert import CorrectionReplay, LABELS, update
from supermimic.sugarv2.adaptive_expert_recovery import recovery_gate
from supermimic.sugarv2.student_dagger_alignment import LABEL_SHAPES
from supermimic.sugarv2.student_recovery_replay import validate_snapshot
from supermimic.sugarv2.student_dagger import imitation_loss


def labels(n=4):
    base = {k: torch.zeros(n, *shape) for k,shape in LABEL_SHAPES.items()}
    return base | {"phase":torch.zeros(n,dtype=torch.long),"target":torch.zeros(n,dtype=torch.long),
                   "frame":torch.arange(n),"clip":torch.zeros(n,dtype=torch.long)}


def online(n=4):
    return labels(n) | {"teacher_executed":torch.zeros(n,dtype=torch.bool),
                        "recoverable_window":torch.ones(n,dtype=torch.bool),
                        "significant_deviation":torch.zeros(n,dtype=torch.bool),
                        "tracking":torch.zeros(n,3),"gait_window":torch.zeros(n,dtype=torch.bool),
                        "executed_motor":torch.zeros(n,23)}


def test_verified_rows_survive_online_overwrite_and_round_trip():
    catalogue = [{"episode_id":730001}]
    store = CorrectionReplay(8,catalogue)
    store.add(online(8))
    recovered = labels(3)
    recovered["teacher_motion"].fill_(2.)
    store.add_verified(recovered,teacher_executed=True,source=1,rsi_id=77,failure_type=1)
    for _ in range(4):
        store.add(online(8))
    starts = SimpleNamespace(entries=[{},{}])
    draw_rng = torch.Generator().manual_seed(8)
    result = store.draw(50,draw_rng,starts)
    assert store.last_sampling["correction_sources"] == [8,3,0]
    assert int((result["teacher_motion"][:,0]==2.).sum())==3
    assert torch.all(store.data["rsi_id"][8:11]==77)
    assert store.data["teacher_executed"][8:11].all()
    assert not store.data["has_executed_motor"][8:11].any()
    restored = CorrectionReplay(8,catalogue)
    restored.load_state_dict(store.state_dict())
    draw_rng.manual_seed(87)
    a = store.draw(8,draw_rng,starts)
    draw_rng.manual_seed(87)
    b = restored.draw(8,draw_rng,starts)
    assert all(torch.equal(a[k],b[k]) for k in LABELS)
    assert restored.last_sampling == store.last_sampling


def test_unsafe_and_wrong_source_rows_are_excluded():
    replay = CorrectionReplay(8,[{"episode_id":730001}])
    data = online(8)
    data["tracking"][0,0]=.6
    data["teacher_executed"][1]=True
    data["recoverable_window"][2]=False
    replay.add(data)
    assert replay.draw(20,torch.Generator().manual_seed(2),SimpleNamespace(entries=[{},{}]))["phase"].numel()==5
    bad = labels(2)
    bad["teacher_latent"][0,0] = torch.nan
    with pytest.raises(ValueError):
        replay.add_verified(bad,teacher_executed=True,source=1,rsi_id=0)
    with pytest.raises(ValueError):
        replay.add_verified(labels(2),teacher_executed=False,source=2,rsi_id=0)
    case = {"clip":0,"frame":0,"target":0,"phase":0,"snapshot":{}}
    with pytest.raises(ValueError, match="training-only"):
        validate_snapshot(case,[{"split":"validation","episode_id":730481}],{730481})


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(.2))
        self.decoder = SimpleNamespace(action_upper=torch.ones(23),action_lower=-torch.ones(23))

    def forward(self,history,task,command):
        n=len(history)
        return self.bias.expand(n,64), self.bias.expand(n,23), self.bias.expand(n,23)


def test_joint_objective_is_independent_of_row_count():
    foundation = labels(2)
    correction = labels(9)
    correction["teacher_motion"].fill_(1.5)
    correction["teacher_latent"].fill_(.9)
    a,b = Probe(),Probe()
    a_optimizer = torch.optim.SGD(a.parameters(), lr=.01)
    b_optimizer = torch.optim.SGD(b.parameters(), lr=.01)
    manual = .5*imitation_loss(a,foundation,motion_only=True)[0]+.5*imitation_loss(a,correction,motion_only=True)[0]
    manual.backward()
    torch.nn.utils.clip_grad_norm_(a.parameters(),1)
    a_optimizer.step()
    measured = update(b,b_optimizer,list(b.parameters()),foundation,correction,"joint_weighted")
    torch.testing.assert_close(a.bias,b.bias)
    assert measured["optimizer_steps"]==1
    assert update(b,b_optimizer,list(b.parameters()),foundation,correction,"alternating")["optimizer_steps"]==2


def test_replanning_gate_measures_paired_task_recovery_with_failed_plans_in_denominator():
    def outcome(before, after, cohort="severe"):
        return {"class": cohort, "original": {"success": before},
                "replanned": None if after is None else {"success": after}}

    rows = [outcome(False, True)] * 7
    rows += [outcome(False, None), outcome(True, False, "student_near")]
    measurements = recovery_gate(rows)
    assert measurements["gate"]
    assert measurements["severe"] == 8
    assert measurements["original_first"] == 7
    assert measurements["control_original"] == 1
    assert measurements["control_replanned"] == 0
    assert not recovery_gate(rows[:3])["gate"]
