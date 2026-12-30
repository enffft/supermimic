"""Isolated physical recovery with original and measured-state local references."""

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import dataclass
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from supermimic.sugarv2.ball_task import reference_joints
from supermimic.sugarv2.command_latent import ACTION_GROUPS, ObservationHistory
from supermimic.sugarv2.command_latent_data import digest
from supermimic.sugarv2.command_latent_rollout import restore, restore_reward
from supermimic.sugarv2.dynamic_execution import motion_to_motor23
from supermimic.sugarv2.dynamic_reference import (
    ASSIST_ACTIVE, ATTACHED, COMMAND, GRASP_END, IMPACT, JOINTS, LIFT, PLACE, PLACED,
    RECOVER, REF_BALL, REF_TCP, RELEASE, RELEASED, ROOT, TASK, TOOL, TCP_VEL, VELOCITIES,
)
from supermimic.sugarv2.learned_dynamics_data import write_json
from supermimic.sugarv2.student_dagger_train import (
    healthy, open_lane, packed_inputs, physical_snapshot, query_teacher, save_atomic, tracking_offsets,
)
from supermimic.sugarv2.student_rsi import support_pair, turning
from supermimic.sugarv2.tracking_control import reference_gripper_motion
from supermimic.sugarv2.tracking_reward import ReferenceTrackingReward
from supermimic.sugarv2.tracking_rsi import phases
from supermimic.sugarv2.tracking_validity import PhysicsMonitor, finite_rows

PLANNER_CONFIG = Path("experiments/m1_motion_generation/20261228_causal_multiball/causal.yaml")
BRANCH_HORIZON = 1500
BRANCH_BATCH = 2


@dataclass
class LocalReference:
    frames: torch.Tensor
    events: torch.Tensor
    lift_caps: torch.Tensor
    turn_ends: torch.Tensor
    scene: torch.Tensor
    join: int
    prefix: int
    timing: dict


def clip_id(job):
    return int(job["snapshot"]["reference"][0])


def stripped(job):
    return {k: v for k, v in job["snapshot"].items() if k != "audit_warmstart"}


def restore_jobs(lane, jobs, history, reward, clips):
    snaps = [stripped(job) for job in jobs]
    merged = {k: torch.cat([s[k] for s in snaps]) for k in snaps[0]}
    merged["reference"] = torch.tensor(clips, dtype=torch.long)
    restore(lane, lane.rows, merged, history=history)
    restore_reward(reward, lane.rows, merged)
    lane.controls.copy_(merged["controls"])
    lane.io.write_control(lane.controls)
    actual = physical_snapshot(lane, history, reward, lane.rows) | {"end_reason": lane.end_reason}
    for k, value in merged.items():
        torch.testing.assert_close(actual[k], value, rtol=0, atol=1e-6)
    if "audit_warmstart" in jobs[0]["snapshot"]:
        torch.from_numpy(lane.backend._warm_view).copy_(
            torch.cat([job["snapshot"]["audit_warmstart"] for job in jobs]))


def plan_from_lane(lane, index, job, planner):
    from tools.ball_collection.state_conditioned_reference import PlanningStart

    source = int(lane.reference[index])
    bank = lane.bank
    frame = int(lane.frame[index])
    count = int(bank.ball_count[source])
    state = lane.state()[index].numpy()
    gate = lane.gate[index]
    target = int(gate[TASK])
    ball = int(bank.order[source, target])
    holding, place, released = [bool(gate[k]) for k in (ASSIST_ACTIVE, PLACE, RELEASED)]
    sensed = job.get("contacts")
    contacts = (sensed[0] if isinstance(sensed, torch.Tensor)
                else lane.wheel_ground_contacts[index]).numpy()
    q, qd = lane.qpos[index, lane.robot_q].numpy(), lane.qvel[index, lane.robot_v].numpy()
    ball_positions = lane.qpos[index, lane.ball_q].numpy()
    ball_velocities = lane.qvel[index, lane.ball_v].numpy()
    start = PlanningStart(state[:13], q, qd, np.r_[lane.tcp[index].numpy(), state[TOOL]],
                          state[TCP_VEL], contacts, ball_positions, ball_velocities, target,
                          ball, holding, place, released)
    floor = bank.signature[1]
    current_scene = deepcopy(bank.records[source]["scene"])
    for i in range(count):
        current_scene["balls"][i]["position"] = ball_positions[i].tolist()
    world = bank.scene[source].clone()
    if not place:
        ball_error = float((torch.from_numpy(ball_positions[ball])-world[ball]).norm())
        if ball_error > .045 or np.linalg.norm(ball_velocities[ball]) > .14:
            raise ValueError("moving_or_displaced_ball_requires_new_grasp_template")
        world[ball] = torch.from_numpy(ball_positions[ball])
    marks = bank.events[source, target].tolist()
    boundary = int(bank.basket_turn_ends[source,target])
    left = frame + 8
    if holding and place:
        boundary_live = boundary >= frame
        right = min(marks[RELEASE]-32, boundary-6 if boundary_live else marks[RELEASE]-32)
        if right < left:
            right = marks[RELEASE]-12
    elif released and place:
        right = marks[RECOVER]-4
    else:
        right = marks[IMPACT]-32
        if right < left:
            right = marks[IMPACT]-8
    if left > right:
        raise ValueError("remaining_phase_has_no_safe_splice")
    frames = bank.frames[bank.offset[source]:bank.offset[source]+bank.length[source]].clone()
    candidates = torch.arange(left, right+1)
    ref = frames[candidates]
    # Choose a smooth runway or stopped entry with modest planned velocities.
    costs = (ref[:, 7:10].norm(dim=-1) + .35*ref[:, 10:13].norm(dim=-1)
             + .025*(right-candidates)/(right-left+1)
             + .85*(ref[:,:3]-torch.from_numpy(state[:3])).norm(dim=-1))
    order = candidates[costs.argsort()].tolist()
    # Keep obstacle semantics from the original generation, using physical balls.
    remaining = [int(i) for i in bank.order[source,target:count].tolist() if not (holding and i == ball)]
    obstacles = [(ball_positions[i,:2], .22) for i in remaining if ball_positions[i,2] < floor+.13]
    basket_center = np.asarray(current_scene["basket_pose"][:2])
    # The existing placement/withdrawal tail owns collision checks near the opening.
    if np.linalg.norm(state[:2] - basket_center) >= .68 and np.linalg.norm(frames[order[0],:2].numpy()-basket_center) >= .68:
        obstacles.append((basket_center,.64))
    planner_obstacles = obstacles
    last_error = None
    considered = []
    for join in order:
        if considered and min(abs(join-x) for x in considered) < 16:
            continue
        if len(considered) >= 2:
            break
        considered.append(join)
        endpoint = frames[join].numpy()
        try:
            # Navigation uses circles; contact synthesis uses separate arrays.
            prefix, timing = planner.build(start, {"root": endpoint[ROOT], "joints": endpoint[JOINTS],
                "velocities": endpoint[VELOCITIES], "tcp": endpoint[REF_TCP], "command": endpoint[COMMAND]},
                current_scene, planner_obstacles)
        except ValueError as error:
            last_error = error
            continue
        length = len(prefix["base_pos"])
        qp, qv = reference_joints(prefix, slice(None), length)
        qv[:,-2:] = prefix["gripper_qd"]
        roots = np.column_stack((prefix["base_pos"],prefix["base_quat"],prefix["base_lin_vel"],
                                 prefix["base_ang_vel"]))
        packed = torch.from_numpy(np.column_stack((roots,qp,qv,prefix["grasp_center_pose_actual_world"],
                   prefix["ball_reference_positions"][:,ball],prefix["object_attached_reference"][:,ball],
                   prefix["base_command_body"])).astype(np.float32))
        # Match quaternion representatives at the seam without changing the rotations.
        if packed[0,3:7].dot(torch.from_numpy(start.root[3:7])) < 0:
            packed[:,3:7].mul_(-1)
        for field in (slice(3,7),slice(64,68)):
            for k in range(1,len(packed)):
                if packed[k,field].dot(packed[k-1,field]) < 0:
                    packed[k,field].mul_(-1)
        torch.testing.assert_close(packed[0,ROOT], torch.from_numpy(start.root), rtol=0, atol=1e-5)
        torch.testing.assert_close(packed[0,VELOCITIES], torch.from_numpy(start.joint_velocity), rtol=0, atol=1e-5)
        if not torch.isfinite(packed).all():
            raise ValueError("nonfinite_local_reference")
        delta = frame + length - 1 - join
        def remap(values):
            old = values.clone()
            upcoming = old >= join
            return torch.where(upcoming, old+delta, old)
        timing["seam_max_q_without_wheels"] = float(
            (packed[-1,JOINTS][bank.positions]-frames[join,JOINTS][bank.positions]).abs().max())
        timing["first_velocity_max_difference"] = float((packed[0,ROOT][7:]-torch.from_numpy(start.root[7:])).abs().max())
        return LocalReference(torch.cat((frames[:frame],packed,frames[join+1:])),
                              remap(bank.events[source]),remap(bank.lift_caps[source]),
                              remap(bank.basket_turn_ends[source]),world,join,length,timing)
    raise last_error or ValueError("no_valid_reference_candidate")


def branch_bank(original, clips, references):
    bank = copy(original)
    packs = []
    for clip, ref in zip(clips, references, strict=True):
        start = original.offset[clip]
        packs.append(ref.frames if ref else original.frames[start:start+original.length[clip]])
    bank.frames = torch.cat(packs)
    bank.length = torch.tensor([len(p) for p in packs],dtype=torch.long)
    bank.offset = torch.cat((torch.zeros(1,dtype=torch.long), bank.length.cumsum(0)[:-1]))
    for key, field in (("events","events"),("lift_caps","lift_caps"),("basket_turn_ends","turn_ends"),("scene","scene")):
        setattr(bank,key,torch.stack([getattr(r,field) if r else getattr(original,key)[c]
                                     for c,r in zip(clips,references,strict=True)]))
    for key in ("order","release_points","ball_count"):
        setattr(bank,key,getattr(original,key)[clips])
    for key in ("paths","records"):
        setattr(bank,key,[getattr(original,key)[c] for c in clips])
    return bank


@torch.inference_mode()
def execute_recovery(args, lane, teacher, jobs, clips, references, *, student=None):
    base_bank = lane.bank
    lane.bank = bank = branch_bank(base_bank, clips, references)
    history = ObservationHistory(lane.count)
    reward = ReferenceTrackingReward(lane)
    restore_jobs(lane,jobs,history,reward,list(range(lane.count)))
    monitor = PhysicsMonitor(lane)
    live = torch.ones(lane.count,dtype=torch.bool)
    bad = torch.zeros_like(live)
    grasped, placed, switched, finished = (torch.zeros_like(live) for _ in range(4))
    held, released = lane.gate[:,PLACE].bool().clone(), lane.gate[:,RELEASED].bool().clone()
    pair = torch.full_like(lane.rows,-1)
    last_pair = pair.clone()
    pair_age = torch.zeros_like(pair)
    changes, ticks, elapsed = (torch.zeros_like(pair) for _ in range(3))
    first_diagonal = torch.full_like(pair, -1)
    sums = torch.zeros(lane.count)
    last_tilt = torch.zeros(lane.count)
    last_error = tracking_offsets(bank,lane.state(),lane.reference,lane.frame)
    saved = [[] for _ in jobs]
    timer = perf_counter()
    start_label = None
    plan_progress = torch.zeros_like(pair)
    try:
        for t in range(args.horizon):
            state, clip, frame, gate, inputs = packed_inputs(lane,history,args.device,host=True)
            if student is None:
                z, motion = query_teacher(teacher,bank,tuple(v.to(args.device) for v in inputs),clip,frame,gate)
            else:
                z, motion, _ = student(*(v.to(args.device) for v in inputs[:3]))
                z, motion = z.cpu(), reference_gripper_motion(motion.cpu(), bank, clip, frame, gate)
            if t == 0:
                start_label = {"command":inputs[2].tolist(),"motion":motion.tolist(),"latent":z.tolist(),
                               "history_sha256": [hash_history(v) for v in inputs[0]]}
            valid = finite_rows(*inputs,z,motion) & healthy(lane,state)
            active = live & valid
            spin = active & turning(inputs[2])
            actual = support_pair(lane.wheel_ground_contacts)
            pair_age = torch.where(actual==pair,pair_age+1,1)
            established = spin & (pair_age==3) & (actual>=0)
            first_diagonal = torch.where(established & (first_diagonal < 0), t, first_diagonal)
            changes += (established & (last_pair>=0) & (actual != last_pair)).long()
            last_pair = torch.where(established,actual,last_pair)
            pair = actual
            ticks += spin
            sums += torch.where(spin,(state[:,12]-inputs[2][:,2]).square(),0.)
            error = tracking_offsets(bank,state,clip,frame)
            last_error = torch.where(active[:,None],error,last_error)
            tilt = (1 - 2*state[:,4:6].square().sum(-1)).clamp(-1,1).acos()
            last_tilt = torch.where(active,tilt,last_tilt)
            before = monitor.before()
            motor = motion_to_motor23(torch.where(valid[:,None],motion,teacher.decoder.action_center.cpu()),
                                     bank.execution_spec)
            following, _, done, switch, events, _ = lane.step(motor)
            warning, reset = monitor.after(before)
            valid &= healthy(lane,following) & ~warning & ~reset
            active &= valid & ~events[0] & (~done | events[-1])
            bad |= live & ~valid
            grasped |= active & events[1]
            placed |= active & events[3]
            switched |= active & switch
            finished |= active & events[-1]
            elapsed += live
            plan_progress = torch.where(active,frame,plan_progress)
            # A recovery must hit the real downstream task event.
            success = torch.where(held, (placed | released) & (switched | finished), grasped)
            if student is None and t % 2 == 0 and getattr(args,"save_supervision",False):
                phase = phases(bank,clip,frame,gate)
                for i in active.nonzero().flatten().tolist():
                    saved[i].append({"history":inputs[0][i].clone(),"task":inputs[1][i].clone(),
                                     "command":inputs[2][i].clone(),"teacher_latent":z[i].clone(),
                                     "teacher_motion":motion[i].clone(),"target":gate[i,TASK].clone(),
                                     "phase":phase[i].clone(),"frame":frame[i].clone(),
                                     "executed_motor":motor[i].clone()})
            stopping = live & (~valid | done | success)
            for j in stopping.nonzero().flatten().tolist():
                if not success[j]:
                    jobs[j]["last_branch_end_reason"] = int(lane.end_reason[j])
            live &= ~stopping
            if not live.any():
                break
            if stopping.any():
                rows = stopping.nonzero().flatten()
                lane.reset(rows,reference=rows,frame=torch.zeros_like(rows),jitter=False)
                history.reset(rows)
        results = []
        for i in range(len(jobs)):
            ok = bool(success[i] and not bad[i])
            results.append({"success":ok,"invalid":bool(bad[i]),"grasp_and_lift":bool(grasped[i]),
                "placement":bool(placed[i]),"next_task":bool(switched[i]),"episode_completed":bool(finished[i]),
                "spin_steps":int(ticks[i]),"alternations":int(changes[i]),
                "yaw_rate_rmse":float((sums[i]/max(1,int(ticks[i]))).sqrt()) if ticks[i] else None,
                "first_diagonal_support_tick":int(first_diagonal[i]) if first_diagonal[i]>=0 else None,
                "tilt_rad_last":float(last_tilt[i]),
                "xy_yaw_tcp_last":last_error[i].tolist(),"reference_frame_last":int(plan_progress[i]),
                "elapsed_ticks":int(elapsed[i]),"end_reason":jobs[i].pop("last_branch_end_reason",None),
                "initial_label":{k:v[i] for k,v in start_label.items()},"seconds_batch":perf_counter()-timer})
        return results,saved
    finally:
        lane.bank = base_bank


def hash_history(array):
    from hashlib import sha256
    return sha256(array.contiguous().numpy()).hexdigest()


def make_planner(bank):
    from tools.ball_collection.dynamic_bank import apply_reference_overrides, read_config, ROOT
    from tools.ball_collection.state_conditioned_reference import BridgePlanner

    config = read_config(PLANNER_CONFIG)
    baseline = apply_reference_overrides(read_config(ROOT/config["baseline"]), config.get("reference_overrides", {}))
    baseline["contact"]["scheduler"] = "causal"
    scene = deepcopy(bank.records[0]["scene"])
    for i in range(len(scene["balls"]), 4):
        scene["balls"].append({"id": i, "position": [40.+i, -40., .035], "radius": bank.radius})
    return BridgePlanner(scene, baseline, {k: list(v) for k,v in ACTION_GROUPS.items()})


def plan_jobs(lane, jobs, clips, planner):
    restore_jobs(lane, jobs, ObservationHistory(lane.count), ReferenceTrackingReward(lane), clips)
    references, rows = [], []
    for i, job in enumerate(jobs):
        start = perf_counter()
        try:
            ref = plan_from_lane(lane, i, job, planner)
            rows.append({"planned": True, "geometry_pass": True, "join": ref.join,
                         "prefix": ref.prefix, "timing": ref.timing, "seconds": perf_counter()-start})
            references.append(ref)
        except ValueError as error:
            rows.append({"planned": False, "geometry_pass": False, "failure": str(error),
                         "seconds": perf_counter()-start})
            references.append(None)
    return references, rows


def recovery_gate(observations):
    severe = [r for r in observations if r["class"] == "severe"]
    original = sum(r["original"]["success"] for r in severe)
    replanned = sum(bool(r["replanned"] and r["replanned"]["success"]) for r in severe)
    gained = sum(not r["original"]["success"] and bool(r["replanned"] and r["replanned"]["success"])
                 for r in severe)
    lost = sum(r["original"]["success"] and not (r["replanned"] and r["replanned"]["success"])
               for r in severe)
    discordant = gained + lost
    exact = min(1., 2*sum(comb(discordant,j) for j in range(min(gained,lost)+1))/2**discordant)
    controls = [r for r in observations if r["class"] != "severe"]
    return {"severe": len(severe), "original": original, "replanned": replanned, "gained": gained,
            "lost": lost, "exact_p": exact, "control_original": sum(r["original"]["success"] for r in controls),
            "control_replanned": sum(bool(r["replanned"] and r["replanned"]["success"]) for r in controls),
            "original_first": original+gained, "original_first_exact_p": min(1., 2. / 2**gained),
            "gate": gained > lost and exact < .05}


def planner_contract(args):
    inputs = (PLANNER_CONFIG, *[Path("tools/ball_collection")/name for name in (
        "state_conditioned_reference.py", "synthesis.py", "contact_planner.py")])
    return {"planner": {str(path): digest(path) for path in inputs},
            "controller_sha256": digest(args.controller), "teacher_sha256": digest(args.teacher),
            "horizon": getattr(args, "horizon", BRANCH_HORIZON)}


class ReplannedRecovery:
    """Run bounded fallback batches on a separate lane and admit results on the trainer thread."""

    def __init__(self, args, original, catalog, teacher):
        self.args = copy(args)
        self.args.horizon = BRANCH_HORIZON
        self.args.save_supervision = True
        self.args.cpus = args.cpus[-2:]
        self.original, self.catalog, self.teacher = original, catalog, teacher
        self.output = args.output / "replanned_recovery"
        self.output.mkdir()
        self.future = None
        self.jobs = []
        self.serial = 0
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replanned-recovery")

    def submit(self, jobs):
        if self.future is None and jobs:
            self.jobs = jobs[:BRANCH_BATCH]
            self.future = self.worker.submit(self.run, self.jobs)

    @torch.inference_mode()
    def run(self, jobs):
        begin = perf_counter()
        selected = sorted({j["clip"] for j in jobs})
        subset = [self.catalog[i] for i in selected]
        with closing(open_lane(self.args, self.original, subset, self.output/"lane.xml", BRANCH_BATCH)) as lane:
            outcomes = self.recover(lane, jobs, {value: i for i,value in enumerate(selected)})
        return outcomes, perf_counter()-begin

    def recover(self, lane, jobs, clips_by_id):
        padded = [dict(job) for job in (jobs * BRANCH_BATCH)[:BRANCH_BATCH]]
        clips = [clips_by_id[j["clip"]] for j in padded]
        original, original_rows = execute_recovery(self.args, lane, self.teacher, padded, clips, [None]*BRANCH_BATCH)
        failed = [i for i in range(len(jobs)) if not original[i]["success"]]
        outcomes = [(original[i], None, None, {}, original_rows[i]) for i in range(len(jobs))]
        if failed:
            retry = [dict(job) for job in ([padded[i] for i in failed]*BRANCH_BATCH)[:BRANCH_BATCH]]
            retry_clips = [clips_by_id[j["clip"]] for j in retry]
            refs, plan = plan_jobs(lane, retry, retry_clips, make_planner(lane.bank))
            if any(r is not None for r in refs):
                after, rows = execute_recovery(self.args, lane, self.teacher, retry, retry_clips, refs)
            else:
                after, rows = [None]*BRANCH_BATCH, [[] for _ in retry]
            for slot, i in enumerate(failed):
                revised = after[slot] if refs[slot] is not None else None
                if revised is not None:
                    assert revised["initial_label"]["history_sha256"] == original[i]["initial_label"]["history_sha256"]
                outcomes[i] = original[i], revised, refs[slot], plan[slot], rows[slot]
        return outcomes

    def poll(self, correction, starts):
        if self.future is None or not self.future.done():
            return {}
        outcomes, seconds = self.future.result()
        summary = []
        for job, (original, revised, ref, planning, rows) in zip(self.jobs, outcomes, strict=True):
            self.serial += 1
            reference_id = -(self.serial+1) if ref is not None else job["clip"]
            accepted = original["success"] or bool(revised and revised["success"])
            # Replanning-only starts require an alternate command schedule. Keep
            # them outside the physical reset distribution used by the Student.
            serial = starts.teacher_result(job, True) if original["success"] else None
            if accepted and rows:
                labels = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
                n = len(rows)
                labels.update(clip=torch.full((n,),job["clip"]), reference_id=torch.full((n,),reference_id),
                              episode=torch.full((n,),-self.serial))
                correction.add_verified(labels,teacher_executed=True,source=2 if ref else 1,
                                        rsi_id=serial if serial is not None else -1,failure_type=3)
                if ref is not None:
                    save_atomic(self.output/f"reference_{self.serial:07d}.pt",
                                {"snapshot":job["snapshot"], "frames":ref.frames, "events":ref.events,
                                 "lift_caps":ref.lift_caps, "turn_ends":ref.turn_ends, "scene":ref.scene,
                                 "join":ref.join, "prefix":ref.prefix})
            summary.append({"serial":self.serial, "clip":job["clip"], "frame":job["frame"],
                            "target":job["target"], "phase":job["phase"], "trigger":job["trigger"],
                            "plan":planning, "original_success":original["success"],
                            "replanned_success":bool(revised and revised["success"]),
                            "original_ticks":original["elapsed_ticks"],
                            "replanned_ticks":revised["elapsed_ticks"] if revised else 0,
                            "supervised_rows":len(rows) if accepted else 0,
                            "reference_id":reference_id, "failure_rsi_id":serial})
        self.future, self.jobs = None, []
        return {"seconds":seconds, "cases":summary}

    def state_dict(self):
        return {"serial":self.serial, "jobs":self.jobs}

    def load_state_dict(self, saved):
        if saved:
            self.serial, self.jobs = saved["serial"], saved["jobs"]

    def close(self):
        self.worker.shutdown()
        if self.future is not None:
            self.future.result()


@torch.inference_mode()
def compare(args, original, catalogue, teacher):
    jobs = torch.load(args.output/"snapshots.pt",map_location="cpu",mmap=True,weights_only=True)
    selected = sorted({clip_id(job) for job in jobs})
    remap = {c:i for i,c in enumerate(selected)}
    subset = [catalogue[i] for i in selected]
    observations, attempts = [], []
    size=8
    args.save_supervision = True
    with closing(open_lane(args,original,subset,args.output/"paired.xml",size)) as lane:
        planner = make_planner(lane.bank)
        for offset in range(0,len(jobs),size):
            real = jobs[offset:offset+size]
            window = [dict(job) for job in (real+[real[-1]]*(size-len(real)))]
            clips=[remap[clip_id(job)] for job in window]
            unaltered,_=execute_recovery(args,lane,teacher,window,clips,[None]*size)
            references, diagnostics = plan_jobs(lane, window, clips, planner)
            references[len(real):] = [None]*(size-len(real))
            if any(ref is not None for ref in references):
                replanned, trajectories=execute_recovery(args,lane,teacher,window,clips,references)
            else:
                replanned,trajectories=[None]*size,[[]]*size
            for i,job in enumerate(real):
                after = replanned[i] if references[i] is not None else None
                if after is not None:
                    assert after["initial_label"]["history_sha256"] == unaltered[i]["initial_label"]["history_sha256"]
                observations.append({k:v for k,v in job.items() if k not in ("snapshot","contacts")} |
                                    {"index":offset+i,"original":unaltered[i],
                                     "replanned":after,"plan":diagnostics[i]})
                if after and after["success"]:
                    attempts.append({"index":offset+i,"case":job["case"],"clip":clip_id(job),
                        "snapshot":job["snapshot"],"reference_frames":references[i].frames,
                        "events":references[i].events,"rows":trajectories[i],"result":after})
            write_json(args.output/"paired_recovery.json",observations)
            print("paired",len(observations),"planned",sum(r["plan"]["planned"] for r in observations),
                  "physically_recovered",len(attempts),flush=True)
    torch.save(attempts,args.output/"verified_replanned.pt")
    write_json(args.output/"gate.json", recovery_gate(observations) | {
        "contract": planner_contract(args), "paired_sha256":digest(args.output/"paired_recovery.json")})
