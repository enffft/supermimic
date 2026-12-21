"""Whole-body inverse-dynamics QP on the actual MuJoCo state, position targets only."""
import gzip
import json
from pathlib import Path
import mujoco as mj
import numpy as np
import osqp
from scipy import sparse
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.transition import Transition
from supermimic.push_elevator.contact_planning.configuration import rotation

root = Path(__file__).parent
_, p = build_plant()
m, d = p.model, p.data
tree = RigidBodyTree((root / "go2_compiled_tree.xml").read_text())
edge = Transition.from_dict(json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))["edges"][22])
z = np.load(root / "second_swing_actual_candidate.npz")
dur = z["T"]
cum = np.r_[0, np.cumsum(dur)]
frame = json.load(gzip.open("results/go2_contact_planning_v1/trajectories/physical_execution.json.gz"))["frames"][2600]
lo = np.maximum(p.command_limits[:, 0], p.offset - 1.30)
hi = np.minimum(p.command_limits[:, 1], p.offset + 1.30)
ref_data = mj.MjData(m)
scale = np.r_[np.full(18, 20.), np.full(12, 80.)]
eye = np.eye(30)

def reference(t):
    t = min(t, cum[-1])
    phase = min(np.searchsorted(cum[1:], t, side="right"), 2)
    get = lambda k: z[f"p{phase}_{k}"]
    Q, V, A, Am, Fs, Fm = (get(k) for k in ("Q", "V", "A", "Am", "Fs", "Fm"))
    h = dur[phase] / (Q.shape[1] - 1)
    k = min(int((t-cum[phase])/h), Q.shape[1]-2)
    s = np.clip((t-cum[phase])/h-k, 0, 1)
    q,v,a = poly(Q[:,k], V[:,k]*SV, A[:,k]*SA, Am[:,k]*SA, A[:,k+1]*SA, h, s, tree.integrate_num)
    q = q[[0,1,2,6,3,4,5,*range(7,19)]]
    F = (2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    ref_data.qpos[:19] = q
    ref_data.qvel[:18] = v
    mj.mj_forward(m, ref_data)
    return phase, q, v, a, F, ref_data.geom_xpos[p.foot].copy()

def jac_at(data, point, body):
    j, jd = np.zeros((3,m.nv)),np.zeros((3,m.nv))
    mj.mj_jac(m,data,j,None,point,body)
    mj.mj_jacDot(m,data,jd,None,point,body)
    return j[:,:18],jd[:,:18]@data.qvel[:18]

def control(t, gain, foot_weight):
    phase,q,v,a,F,feet = reference(t)
    normal = edge.start.contact_normals if phase < 2 else edge.end.contact_normals
    vel = d.qvel[:18].copy()
    pose_error = np.r_[q[:3]-d.qpos[:3], (rotation(d.qpos).inv()*rotation(q)).as_rotvec(), q[7:]-d.qpos[7:19]]
    kp = np.r_[np.full(3, 100.),np.full(3, 100.),np.full(12, 70.)]*gain
    kd = 2*np.sqrt(kp)
    desired = np.clip(a+kp*pose_error+kd*(v-vel),-100,100)
    # Penalize task-space tracking error, while keeping the exact free-base equations as constraints.
    W = np.r_[np.full(6,2.),np.full(12,.22)]
    rows = [np.column_stack((np.diag(W),np.zeros((18,12))))]
    targets = [desired*W]
    force_weight = .055
    rows.append(eye[18:]*force_weight)
    targets.append(F.ravel()*force_weight)
    M = np.zeros((m.nv,m.nv))
    mj.mj_fullM(m,d,M)
    dyn = np.column_stack((M[:18,:18],np.zeros((18,12))))
    bias = d.qfrc_bias[:18]-d.qfrc_passive[:18]
    constraints, lower, upper = [],[],[]
    force_ground,force_wall,_ = p.contacts()
    gaps = (d.geom_xpos[p.foot]*normal).sum(axis=1)-p.radius
    for i,g in enumerate(p.foot):
        b = m.geom_bodyid[g]
        n = normal[i]
        contact_ref = phase!=1 or i!=edge.swing_leg
        # A nominally moving foot does not generate a force before landing.
        measured = force_ground[i] if n[2]>.5 else force_wall[i]
        active = contact_ref and (gaps[i] < .006 or measured>.25)
        pivot = d.geom_xpos[g]-p.radius[i]*n
        j,jdv=jac_at(d,pivot,b)
        dyn[:,18+3*i:21+3*i] = -j.T
        jcenter,jdcv=jac_at(d,d.geom_xpos[g],b)
        jr,jdr=jac_at(ref_data,feet[i],b)
        desired_foot = jr@a+jdr+gain*160*(feet[i]-d.geom_xpos[g])+2*np.sqrt(gain*160)*(jr@v-jcenter@vel)
        # For a stance foot keep the contact/material point nearly stationary; for a swing foot track the centre.
        if active:
            desired_foot = gain*180*(feet[i]-d.geom_xpos[g])-2*np.sqrt(gain*180)*(j@vel)
            weight = foot_weight
            jtask, jbias = j, jdv
        else:
            weight = foot_weight*.75
            jtask,jbias = jcenter,jdcv
        rows.append(weight*np.column_stack((jtask,np.zeros((3,12)))))
        targets.append(weight*(np.clip(desired_foot,-35,35)-jbias))
        S = eye[18+3*i:21+3*i]
        constraints.append(S)
        lower.extend([-140.]*3 if active else [0.]*3)
        upper.extend([140.]*3 if active else [0.]*3)
        if active:
            mu=(p.friction[1] if n[2]>.5 else p.friction[2])*.90
            tang=(np.array([1.,0,0]),np.array([0,1.,0])) if n[2]>.5 else (np.array([0,1.,0]),np.array([0,0,1.]))
            constraints.append(np.array([n@S,*[(mu*n+s1*tang[0]+s2*tang[1])@S for s1,s2 in ((1,1),(1,-1),(-1,1),(-1,-1))]]))
            lower.extend([0.]*5);upper.extend([170.,*([np.inf]*4)])
    # PD target must be able to realize the computed joint torque at the present state.
    torque_lo = np.maximum(p.torque_bounds[:,0], p.kp*(lo-d.qpos[7:19])-p.kd*vel[6:])
    torque_hi = np.minimum(p.torque_bounds[:,1], p.kp*(hi-d.qpos[7:19])-p.kd*vel[6:])
    if np.any(torque_lo>torque_hi):
        return None
    constraints.append(dyn)
    lower.extend(np.r_[-bias[:6],torque_lo-bias[6:]])
    upper.extend(np.r_[-bias[:6],torque_hi-bias[6:]])
    constraints.append(eye[:18])
    lower.extend([-140.]*18);upper.extend([140.]*18)
    J=np.vstack(rows)*scale
    target=np.concatenate(targets)
    matrix=np.vstack(constraints)*scale
    qp=osqp.OSQP()
    qp.setup(P=sparse.csc_matrix(J.T@J+1e-3*np.eye(30)),q=-J.T@target,A=sparse.csc_matrix(matrix),l=np.array(lower),u=np.array(upper),verbose=False,eps_abs=1e-4,eps_rel=1e-4,max_iter=1500,polishing=True)
    sol=qp.solve()
    if sol.info.status_val not in (1,2):
        return None
    x=sol.x*scale
    tau=(dyn@x+bias)[6:]
    command=np.clip(d.qpos[7:19]+(tau+p.kd*vel[6:])/p.kp,lo,hi)
    return command, q, F, x[18:].reshape(4,3)

results={}
for label,rate,gain,weight in (("wbc50",50,1.,4.),("wbc250",250,1.,4.),("wbc250_strong",250,2.,6.)):
    p.place(np.asarray(frame["pose"]))
    d.qvel[:18]=frame["velocity"]
    mj.mj_forward(m,d)
    dt=1/rate
    nsub=round(dt/m.opt.timestep)
    trace=[]
    failed=None
    for step in range(round((cum[-1]+5)/dt)):
        t=step*dt
        ans=control(t,gain,weight)
        if ans is None:
            failed="QP infeasible"
            break
        target,q,F,Fsol=ans
        d.ctrl[:]=target[p.order]
        collisions=set()
        for _ in range(nsub):
            mj.mj_step(m,d)
            collisions.update(p.contacts()[2])
        mj.mj_forward(m,d)
        ground,wall,bad=p.contacts()
        collisions.update(bad)
        row={"t":t,"qpos":d.qpos[:19].tolist(),"qvel":d.qvel[:18].tolist(),"target":target.tolist(),"ground":ground.tolist(),"wall":wall.tolist(),"collision":sorted(collisions),"base_error_m":float(np.linalg.norm(d.qpos[:3]-q[:3])),"orientation_error_deg":float(np.degrees((rotation(q).inv()*rotation(d.qpos)).magnitude())),"feet":d.geom_xpos[p.foot].tolist(),"planned_force_N":F.tolist(),"qp_force_N":Fsol.tolist()}
        trace.append(row)
        if collisions or d.qpos[2]<.17:
            failed="collision" if collisions else "fall"
            break
    stable=[min(r["wall"][:2])>=2.5 and min(r["ground"][2:])>=2.5 and not r["collision"] and np.linalg.norm(r["qvel"][:3])<.1 and np.linalg.norm(r["qvel"][3:6])<.45 for r in trace]
    streak=best=0
    for valid in stable:
        streak=streak+1 if valid else 0
        best=max(best,streak)
    result={"rate_hz":rate,"duration_s":len(trace)*dt,"failure":failed,"dual_four_support_s":sum(min(r["wall"][:2])>=2.5 and min(r["ground"][2:])>=2.5 for r in trace)*dt,"longest_stable_s":best*dt,"terminal":trace[-1] if trace else None}
    results[label]={"summary":result,"rows":trace}
    print(label,{k:v for k,v in result.items() if k!="terminal"},flush=True)
(root/"whole_body_feedback.json").write_text(json.dumps(results,indent=2))
