"""Independent dense inverse dynamics and native PD playback of diagonal-gait candidates."""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant

root=Path(__file__).parent
_,p=build_plant()
m,d=p.model,p.data
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
pairs=json.load(open(root/"diagonal_wall_entry_plan.json"))
up=np.tile([0.,0.,1.],(4,1))
lo=np.maximum(p.command_limits[:,0],p.offset-1.30)
hi=np.minimum(p.command_limits[:,1],p.offset+1.30)
scratch=mj.MjData(m)

def sample(z,t):
    T=z["T"];cum=np.r_[0,np.cumsum(T)];t=np.clip(t,0,cum[-1])
    i=min(np.searchsorted(cum[1:],t,side="right"),len(T)-1)
    get=lambda k:z[f"p{i}_{k}"]
    Q,V,A,Am,Fs,Fm=(get(k) for k in ("Q","V","A","Am","Fs","Fm"))
    h=T[i]/(Q.shape[1]-1)
    k=min(int((t-cum[i])/h),Q.shape[1]-2)
    s=np.clip((t-cum[i])/h-k,0,1)
    q,v,a=poly(Q[:,k],V[:,k]*SV,A[:,k]*SA,Am[:,k]*SA,A[:,k+1]*SA,h,s,tree.integrate_num)
    q=q[[0,1,2,6,3,4,5,*range(7,19)]]
    F=(2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    return q,v,a,F,i

def task_info(prefix,phase):
    if prefix in ("diagonal_wall_fl_rr","diagonal_wall_fr_rl"):
        i=0 if prefix.endswith("fl_rr") else 1
        edge=pairs["edges"][i]
        current=edge["end"] if phase==2 else edge["start"]
        return np.asarray(current["contact_normals"]), pairs["swing_pairs"][i] if phase==1 else []
    return up, specs[phase]["swing"]

def ref(prefix,z,t):
    q,v,a,F,phase=sample(z,t)
    normal,swing=task_info(prefix,phase)
    scratch.qpos[:19]=q
    scratch.qvel[:18]=v
    mj.mj_forward(m,scratch)
    scratch.qacc[:18]=a
    load=np.zeros(m.nv)
    mj.mj_rne(m,scratch,1,load)
    j=np.zeros((3,m.nv))
    slips=[]
    for i,g in enumerate(p.foot):
        point=scratch.geom_xpos[g]-p.radius[i]*normal[i]
        mj.mj_jac(m,scratch,j,None,point,m.geom_bodyid[g])
        load-=j.T@F[i]
        if i not in swing: slips.append(float(np.linalg.norm(j[:,:18]@v)))
    tau=load[6:18]
    target=q[7:]+(tau+p.kd*v[6:])/p.kp
    fn=np.sum(F*normal,axis=1)
    mu=np.where(normal[:,2]>.5,p.friction[1],p.friction[2])
    cone=np.linalg.norm(F-fn[:,None]*normal,axis=1)-mu*fn
    return dict(q=q,v=v,F=F,target=target,residual=load[:6],tau=tau,slips=slips,cone=cone,normal=fn,
                points=scratch.geom_xpos[p.foot].copy(),phase=phase,swing=swing)

results={}
for prefix in ("diagonal_gait","paired_wall_approach","diagonal_wall_fl_rr","diagonal_wall_fr_rl"):
    z=np.load(root/f"{prefix}_candidate.npz")
    if "approach" in prefix or prefix=="diagonal_gait":specs=json.load(open(root/f"{prefix}_contacts.json"))
    ts=np.r_[np.arange(0,sum(z["T"]),.004),sum(z["T"])]
    refs=[ref(prefix,z,t) for t in ts]
    feet=np.array([r["points"] for r in refs])
    swing_groups=[]
    for i in sorted(set(r["phase"] for r in refs)):
        r0=next(r for r in refs if r["phase"]==i)
        if not r0["swing"]:continue
        arr=feet[np.array([r["phase"]==i for r in refs])]
        swing_groups.append({"phase":int(i),"swing_legs":r0["swing"],"peak_height_above_floor_m":(arr[:,r0["swing"],2].max(axis=0)-p.radius[r0["swing"]]).tolist()})
    dense={
        "duration_s":float(ts[-1]),
        "forward_m":float(refs[-1]["q"][0]-refs[0]["q"][0]),
        "max_linear_speed_mps":float(max(np.linalg.norm(r["v"][:3]) for r in refs)),
        "max_base_force_residual_N":float(max(np.linalg.norm(r["residual"][:3]) for r in refs)),
        "max_base_moment_residual_Nm":float(max(np.linalg.norm(r["residual"][3:]) for r in refs)),
        "p95_base_force_residual_N":float(np.percentile([np.linalg.norm(r["residual"][:3]) for r in refs],95)),
        "max_torque_ratio":float(max(np.max(np.abs(r["tau"])/p.torque_bounds[:,1]) for r in refs)),
        "max_command_excess_rad":float(max(max(0,np.max(lo-r["target"]),np.max(r["target"]-hi)) for r in refs)),
        "max_friction_excess_N":float(max(max(0,r["cone"].max()) for r in refs)),
        "max_support_point_speed_mps":float(max(max(r["slips"],default=0) for r in refs)),
        "swing_phases":swing_groups,
    }
    # Independent geometric collision test of the dense prescribed poses.
    forbidden=0
    for r in refs:
        p.place(r["q"])
        forbidden+=bool(p.contacts()[2])
    dense["forbidden_dense_frames"]=int(forbidden)
    results[prefix]={"dense":dense}
    print(prefix,dense,flush=True)
    if prefix not in ("diagonal_gait","paired_wall_approach"):continue
    p.place(refs[0]["q"])
    trace=[]
    for t in np.arange(-.30,sum(z["T"])+.40,.02):
        r=ref(prefix,z,max(0,t))
        bad=p.step(np.clip(r["target"],lo,hi))
        ground,wall_load,_=p.contacts()
        frame=dict(t=float(t),pose=d.qpos[:19].tolist(),ground=ground.tolist(),wall=wall_load.tolist(),forbidden=bad,
                   tracking_error_m=float(np.linalg.norm(d.qpos[:3]-r["q"][:3])))
        trace.append(frame)
        if bad or d.qpos[2]<.17:break
    physical={"duration_s":len(trace)*.02,"actual_forward_m":float(trace[-1]["pose"][0]-refs[0]["q"][0]),"last_forbidden":trace[-1]["forbidden"],"fell":bool(trace[-1]["pose"][2]<.17),"max_base_error_m":max(r["tracking_error_m"] for r in trace),"completed":bool(trace[-1]["t"]>=sum(z["T"]))}
    results[prefix].update(physical=physical,rows=trace)
    print("Physical",prefix,physical,flush=True)
(root/"diagonal_gait_audit.json").write_text(json.dumps(results,indent=2))
