"""AnyTO full-body diagonal trot from stand to stand, using the native Go2 model."""
import argparse
import json
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from anyto import RigidBodyTree, NLP, add_hs_defects, run_ipopt_nlp, fd_vel_acc, SV, SA, SL
from supermimic.push_elevator.contact_planning.plant import build_plant

root = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument("--approach-wall", action="store_true")
parser.add_argument("--paired-wall", action="store_true")
args = parser.parse_args()
if args.paired_wall:
    args.approach_wall=True
output_name = "paired_wall_approach" if args.paired_wall else ("diagonal_wall_approach" if args.approach_wall else "diagonal_gait")
_, plant = build_plant()
m, d = plant.model, plant.data
tree = RigidBodyTree((root / "go2_compiled_tree.xml").read_text())
for joint in range(1, 13):
    tree.set_armature(m.joint(joint).name, m.dof_armature[m.jnt_dofadr[joint]])

def to_any(q):
    return np.asarray(q)[[0,1,2,4,5,6,3,*range(7,19)]]

def make_pose(base, feet, initial, orient=Rotation.identity()):
    pose, ok = plant.ik.qpos(base, orient, feet, initial)
    if not ok.all():
        raise ValueError("IK warm start is outside the leg workspace")
    return pose

# Symmetric standing, with the feet matching the actual sphere radius.
base0 = np.array([-1.8, 0., .31])
pose0 = np.r_[base0, 1.,0.,0.,0., plant.offset]
plant.place(pose0)
feet0 = d.geom_xpos[plant.foot].copy()
feet0[:, 2] = plant.radius
pose0 = make_pose(base0, feet0, plant.offset)
base_end=base0 + np.array([.60,0,0])
feet_end=feet0+np.array([.60,0,0])
pose_end=make_pose(base_end,feet_end,pose0[7:])
if args.approach_wall:
    from supermimic.push_elevator.contact_planning.configuration import ContactConfiguration
    history=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
    first=ContactConfiguration.from_dict(history["edges"][0]["start"])
    last=ContactConfiguration.from_dict(history["edges"][21]["start"])
    if args.paired_wall:
        paired=json.load(open(root/"diagonal_wall_entry_plan.json"))
        last=ContactConfiguration.from_dict(paired["edges"][0]["start"])
    pose0,pose_end=first.pose,last.pose
    base0,base_end=pose0[:3],pose_end[:3]
    feet0=first.contact_positions+plant.radius[:,None]*first.contact_normals
    feet_end=last.contact_positions+plant.radius[:,None]*last.contact_normals
orient0=Rotation.from_quat(pose0[3:7],scalar_first=True)
orient_end=Rotation.from_quat(pose_end[3:7],scalar_first=True)


# Two diagonals alternate. Both moving feet share every swing phase.
groups = ([0,3], [1,2])
phase_specs = []
feet = feet0.copy()
phase_specs.append(dict(label="Stand / unload", swing=[], goals=feet.copy(), end=feet.copy(), T=.30, n=3))
for i, step in enumerate((.12,.24,.24,.24,.24,.12)):
    swing = groups[i % 2]
    dest = feet.copy()
    dest[swing] += (feet_end[swing]-feet0[swing])*(step/.60)
    phase_specs.append(dict(label="Swing "+("FL + RR" if i%2==0 else "FR + RL"),
                            swing=swing, goals=feet.copy(), end=dest.copy(), T=.34, n=5))
    feet = dest
    phase_specs.append(dict(label="Transfer load" if i<5 else "Stop / stand", swing=[],
                            goals=feet.copy(), end=feet.copy(), T=.10 if i<5 else .30, n=2 if i<5 else 3))
assert np.allclose(feet,feet_end)

q,v,a=ca.SX.sym("q",19),ca.SX.sym("v",18),ca.SX.sym("a",18)
force=ca.SX.sym("f",12)
R, pos, frames = tree.sx_frames_fk(q)
fids=[tree.get_frame_id(f"foot{i}") for i in range(4)]
centers=ca.horzcat(*[frames[fid] for fid in fids])
jac=[tree.sx_frame_jacobian_lwa(R,pos,frames[fid],fid) for fid in fids]
rnea=tree.sx_rnea(q,v,a)
dv=ca.SX.sym("dv",18)
integ=ca.Function("integ",[q,dv],[tree.sx_integrate(q,dv)])
generalized=ca.SX.zeros(18)
point_vel=[]
for i in range(4):
    off=ca.DM([0.,0.,-plant.radius[i]])
    fi=force[3*i:3*i+3]
    generalized+=jac[i].T@ca.vertcat(fi, ca.cross(off,fi))
    point_vel.append(jac[i][:3,:]@v+ca.cross(jac[i][3:,:]@v,off))
residual=rnea-generalized
tau=residual[6:]
target=q[7:]+(tau+ca.DM(plant.kd)*v[6:])/ca.DM(plant.kp)
target_lo=np.maximum(plant.command_limits[:,0],plant.offset-1.30)
target_hi=np.minimum(plant.command_limits[:,1],plant.offset+1.30)
torque_max=plant.torque_bounds[:,1]*.95
kin=ca.Function("kin",[q],[centers])
# Exact primitive support functions against the floor.
clear=[]
for g in range(m.ngeom):
    body=m.geom_bodyid[g]
    if not tree.exist_frame(m.body(body).name) or not (m.geom_contype[g] or m.geom_conaffinity[g]) or g in plant.foot:
        continue
    frame=tree.frames[tree.get_frame_id(m.body(body).name)]
    fr=R[frame.parent_joint]@ca.DM(frame.R)
    center=pos[frame.parent_joint]+R[frame.parent_joint]@ca.DM(frame.p)+fr@ca.DM(m.geom_pos[g])
    rot=fr@ca.DM(Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix())
    for normal in ([0.,0.,1.],[-1.,0.,0.]) if args.approach_wall else ([0.,0.,1.],):
        direction=rot.T@ca.DM(normal)
        size=m.geom_size[g]
        typ=m.geom_type[g]
        if typ==mj.mjtGeom.mjGEOM_SPHERE:
            extent=size[0]
        elif typ==mj.mjtGeom.mjGEOM_BOX:
            extent=ca.dot(ca.DM(size),ca.sqrt(direction**2+1e-12))
        elif typ==mj.mjtGeom.mjGEOM_CYLINDER:
            extent=size[0]*ca.sqrt(direction[0]**2+direction[1]**2+1e-12)+size[1]*ca.sqrt(direction[2]**2+1e-12)
        else:
            raise ValueError(typ)
        clear.append(ca.dot(ca.DM(normal),center)-extent)
clearance=ca.vertcat(*clear)
nlp=NLP()
phases=[]
total_time=sum(p["T"] for p in phase_specs)
elapsed=0.
for i, spec in enumerate(phase_specs):
    n,T=spec["n"],spec["T"]
    moving=spec["swing"]
    support=[j for j in range(4) if j not in moving]
    goals=spec["goals"]
    anchors=ca.SX.sym("anchors",12)
    rows=[(residual[:6]/SL,0,0),(tau/ca.DM(torque_max),-1,1),
          (target,target_lo,target_hi),(clearance,.006,np.inf),
          (centers[2,:].T-ca.DM(plant.radius),-.0015 if args.approach_wall else -.001,np.inf)]
    if args.approach_wall:
        rows.append((-centers[0,:].T-ca.DM(plant.radius),.001,np.inf))
    for j in support:
        f=force[j*3:j*3+3]
        rows.append((f[2]/SL, .05 if moving else 0., 1.8))
        for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            rows.append(((.90*f[2]+sx*f[0]+sy*f[1])/SL,0,np.inf))
        error=centers[:,j]-anchors[3*j:3*j+3]
        rows.append((error,np.array([-.007,-.007,-.0015 if args.approach_wall else -.001]),np.array([.007,.007,.001])))
        rows.append((ca.sumsqr(point_vel[j]),0,.10**2))
    constraint=ca.Function(f"constraint_{i}",[q,v,a,force,anchors],[ca.vertcat(*[row[0] for row in rows])])
    lb=[];ub=[]
    for expression,lo,hi in rows:
        lb.extend(np.broadcast_to(lo,(expression.numel(),)))
        ub.extend(np.broadcast_to(hi,(expression.numel(),)))
    lb=np.asarray(lb);ub=np.asarray(ub)
    prev=phases[-1] if phases else None
    def knots(name,dim,lo=-np.inf,hi=np.inf):
        if prev is None:
            return nlp.var(dim,n+1,lb=lo,ub=hi)
        return np.hstack([prev[name][:,-1:],nlp.var(dim,n,lb=lo,ub=hi)])
    Q=knots("Q",19);V=knots("V",18)
    A=knots("A",18,-3,3)
    Fs=knots("Fs",12,-1.8,1.8)
    Qm=nlp.var(19,n);Vm=nlp.var(18,n)
    Am=nlp.var(18,n,lb=-3,ub=3)
    Fm=nlp.var(12,n,lb=-1.8,ub=1.8)
    for X,W in ((Q,V),(Qm,Vm)):
        nlp.bound(X[0],base0[0]-.12,base_end[0]+.12)
        nlp.bound(X[1],min(base0[1],base_end[1])-.10,max(base0[1],base_end[1])+.10)
        nlp.bound(X[2],.25,.36)
        nlp.bound(X[3:6],-.25,.25)
        nlp.bound(X[6],.90,1.001)
        nlp.bound(X[7:],plant.command_limits[:,0,None],plant.command_limits[:,1,None])
        nlp.bound(W[:6],-.60,.60)
        nlp.bound(W[6:],-12/SV,12/SV)
    for leg in moving:
        nlp.bound(Fs[3*leg:3*leg+3],0,0)
        nlp.bound(Fm[3*leg:3*leg+3],0,0)
    # Reference clearance at both swing feet; constrain the central portion without forcing an exact swing path.
    if moving:
        for leg in moving:
            nlp.subject_to(lambda x: [(kin(x)[2,leg],plant.radius[leg]+.045,np.inf)],[Q[:,n//2:n//2+1]])
    def stage(x,y,z,f,anchor):
        return [(constraint(x,SV*y,SA*z,SL*f,anchor),lb,ub)]
    nlp.subject_to(stage,[Q,V,A,Fs],params=[goals.ravel()])
    nlp.subject_to(stage,[Qm,Vm,Am,Fm],params=[goals.ravel()])
    def hs(q0,qm,q1,v0,vm,v1,a0,am,a1):
        result=[]
        add_hs_defects(result,q0,qm,q1,SV*v0,SV*vm,SV*v1,SA*a0,SA*am,SA*a1,T/n,integ,sv=SV)
        return result
    nlp.subject_to(hs,[Q[:,:-1],Qm,Q[:,1:],V[:,:-1],Vm,V[:,1:],A[:,:-1],Am,A[:,1:]])
    # Kinematic warm start with smooth simultaneous swing of each diagonal pair.
    qs=[]; fs=[]
    for s in np.linspace(0,1,2*n+1):
        h=s*s*(3-2*s)
        foot=(1-h)*spec["goals"]+h*spec["end"]
        if moving: foot[moving,2] += .065*np.sin(np.pi*s)**2
        fraction=float(np.mean((foot[:,0]-feet0[:,0])/(feet_end[:,0]-feet0[:,0])))
        base=(1-fraction)*base0+fraction*base_end
        if moving: base[2]-=.008*np.sin(np.pi*s)**2
        orient=orient0*Rotation.from_rotvec((orient0.inv()*orient_end).as_rotvec()*fraction)
        pose=make_pose(base,foot,(1-fraction)*pose0[7:]+fraction*pose_end[7:],orient)
        qs.append(to_any(pose))
        f=np.zeros((4,3))
        f[support,2]=tree.mass*9.81/len(support)
        fs.append(f.ravel()/SL)
    QS=np.array(qs).T;FF=np.array(fs).T
    VV,AA=fd_vel_acc(tree,QS,np.linspace(0,T,2*n+1),v0=np.zeros(18),v1=np.zeros(18))
    def cost(x,y,z,f,ref):
        # Prefer a forward-facing, upright trunk and coordinated swing; allow dynamically necessary sway.
        return T/n*(12*ca.sumsqr(x[:3]-ref[:3])+2*ca.sumsqr(x[3:7]-ref[3:7])
                    +.6*ca.sumsqr(x[7:]-ref[7:])+.12*ca.sumsqr(y)
                    +.08*ca.sumsqr(z)+.02*ca.sumsqr(f))
    nlp.minimize(cost,[Q,V,A,Fs],params=[QS[:,::2]])
    nlp.minimize(cost,[Qm,Vm,Am,Fm],params=[QS[:,1::2]])
    nlp.minimize(lambda a0,a1,am: .012*ca.sumsqr(a1-a0)+.02*ca.sumsqr(am-(a0+a1)/2),
                 [A[:,:-1],A[:,1:],Am])
    phases.append(dict(Q=Q,V=V,A=A,Qm=Qm,Vm=Vm,Am=Am,Fs=Fs,Fm=Fm,QS=QS,VV=VV,AA=AA,FF=FF,T=T,n=n))
    elapsed+=T
nlp.bound(phases[0]["Q"][:,0],to_any(pose0),to_any(pose0))
nlp.bound(phases[-1]["Q"][:,-1],to_any(pose_end),to_any(pose_end))
for p,idx in ((phases[0],0),(phases[-1],-1)):
    nlp.bound(p["V"][:,idx],0,0)
    nlp.bound(p["A"][:,idx],0,0)
x0=np.zeros(nlp.nx)
for p in phases:
    for key,ref,scale in (("Q","QS",1),("Qm","QS",1),("V","VV",SV),("Vm","VV",SV),("A","AA",SA),("Am","AA",SA),("Fs","FF",1),("Fm","FF",1)):
        x0[p[key]]=p[ref][:,1::2]/scale if key.endswith("m") else p[ref][:,::2]/scale
x0=np.clip(x0,np.concatenate(nlp.lbx),np.concatenate(nlp.ubx))
print("Solving",nlp.nx,"variables,",total_time,"seconds",flush=True)
x,meta=run_ipopt_nlp(nlp,x0,max_iter=300,verbose=True,ipopt={"ipopt.max_cpu_time":130,"ipopt.hessian_approximation":"limited-memory","ipopt.acceptable_iter":8},tol=1e-5)
(root/f"{output_name}_status.json").write_text(json.dumps(meta,indent=2))
np.savez_compressed(root/f"{output_name}_candidate.npz",**{f"p{i}_{k}":x[p[k]] for i,p in enumerate(phases) for k in ("Q","V","A","Qm","Vm","Am","Fs","Fm")},T=[p["T"] for p in phases])
(root/f"{output_name}_contacts.json").write_text(json.dumps([{**spec,"goals":spec["goals"].tolist(),"end":spec["end"].tolist()} for spec in phase_specs],indent=2))
print(meta,flush=True)
