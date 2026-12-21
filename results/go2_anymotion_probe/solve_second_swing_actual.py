"""Bounded AnyTO collocation pilot for contact-planning edge 23."""
import json, gzip
from pathlib import Path
import casadi as ca
import numpy as np
import mujoco as mj
from anyto import RigidBodyTree, NLP, add_hs_defects, run_ipopt_nlp, fd_vel_acc, SV,SA,SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.transition import Transition
from supermimic.push_elevator.contact_planning.configuration import rotation

root=Path(__file__).parent
env,p=build_plant()
m,d=p.model,p.data
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
for j in range(1,13):
    tree.set_armature(m.joint(j).name,m.dof_armature[m.jnt_dofadr[j]])
edge=Transition.from_dict(json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))["edges"][22])
frame=json.load(gzip.open("results/go2_contact_planning_v1/trajectories/physical_execution.json.gz"))["frames"][2600]
assert frame["edge_index"]==21 and not frame["pairs"]
actual_center=np.asarray(frame["feet"])
actual_normals=edge.start.contact_normals
actual_surface=actual_center-(actual_center*actual_normals).sum(axis=1)[:,None]*actual_normals
for c in (edge.start,edge.lift,edge.land,edge.end):
    for i in range(4):
        if i!=edge.swing_leg or c is edge.start or c is edge.lift:
            c.contact_positions[i]=actual_surface[i]
    if c is edge.start:
        c.base_pose=np.array(frame["pose"][:7])
        c.joint_positions=np.array(frame["pose"][7:])
        c.contact_forces=np.array(frame["contact_force_world"])
    else:
        c.joint_positions,valid=p.ik.solve(c.base_pose[:3],rotation(c.pose).as_matrix(),c.contact_positions+p.radius[:,None]*c.contact_normals,c.joint_positions)
        c.joint_positions=c.joint_positions.ravel()
toany=lambda x: np.asarray(x)[[0,1,2,4,5,6,3,*range(7,19)]]
tomj=lambda x: np.asarray(x)[[0,1,2,6,3,4,5,*range(7,19)]]
q,v,a = ca.SX.sym("q",19),ca.SX.sym("v",18),ca.SX.sym("a",18)
F=ca.SX.sym("F",12)
norm0=edge.start.contact_normals
norm1=edge.end.contact_normals
R,pos,fp=tree.sx_frames_fk(q)
fids=[tree.get_frame_id(f"foot{i}") for i in range(4)]
feet=ca.horzcat(*[fp[k] for k in fids])
J=[tree.sx_frame_jacobian_lwa(R,pos,fp[k],k) for k in fids]
rnea=tree.sx_rnea(q,v,a)
dv=ca.SX.sym("dv",18)
integ=ca.Function("integ",[q,dv],[tree.sx_integrate(q,dv)])
# Exact plane distance to the collision primitives, with tiny smooth conservative offsets.
clear=[]
for g in range(m.ngeom):
    b=m.geom_bodyid[g]
    if not tree.exist_frame(m.body(b).name) or not (m.geom_contype[g] or m.geom_conaffinity[g]):
        continue
    if g in p.foot:
        continue
    fs=tree.frames[tree.get_frame_id(m.body(b).name)]
    fr=R[fs.parent_joint]@ca.DM(fs.R)
    center=pos[fs.parent_joint]+R[fs.parent_joint]@ca.DM(fs.p)+fr@ca.DM(m.geom_pos[g])
    rot=fr@ca.DM(rotation(np.r_[np.zeros(3),m.geom_quat[g]]).as_matrix())
    size=m.geom_size[g]
    for normal in (np.array([0.,0.,1.]),np.array([-1.,0.,0.])):
        n=ca.DM(normal)
        local=rot.T@n
        typ=m.geom_type[g]
        if typ==mj.mjtGeom.mjGEOM_SPHERE:
            extent=size[0]
        elif typ==mj.mjtGeom.mjGEOM_BOX:
            extent=ca.dot(ca.DM(size),ca.sqrt(local**2+1e-12))
        elif typ==mj.mjtGeom.mjGEOM_CYLINDER:
            extent=size[0]*ca.sqrt(local[0]**2+local[1]**2+1e-12)+size[1]*ca.sqrt(local[2]**2+1e-12)
        else:
            raise ValueError(typ)
        clear.append(ca.dot(n,center)-extent)
clr=ca.vertcat(*clear)
tau_limit=p.torque_bounds[:,1]*0.95
target_lo=np.maximum(p.command_limits[:,0],p.offset-1.30)
target_hi=np.minimum(p.command_limits[:,1],p.offset+1.30)
qlo=p.command_limits[:,0]
qhi=p.command_limits[:,1]
nlp=NLP()
ph=[]
for phase,n in enumerate((4,10,5)):
    T=float(edge.seconds[phase])
    normal=norm0 if phase<2 else norm1
    goals=(edge.start.contact_positions if phase<2 else edge.end.contact_positions)+p.radius[:,None]*normal
    active=np.ones(4,dtype=bool)
    if phase==1: active[edge.swing_leg]=False
    generalized=ca.SX.zeros(18)
    contact_rows=[]
    for i in range(4):
        f=F[3*i:3*i+3]
        if not active[i]: continue
        off=ca.DM(-p.radius[i]*normal[i])
        generalized+=J[i].T@ca.vertcat(f,ca.cross(off,f))
        normal_force=ca.dot(ca.DM(normal[i]),f)
        if np.isclose(normal[i,2],1):
            tang=[f[0],f[1]]
            mu=p.friction[1]*0.92
        else:
            tang=[f[1],f[2]]
            mu=p.friction[2]*0.92
        minload=0.0 if i==edge.swing_leg else (10.0 if i==0 else 5.0)
        contact_rows.append((normal_force/SL,minload/SL,1.7))
        for s1,s2 in ((1,1),(1,-1),(-1,1),(-1,-1)):
            contact_rows.append(((mu*normal_force+s1*tang[0]+s2*tang[1])/SL,0,np.inf))
        error=feet[:,i]-ca.DM(goals[i])
        contact_rows.append((ca.dot(ca.DM(normal[i]),error),-0.0035,0.001))
        contact_rows.append((error,-0.01,0.01))
        point_vel=J[i][:3,:]@v+ca.cross(J[i][3:,:]@v,off)
        contact_rows.append((ca.sumsqr(point_vel),0,0.10**2))
    residual=rnea-generalized
    U=residual[6:]
    target=q[7:]+(U+ca.DM(p.kd)*v[6:])/ca.DM(p.kp)
    rows=[(residual[:6]/SL,0,0),(U/ca.DM(tau_limit),-1,1),(target,target_lo,target_hi),(clr,0.003,np.inf),
          (feet[2,:].T-ca.DM(p.radius),-0.0035,np.inf),(-feet[0,:].T-ca.DM(p.radius),-0.0035,np.inf)]+contact_rows
    # Pack expressions once; AnyTO's block NLP supplies the scaled symbols.
    con=ca.Function(f"con{phase}",[q,v,a,F],[ca.vertcat(*[x[0] for x in rows])])
    lb,ub=[],[]
    for expr,lo,hi in rows:
        lb.extend(np.broadcast_to(lo,(expr.numel(),)))
        ub.extend(np.broadcast_to(hi,(expr.numel(),)))
    ufun=ca.Function(f"u{phase}",[q,v,a,F],[U,residual[:6]])
    Q=nlp.var(19,n+1) if not ph else np.hstack([ph[-1]["Q"][:,-1:],nlp.var(19,n)])
    V=nlp.var(18,n+1) if not ph else np.hstack([ph[-1]["V"][:,-1:],nlp.var(18,n)])
    A=nlp.var(18,n+1,lb=-3,ub=3)
    Qm=nlp.var(19,n)
    Vm=nlp.var(18,n)
    Am=nlp.var(18,n,lb=-3,ub=3)
    Fs=nlp.var(12,n+1,lb=-1.7,ub=1.7)
    Fm=nlp.var(12,n,lb=-1.7,ub=1.7)
    for X,W in ((Q,V),(Qm,Vm)):
        nlp.bound(X[7:],qlo[:,None],qhi[:,None])
        nlp.bound(X[:3],np.array([-0.6,-0.3,0.20])[:,None],np.array([-0.15,0.3,0.65])[:,None])
        nlp.bound(X[3:7],-1.001,1.001)
        nlp.bound(W[:6],-1,1)
        nlp.bound(W[6:],-12/SV,12/SV)
    if phase==1:
        nlp.bound(Fs[3*edge.swing_leg:3*edge.swing_leg+3],0,0)
        nlp.bound(Fm[3*edge.swing_leg:3*edge.swing_leg+3],0,0)
    else:
        nlp.bound(Fs[3*edge.swing_leg:3*edge.swing_leg+3,-1 if phase==0 else 0],0,0)
    nlp.subject_to(lambda x,y,z,f: [(con(x,SV*y,SA*z,SL*f),np.asarray(lb),np.asarray(ub))],[Q,V,A,Fs])
    nlp.subject_to(lambda x,y,z,f: [(con(x,SV*y,SA*z,SL*f),np.asarray(lb),np.asarray(ub))],[Qm,Vm,Am,Fm])
    def hs(q0,qm,q1,v0,vm,v1,a0,am,a1):
        rows=[]
        add_hs_defects(rows,q0,qm,q1,SV*v0,SV*vm,SV*v1,SA*a0,SA*am,SA*a1,T/n,integ,sv=SV)
        return rows
    nlp.subject_to(hs,[Q[:,:-1],Qm,Q[:,1:],V[:,:-1],Vm,V[:,1:],A[:,:-1],Am,A[:,1:]])
    def seed(s):
        ref,centers,kinds,scale,tau=edge.reference(p,phase,s)
        normals=norm0 if phase<2 else norm1
        centers+=0.001*normals*scale[:,None]
        pose,valid=p.ik.qpos(ref[:3],rotation(ref),centers,ref[7:])
        if not valid.all(): pose=ref
        p.place(pose)
        if phase==1: kinds[edge.swing_leg]=0
        f=p.forces.evaluate(kinds,2.5)
        return toany(pose), f.forces.ravel()/SL
    samples=[seed(s) for s in np.linspace(0,1,2*n+1)]
    QS=np.stack([s[0] for s in samples],axis=1)
    FF=np.stack([s[1] for s in samples],axis=1)
    VV,AA=fd_vel_acc(tree,QS,np.linspace(0,T,2*n+1),v0=np.zeros(18),v1=np.zeros(18))
    # Keep the solution close to the existing kinematic path while optimizing whole-body dynamics.
    nlp.minimize(lambda x,y,z,f,ref: (ca.sumsqr(x-ref)+0.05*ca.sumsqr(y)+0.03*ca.sumsqr(z)+0.008*ca.sumsqr(f))/n,
                 [Q,V,A,Fs],params=[QS[:,::2]])
    nlp.minimize(lambda x,y,z,f,ref: (ca.sumsqr(x-ref)+0.05*ca.sumsqr(y)+0.03*ca.sumsqr(z)+0.008*ca.sumsqr(f))/n,
                 [Qm,Vm,Am,Fm],params=[QS[:,1::2]])
    ph.append(dict(Q=Q,V=V,A=A,Qm=Qm,Vm=Vm,Am=Am,Fs=Fs,Fm=Fm,T=T,n=n,QS=QS,VV=VV,AA=AA,FF=FF,ufun=ufun,con=con,lb=np.asarray(lb),ub=np.asarray(ub)))
nlp.bound(ph[0]["Q"][:,0],toany(edge.start.pose),toany(edge.start.pose))
nlp.bound(ph[-1]["A"][:,-1],0,0)
nlp.bound(ph[0]["V"][:,0],np.asarray(frame["velocity"])/SV,np.asarray(frame["velocity"])/SV)
nlp.bound(ph[-1]["V"][:,-1],0,0)
x0=np.zeros(nlp.nx)
for phs in ph:
    for k,ref,scale in (("Q","QS",1),("Qm","QS",1),("V","VV",SV),("Vm","VV",SV),("A","AA",SA),("Am","AA",SA),("Fs","FF",1),("Fm","FF",1)):
        x0[phs[k]]=phs[ref][:,1::2] /scale if k.endswith("m") else phs[ref][:,::2]/scale
x0=np.clip(x0,np.concatenate(nlp.lbx),np.concatenate(nlp.ubx))
print("Start solve",nlp.nx,flush=True)
x,meta=run_ipopt_nlp(nlp,x0,max_iter=180,verbose=True,ipopt={"ipopt.max_cpu_time":125,"ipopt.hessian_approximation":"limited-memory","ipopt.acceptable_iter":8,"ipopt.tol":1e-5},tol=1e-5)
(root/"second_swing_actual_status.json").write_text(json.dumps(meta,indent=2))
print(meta,flush=True)
# Export candidate; success is assessed separately by dense dynamics and real PD replay.
np.savez_compressed(root/"second_swing_actual_candidate.npz",**{f"p{i}_{k}":x[phs[k]] for i,phs in enumerate(ph) for k in ("Q","V","A","Qm","Vm","Am","Fs","Fm")},T=[phs["T"] for phs in ph])
