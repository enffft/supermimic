"""Render marked contact targets for flat diagonal gait and the complete paired wall task."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from anyto import RigidBodyTree, SV, SA, SL
from anyto.math import poly
from supermimic.push_elevator.contact_planning.plant import build_plant
from supermimic.push_elevator.contact_planning.configuration import rotation
from supermimic.push_elevator.contact_planning.transition import Transition, smooth
from supermimic.push_elevator.contact_planning.visualization import draw_goals, COLORS, _sphere
from supermimic.push_elevator.scene import LEGS

root=Path(__file__).parent
parser=argparse.ArgumentParser()
parser.add_argument("mode",choices=("flat","wall","flat-physics"))
args=parser.parse_args()
wall=args.mode=="wall"
physical=args.mode=="flat-physics"
name="standing_to_button_diagonal" if wall else ("flat_diagonal_gait_physics" if physical else "flat_diagonal_gait")
_,p=build_plant(visual=True)
m,d=p.model,p.data
if wall:
    for b in ("button_0","button_1"):m.body(b).pos[2]+=.25
else:
    m.geom("support_surface").pos[0]+=10.
    for b in ("button_0","button_1"):m.body(b).pos[0]+=10.
mj.mj_setConst(m,d)
button_qadr=int(m.joint("button_0").qposadr[0])
tree=RigidBodyTree((root/"go2_compiled_tree.xml").read_text())
up=np.tile([0.,0.,1.],(4,1))
all_feet=np.ones(4,dtype=bool)
records=[]
clock=0.

def record(q,stage,current,next_goal,normals,next_normals,mask,*,button=False,source="AnyTO"):
    global clock
    p.place(np.asarray(q))
    displacement=0.
    if button:
        foot=d.geom_xpos[p.foot[0]]
        if np.linalg.norm(foot[1:]-[0.,1.])<.025:
            displacement=float(np.clip(foot[0]+p.radius[0]+.004,0,.0035))
        d.qpos[button_qadr]=displacement
        mj.mj_forward(m,d)
    current=np.asarray(current).copy()
    next_goal=np.asarray(next_goal).copy()
    # The commanded press marker follows the moving cap, not a stationary wall point.
    if button and mask[0] and current[0,2]>.98:
        current[0,0]=-.004+displacement
    collision=[]
    for pair in p.contacts()[2]:
        if button and any("cap_0" in s for s in pair) and any("FL_foot_collision" in s for s in pair):continue
        collision.append(pair)
    records.append(dict(t=clock,stage=stage,source=source,qpos=d.qpos.copy().tolist(),
                        feet=d.geom_xpos[p.foot].copy().tolist(),target=current.tolist(),
                        landing=next_goal.tolist(),normals=np.asarray(normals).tolist(),next_normals=np.asarray(next_normals).tolist(),
                        support=np.asarray(mask).tolist(),button_displacement=displacement,
                        forbidden=collision,joint_margin_rad=float(np.min(np.minimum(d.qpos[7:19]-p.limit[:,0],p.limit[:,1]-d.qpos[7:19])))))
    clock+=.02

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
    force=(2*(s-.5)*(s-1)*Fs[:,k]+4*s*(1-s)*Fm[:,k]+2*s*(s-.5)*Fs[:,k+1]).reshape(4,3)*SL
    return q,v,a,force,i

def add_gait(prefix):
    z=np.load(root/f"{prefix}_candidate.npz")
    specs=json.load(open(root/f"{prefix}_contacts.json"))
    for t in np.arange(0,sum(z["T"]),.02):
        q,_,_,_,i=sample(z,t)
        spec=specs[i]
        mask=all_feet.copy()
        mask[spec["swing"]]=False
        current=np.asarray(spec["goals"])-p.radius[:,None]*up
        future=np.asarray(spec["end"])-p.radius[:,None]*up
        record(q,spec["label"],current,future,up,up,mask)
    return sample(z,sum(z["T"]))[0]

def add_anytoe(file,e,moving,label,*,button=False,reverse=False):
    z=np.load(root/file)
    T=sum(z["T"])
    times=np.arange(0,T,.02)
    if reverse:times=T-times
    for t in times:
        q,_,_,_,phase=sample(z,t)
        current=e.end if phase==2 else e.start
        following=e.start if reverse else e.end
        mask=all_feet.copy()
        if phase==1:mask[moving]=False
        record(q,label,current.contact_positions,following.contact_positions,current.contact_normals,following.contact_normals,mask,button=button)
    return sample(z,0 if reverse else T)[0]

def add_ik(e,label):
    prev=e.start.joint_positions
    for phase,T in enumerate(e.seconds):
        for t in np.arange(0,T,.02):
            ref,feet,_,_,_=e.reference(p,phase,t/T)
            q,ok=p.ik.qpos(ref[:3],rotation(ref),feet,prev)
            if not ok.all():raise RuntimeError("IK reference failed: "+label)
            prev=q[7:]
            current=e.end if phase==2 else e.start
            mask=all_feet.copy()
            if phase==1:mask[e.swing_leg]=False
            record(q,label,current.contact_positions,e.end.contact_positions,current.contact_normals,e.end.contact_normals,mask,source="IK")

def hold(q,goal,label,count,*,button=False,source="AnyTO"):
    for _ in range(count):
        record(q,label,goal.contact_positions,goal.contact_positions,goal.contact_normals,goal.contact_normals,all_feet,button=button,source=source)

if physical:
    specs=json.load(open(root/"diagonal_gait_contacts.json"))
    times=np.cumsum([spec["T"] for spec in specs])
    trace=json.load(open(root/"diagonal_gait_audit.json"))["diagonal_gait"]["rows"]
    for frame in trace:
        i=min(np.searchsorted(times,frame["t"],side="right"),len(specs)-1)
        spec=specs[i]
        mask=all_feet.copy();mask[spec["swing"]]=False
        target=np.asarray(spec["goals"])-p.radius[:,None]*up
        future=np.asarray(spec["end"])-p.radius[:,None]*up
        record(np.asarray(frame["pose"]),spec["label"],target,future,up,up,mask,source="MuJoCo physics")
        records[-1]["measured"]=(np.asarray(frame["ground"])>=2.5).tolist()
        records[-1]["ground_force_N"]=frame["ground"]
        records[-1]["forbidden"]=frame["forbidden"]
elif not wall:
    specs=json.load(open(root/"diagonal_gait_contacts.json"))
    z=np.load(root/"diagonal_gait_candidate.npz")
    q0=sample(z,0)[0]
    for _ in range(20):
        target=np.asarray(specs[0]["goals"])-p.radius[:,None]*up
        record(q0,"Stand",target,target,up,up,all_feet)
    qend=add_gait("diagonal_gait")
    for _ in range(25):
        target=np.asarray(specs[-1]["end"])-p.radius[:,None]*up
        record(qend,"Stand",target,target,up,up,all_feet)
else:
    oldplan=json.load(open("results/go2_contact_planning_v1/contact_sequences/plan.json"))
    old=[Transition.from_dict(e) for e in oldplan["edges"]]
    pairplan=json.load(open(root/"diagonal_wall_entry_plan.json"))
    paired=[Transition.from_dict(e) for e in pairplan["edges"]]
    prefix="paired_wall_approach"
    q0=np.asarray(oldplan["normal_reset_pose"])
    p.place(q0)
    f0=d.geom_xpos[p.foot].copy()
    q1=old[0].start.pose
    p.place(q1)
    f1=d.geom_xpos[p.foot].copy()
    for s in np.linspace(0,1,26,endpoint=False):
        u=smooth(s)
        R=rotation(q0)*Rotation.from_rotvec((rotation(q0).inv()*rotation(q1)).as_rotvec()*u)
        q,ok=p.ik.qpos((1-u)*q0[:3]+u*q1[:3],R,(1-u)*f0+u*f1,(1-u)*q0[7:]+u*q1[7:])
        assert ok.all()
        record(q,"Standing / settle",old[0].start.contact_positions,old[0].start.contact_positions,up,up,all_feet,source="IK")
    add_gait(prefix)
    add_anytoe("diagonal_wall_fl_rr_candidate.npz",paired[0],[0,3],"Wall entry: FL + RR")
    add_anytoe("diagonal_wall_fr_rl_candidate.npz",paired[1],[1,2],"Wall entry: FR + RL")
    add_ik(old[23],"Raise first forefoot")
    connector=json.load(open(root/"press_connector.json"))
    new=[Transition.from_dict(e) for e in connector["edges"]]
    for e in new:add_ik(e,"Raise brace to button height")
    brace=new[-1].end
    hold(brace.pose,brace,"Dual forefoot brace",20,source="IK")
    from copy import deepcopy
    pressed=deepcopy(brace)
    pressed.contact_positions[0]=connector["press_candidate"]["contact_points"][2][0]
    lift=deepcopy(brace);lift.contact_mask[0]=False
    land=deepcopy(pressed);land.contact_mask[0]=False
    press_edge=Transition(brace,pressed,lift,land,0,.055)
    qpress=add_anytoe("button_press_candidate.npz",press_edge,[0],"FL reaches 1m button",button=True)
    hold(qpress,pressed,"Button pressed (prescribed travel)",20,button=True)
    qreturn=add_anytoe("button_press_candidate.npz",press_edge,[0],"FL returns to wall",button=True,reverse=True)
    hold(qreturn,brace,"Dual forefoot brace restored",25)

bad=[r for r in records if r["forbidden"]]
summary=dict(frames=len(records),duration_s=clock,forbidden_frames=len(bad),first_forbidden=bad[:3],
             min_joint_margin_rad=min(r["joint_margin_rad"] for r in records),maximum_prescribed_press_mm=1000*max(r["button_displacement"] for r in records))
(root/f"{name}_preview.json").write_text(json.dumps({"summary":summary,"frames":records},indent=2))
print(name,summary,flush=True)

def view(renderer,azimuth,row):
    cam=mj.MjvCamera()
    x,y=d.qpos[:2]
    cam.lookat[:]=[min(-.09,x+.23) if wall else x,y,.52 if wall else .22]
    cam.azimuth=azimuth
    cam.elevation=-10 if azimuth==90 else -23
    cam.distance=(1.66 if x>-.55 else 1.85) if wall else 1.35
    renderer.update_scene(d,camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    mask=np.asarray(row["support"])
    current=SimpleNamespace(contact_positions=np.asarray(row["target"]),contact_normals=np.asarray(row["normals"]),contact_mask=mask)
    following=SimpleNamespace(contact_positions=np.asarray(row["landing"]),contact_normals=np.asarray(row["next_normals"]),contact_mask=all_feet)
    draw_goals(renderer.scene,p,current,following,mask,measured=row.get("measured"))
    if physical:
        for i,loaded in enumerate(row["measured"]):
            if not loaded:continue
            point=d.geom_xpos[p.foot[i]].copy();point[2]=.006
            _sphere(renderer.scene,point,.013,(*COLORS[i],1.0))
    return Image.fromarray(renderer.render())

def draw_frame(renderer,row):
    d.qpos[:]=row["qpos"];d.qvel[:]=0
    mj.mj_forward(m,d)
    out=Image.new("RGB",(1280,464),(25,30,39))
    out.paste(view(renderer,90,row),(0,64))
    out.paste(view(renderer,45,row),(640,64))
    draw=ImageDraw.Draw(out)
    draw.text((12,7),f"{'PHYSICAL ROLLOUT' if physical else 'REFERENCE'} | {row['source']} | {row['stage']} | t = {row['t']:.2f} s",fill="white")
    for i,(leg,color) in enumerate(zip(LEGS,COLORS)):
        x=12+i*138;rgb=tuple(round(c*255) for c in color)
        draw.ellipse((x,31,x+10,41),fill=rgb)
        draw.text((x+16,28),f"{leg} {'SUPPORT' if row['support'][i] else 'SWING'}",fill="white")
    draw.text((590,28),"Solid: support target   Translucent: landing target   Small dot: foot center",fill="white")
    if wall:draw.text((12,46),f"Prescribed cap travel: {row['button_displacement']*1000:.2f} mm | Forbidden contacts: {len(row['forbidden'])}",fill="white")
    elif physical:
        loads=" / ".join(f"{leg} {force:.0f} N" for leg,force in zip(LEGS,row["ground_force_N"]))
        draw.text((12,46),f"Actual load: {loads} | Forbidden contacts: {len(row['forbidden'])} | 0.5x playback",fill="white")
    else:draw.text((12,46),f"Diagonal contact schedule | Forbidden contacts: {len(row['forbidden'])} | 0.5x playback",fill="white")
    return out

with mj.Renderer(m,height=400,width=640) as renderer:
    # Choose one informative marked preview frame.
    if wall:
        row=next(r for r in records if r["stage"]=="Wall entry: FR + RL" and r["support"]==[True,False,False,True])
    else:
        row=next(r for r in records if r["stage"]=="Swing FL + RR")
    draw_frame(renderer,row).save(root/f"{name}_contacts.png")
    filename=root/f"{name}.mp4"
    with subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-threads","1","-f","rawvideo","-pixel_format","rgb24","-video_size","1280x464","-framerate","25","-i","-","-c:v","libx264","-threads","1","-crf","22","-pix_fmt","yuv420p","-movflags","+faststart",str(filename)],stdin=subprocess.PIPE) as proc:
        for row in records[::2] if wall else records:
            proc.stdin.write(draw_frame(renderer,row).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError("ffmpeg failed")
print("Saved",filename,flush=True)
