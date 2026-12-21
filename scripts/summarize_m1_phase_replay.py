#!/usr/bin/env python3
"""Summarize the paired 131-block Student continuation and fixed replay probe."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.sugarv2.command_latent import ActionDecoder
from supermimic.sugarv2.student_dagger import LatentStudent, imitation_loss
from supermimic.sugarv2.dynamic_reference import EVENT_NAMES


def fixed_probe(root, source):
    saved = torch.load(source / "state.pt", map_location="cpu", weights_only=True, mmap=True)
    data = saved["replay"]["data"]
    offsets = []
    for path, _, _ in saved["contract"]["references"]:
        record = json.loads((Path(path) / "record.json").read_text())
        events = record["events"]
        if "grasp_start" in events:
            rows = [[events[k] for k in EVENT_NAMES]]
        else:
            rows = [[events[str(ball)][k] for k in EVENT_NAMES] for ball in record["scene"]["task_order"]]
        offsets.append(rows + [[-100000] * 6] * (4-len(rows)))
    marks = torch.tensor(offsets)[data["clip"]]
    frame = data["frame"][:,None]
    # Historical gate is unavailable. These are reference event windows only.
    grasp = ((frame >= marks[:,:,0]-50) & (frame <= marks[:,:,1])).any(-1)
    lift = ((frame-marks[:,:,2]).abs()<=25).any(-1)
    release = ((frame-marks[:,:,3]).abs()<=25).any(-1)
    masks = {"grasp":grasp,"lift":lift,"release":release}
    result={}
    for name,path in (("start",root/"student_A/checkpoint_00005220/student.pt"),
                      ("A",root/"student_A/final.pt"),("B",root/"student_B/final.pt")):
        weights=torch.load(path,map_location="cpu",weights_only=True)["student"]
        def buffer(key):
            return weights["decoder."+key]
        spec=SimpleNamespace(kp=torch.zeros(22), motor_center=buffer("action_center")[:22],
             motor_scale=buffer("motor_scale")[:22], motor_low=buffer("action_lower")[:22],
             motor_high=buffer("action_upper")[:22])
        decoder=ActionDecoder(spec,buffer("obs_center")[:51],buffer("obs_scale")[:51],
               policy_bounds=(buffer("action_center"),buffer("action_lower"),buffer("action_upper")))
        model=LatentStudent(SimpleNamespace(decoder=decoder))
        model.load_state_dict(weights)
        model.eval()
        result[name]={}
        with torch.no_grad():
            for label,mask in masks.items():
                indices=mask.nonzero(as_tuple=True)[0]
                counts=0
                sums={}
                for idx in indices.split(2048):
                    batch={k:data[k][idx] for k in ("history","task","command","teacher_motion","teacher_latent")}
                    _,terms=imitation_loss(model,batch)
                    counts+=len(idx)
                    for k,v in terms.items(): sums[k]=sums.get(k,0.)+float(v)*len(idx)
                result[name][label]={"count":counts,**{k:v/counts for k,v in sums.items()}}
    return result


def summarize(root,source):
    output={}
    for group in ("A","B"):
        path=root/f"student_{group}"
        rows=[json.loads(line) for line in (path/"training.jsonl").open()]
        losses=[loss for row in rows for loss in row["losses"]]
        def summarize_evaluation(block):
            scenes=json.loads((path/f"development_{block:08d}/results.json").read_text())["scenes"]
            return dict(scenes=len(scenes),**{k:sum(s[k] for s in scenes) for k in ("success","placements","first_lift","falls","drops","first_assisted_capture")},
                        tracking={k:sum(s["tracking"][k] for s in scenes)/len(scenes) for k in scenes[0]["tracking"]})
        output[group]={"start":summarize_evaluation(5220),"final":summarize_evaluation(5351),
            "blocks":len(rows),"updates":len(losses),
            "invalid":sum(r["invalid_transitions"] for r in rows),
            "phase_metrics":{},"specialized":{}}
        for stage in range(-1,8):
            count=sum(l[f"phase_{stage}_count"] for l in losses)
            output[group]["phase_metrics"][str(stage)]={"count":count,**{
                term:sum(l[f"phase_{stage}_{term}_sum"] for l in losses)/max(1,count)
                for term in ("action","latent","jaw")}}
        for key in ("grasp","lift_release"):
            metrics=[l["sampling"][key] for l in losses if key in l["sampling"]]
            output[group]["specialized"][key]={k:sum(m[k] for m in metrics)/len(metrics) if metrics else 0 for k in ("quota","count","unique","mean_age")}
        output[group]["grasp"]={k:sum(c[k] for r in rows for c in r["collection"]) for k in ("grasp_window_count","grasp_radius_count","grasp_joint_eligibility_count")}
    output["fixed_probe"]=fixed_probe(root,source)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(summarize(args.root,args.source),indent=2))
