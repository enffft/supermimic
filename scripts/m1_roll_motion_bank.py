#!/usr/bin/env python3
"""Build a new training index from qualified references and physical mastery evidence."""
import argparse
import json
from pathlib import Path

from supermimic.sugarv2.command_latent_data import digest
from tools.ball_collection.batch_generate import scene_fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("clean","generated","mastery","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    original=[json.loads(line) for line in (args.clean/"episodes.jsonl").open()]
    train=[row for row in original if row["split"]=="train"]
    held=[row for row in original if row["split"]!="train"]
    if len(train)!=800:
        raise ValueError("Expected the original 800 training layouts")
    results=json.loads(args.mastery.read_text())["scenes"]
    by_id={r["episode_id"]:r for r in results}
    if set(by_id)!={r["episode_id"] for r in train}:
        raise ValueError("Mastery evaluation must cover precisely the training catalogue")
    seen_seeds=set()
    seen_layouts=set()
    seen_motion=set()
    for row in original:
        root=Path(row["path"])
        rec=json.loads((root/"record.json").read_text())
        seen_seeds.add(rec["seed"])
        seen_layouts.add(scene_fingerprint(json.loads((root/"scene.json").read_text())))
        seen_motion.add(digest(root/"episode.npz"))
    # Include the prior novel held-out collection in uniqueness checks.
    novel=Path("logs/m1_multiball/tracking_only_reward.yhbSXyol/novel_bank/episodes.jsonl")
    if novel.is_file():
        for line in novel.open():
            row=json.loads(line)
            root=Path(row["path"])
            seen_seeds.add(row["seed"])
            seen_layouts.add(scene_fingerprint(json.loads((root/"scene.json").read_text())))
            seen_motion.add(digest(root/"episode.npz"))
    added=[]
    removed=[]
    next_id=max(row["episode_id"] for row in original)+1
    for count in range(1,5):
        source=args.generated/f"balls_{count}"
        entries=json.loads((source/"index.json").read_text())
        if len(entries)!=50:
            raise ValueError("Expected 50 qualified new records per ball count")
        for entry in entries:
            root=(source/entry).resolve()
            row=json.loads((root/"record.json").read_text())
            layout=scene_fingerprint(json.loads((root/"scene.json").read_text()))
            motion=digest(root/"episode.npz")
            if not row["accepted"] or not row["quality"]["geometric_checks_passed"]:
                raise ValueError(f"Unqualified motion {root}")
            if row["seed"] in seen_seeds or layout in seen_layouts or motion in seen_motion:
                raise ValueError(f"Duplicate new motion {root}")
            seen_seeds.add(row["seed"]);seen_layouts.add(layout);seen_motion.add(motion)
            added.append(dict(episode_id=next_id,path=str(root),reference=row["id"],split="train",
                              layout=layout,ball_count=count,seed=row["seed"],
                              config_version=row["config_version"],generator_version=row["generator_version"],
                              reference_length=row["length"]))
            next_id+=1
        # Keep every failed layout and every historical failure recorded by
        # the original manifest, and retain high-error successes.
        candidates=[r for r in train if r["ball_count"]==count and r.get("success", True)
                    and by_id[r["episode_id"]]["success"] and not by_id[r["episode_id"]]["falls"]
                    and not by_id[r["episode_id"]]["drops"]]
        candidates.sort(key=lambda r: -by_id[r["episode_id"]]["coverage_tracking_score"])
        if len(candidates)<50:
            raise ValueError(f"Insufficient mastered {count}-ball layouts")
        removed.extend(candidates[:50])
    excluded={r["episode_id"] for r in removed}
    retained=[r for r in train if r["episode_id"] not in excluded]
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/"episodes.jsonl").open("w") as stream:
        for row in retained+added+held:
            stream.write(json.dumps(row)+"\n")
    (args.output/"migration.json").write_text(json.dumps({
        "retained":[r["episode_id"] for r in retained],
        "removed":[{"episode_id":r["episode_id"],"evaluation":by_id[r["episode_id"]]} for r in removed],
        "new":added,"original":str(args.clean.resolve()),"held_out":len(held),
    },indent=2))

if __name__=="__main__":
    main()
