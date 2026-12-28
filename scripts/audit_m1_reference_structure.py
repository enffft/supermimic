#!/usr/bin/env python3
"""Run A/B/C on fixed layouts with the production reference generator and audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import signal
from time import perf_counter, process_time

import numpy as np
import yaml

from tools.ball_collection.batch_generate import scene_fingerprint
from tools.ball_collection.dynamic_bank import (
    Generator, GenerationTimeout, MULTIBALL_CONFIG, ROOT, apply_reference_overrides, expire, read_config,
)
from tools.ball_collection.quality_check import event_groups
from tools.ball_collection.scene import write_json

FOCUS = (352, 588, 77, 387)
VARIANTS = ROOT / "experiments/m1_motion_generation/20261228_causal_multiball"


def choose_cases(bank, config, seed):
    spec = read_config(config)
    baseline = yaml.safe_load((ROOT / spec["baseline"]).read_text())
    version = sha256(json.dumps([baseline, spec], sort_keys=True).encode()).hexdigest()
    groups = {count: [] for count in range(1, 5)}
    for line in (bank / "episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "validation":
            continue
        path = Path(row["path"])
        data = json.loads((path / "record.json").read_text())
        if data["config_version"] == version:
            groups[row["ball_count"]].append({
                "episode_id": row["episode_id"], "path": str(path), "record": data,
            })
    rng = np.random.default_rng(seed)
    result = []
    for group in groups.values():
        focus = [r for r in group if r["episode_id"] in FOCUS]
        other = [r for r in group if r["episode_id"] not in FOCUS]
        result.extend(focus + [other[i] for i in rng.permutation(len(other))[:10-len(focus)]])
    assert len(result) == 40 and set(FOCUS) <= {r["episode_id"] for r in result}
    return result


def initialize(config):
    global generator, baselines
    generator = Generator(config)
    original = generator.baseline
    baselines = {"A": original}
    for group, name in (("B", "unified"), ("C", "causal")):
        overrides = read_config(VARIANTS / f"{name}.yaml")["reference_overrides"]
        baselines[group] = apply_reference_overrides(deepcopy(original), overrides)
    signal.signal(signal.SIGALRM, expire)


def attempt(job):
    group, case, directory, budget = job
    source = case["record"]
    label = case["episode_id"]
    start, cpu = perf_counter(), process_time()
    generator.baseline = baselines[group]
    scene = deepcopy(source["scene"])
    scene["task_order"] = []
    sampled, params = generator.sample(source["seed"], source["ball_count"])
    result = {
        "episode": label, "seed": source["seed"], "ball_count": source["ball_count"],
        "group": group, "layout": source["layout_hash"], "archived_reference": case["path"],
        "generated": False, "accepted": False,
        "resampled_scene_matches": scene_fingerprint(sampled) == scene_fingerprint(scene),
        "resampled_parameters_match": params == source["parameters"],
    }
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        clip, events, quality, timing = generator.generate_ball_task(scene, source["parameters"])
        result.update(generated=True, accepted=bool(quality["geometric_checks_passed"]),
                      frames=len(clip["time"]), quality=quality, timing=timing,
                      task_order=scene["task_order"], events=event_groups(events))
        # Keep audited failures available for diagnosing new rejection modes.
        case_path = directory / group / str(label)
        case_path.mkdir()
        np.savez_compressed(case_path / "episode.npz", **clip)
        write_json(case_path / "scene.json", scene)
        write_json(case_path / "events.json", events)
    except (ValueError, GenerationTimeout) as error:
        result["reason"] = str(error)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    result.update(elapsed_s=perf_counter()-start, cpu_s=process_time()-cpu)
    write_json(directory / group / f"{label}.json", result)
    return result


def main(args):
    args.output.mkdir(parents=True, exist_ok=args.resume)
    selected = choose_cases(args.bank, args.config, args.seed)
    if args.smoke:
        selected = [case for case in selected if case["episode_id"] in FOCUS or
                    case == next(row for row in selected if row["record"]["ball_count"] == 1)]
    cases = [{k: v for k, v in r.items() if k != "record"} |
             {"ball_count": r["record"]["ball_count"]} for r in selected]
    manifest = args.output / "cases.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cases:
        raise ValueError("The output directory uses a different paired sample")
    write_json(manifest, cases)
    for group in args.groups:
        (args.output / group).mkdir(exist_ok=args.resume)
    jobs = [(group, case, args.output, args.budget) for group in args.groups for case in selected
            if not (args.output / group / f"{case['episode_id']}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.config,)) as pool:
        for row in pool.map(attempt, jobs):
            status = f"{row['group']} {row['episode']} {row['accepted']}"
            reason = row.get("reason")
            print(f"{status} {reason}" if reason else status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MULTIBALL_CONFIG)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=float, default=180.)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
