"""Bounded matched GPU benchmark for the V8, original V9 and current V9 learners."""
import argparse
import subprocess
import sys
import tarfile
import io
from pathlib import Path

OLD_COMMIT = "b866a6c8670ce50192961f3feafd9f380345d04f"
TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=("v8", "v9_original", "v9_optimized", "v9_eager"), required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new benchmark output directory")
    args.output.mkdir(parents=True)
    tool_dir = TOOLS
    if args.variant in ("v8", "v9_original"):
        # Materialize the old tracked tools, using their own pinned patches.
        # The only benchmark change is an initial collection burst, identical
        # to the current V9's --replay-prefill-steps.
        archive = subprocess.check_output(["git", "-C", str(ROOT), "archive", OLD_COMMIT,
                                           "tools/go2w_reference"])
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(args.output, filter="data")
        tool_dir = args.output / "tools/go2w_reference"
        materializer = tool_dir / "reference_source.py"
        code = materializer.read_text()
        code = code.replace("        yield root", '''        trainer = root / "go2w_supermimic/core/train.py"
        code = trainer.read_text()
        anchor = "  p.add_argument(\\"--output\\", default=\\"\\")"
        assert anchor in code
        code = code.replace(anchor, '  p.add_argument("--replay-prefill-steps", type=int, default=0)\\n'+anchor)
        anchor = "        for _ in range(args.num_steps_per_env):"
        assert anchor in code
        code = code.replace(anchor, "        for _ in range(args.num_steps_per_env + (args.replay_prefill_steps if step == start else 0)):")
        trainer.write_text(code)
        yield root''')
        materializer.write_text(code)
        wrapper = tool_dir / "train.py"
        code = wrapper.read_text()
        start = code.index("        source_sha = subprocess.check_output(")
        end = code.index("        fingerprint_files", start)
        code = code[:start] + f"        source_sha = {OLD_COMMIT!r}\n" + code[end:]
        wrapper.write_text(code)
    config = tool_dir / "v9_training_config.json"
    command = [sys.executable, str(tool_dir/"train.py"), "--reference", str(args.reference.resolve()),
               "--aligned", "--execution", "queued", "--optimization-config",
               str(tool_dir/"precision_optimization_config.json"), "--config", str(config),
               "--profile", str(args.output/"profile.json"), "--profile-every", "1"]
    if args.variant != "v8":
        motion = tool_dir/"motion_estimation_config.json"
        if args.variant == "v9_eager":
            import json
            cfg = json.loads(motion.read_text())
            cfg["compile_estimator"] = False
            motion = args.output/"motion.json"
            motion.write_text(json.dumps(cfg))
        command += ["--motion-estimation-config", str(motion)]
    eager = args.variant in ("v9_original", "v9_eager")
    command += ["--imagination", "eager" if eager else "compiled", "--",
                "--num-envs", str(args.num_envs), "--iterations", str(args.iterations),
                "--warmup", "0", "--replay-prefill-steps", "149", "--log-interval", "1",
                "--save-interval", str(args.iterations), "--output", str(args.output/"run")]
    if eager:
        command += ["--wm-execution", "fixed_shape_eager", "--no-compile-critic-loss",
                    "--no-compile-lambda-returns"]
    if args.variant == "v8":
        # Old V8's parser has a positive-only wheel flag and its own config
        # reader. Use a V8-specific fresh configuration instead.
        import json
        v8 = json.loads(config.read_text())
        v8.pop("actor_observe_wheel_velocity", None)
        v8.update(actor_hidden=[256,128,64], wm_execution="fixed_shape_compiled",
                  compile_imagination=True, compile_critic_loss=True, compile_lambda_returns=True)
        path = args.output/"v8.json"
        path.write_text(json.dumps(v8))
        command[command.index("--config")+1] = str(path)
    (args.output/"command.json").write_text(__import__("json").dumps(command, indent=2))
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
