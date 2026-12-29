"""Materialize the pinned upstream package and apply the tracked training edits."""

import contextlib
import io
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

REFERENCE_SHA = "9d15569a8e7d688eda27b3ed2ae14315ea90bbd2"
TOOL_DIR = Path(__file__).resolve().parent


@contextlib.contextmanager
def aligned_source(reference, *, accelerated=False, optimization_config=None, motion_estimation_config=None,
                   dynamics_backend="world_model", had_probe=False, lateral_wm_control=False):
    """Use committed upstream files even if the supplied clone has local edits."""
    if optimization_config is not None and not accelerated:
        raise ValueError("Precision post-training requires the accelerated training stack")
    if motion_estimation_config is not None and optimization_config is None:
        raise ValueError("V9 requires the V8 precision task")
    use_had = dynamics_backend == "had"
    experiment_training = use_had or lateral_wm_control
    if (experiment_training or had_probe) and motion_estimation_config is None:
        raise ValueError("The HAD rollout needs the V9 reference objective")
    archive = subprocess.check_output(
        ["git", "-C", str(reference.resolve()), "archive", REFERENCE_SHA, "LICENSE", "go2w_supermimic", "scripts/play_keyboard.py"]
    )
    with tempfile.TemporaryDirectory(prefix="go2w-aligned-") as tmp:
        root = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(
                root, members=(m for m in source if "__pycache__" not in Path(m.name).parts),
                filter="data",
            )
        subprocess.run(["git", "apply", str(TOOL_DIR / "aligned_training.patch")], cwd=root, check=True)
        shutil.copyfile(TOOL_DIR / "training_accumulation.py",
                        root / "go2w_supermimic/core/training_accumulation.py")
        if accelerated:
            subprocess.run(["git", "apply", str(TOOL_DIR / "accelerated_training.patch")],
                           cwd=root, check=True)
            shutil.copyfile(TOOL_DIR / "training_acceleration.py",
                            root / "go2w_supermimic/core/training_acceleration.py")
        if optimization_config is not None:
            subprocess.run(["git", "apply", str(TOOL_DIR / "post_training.patch")],
                           cwd=root, check=True)
            subprocess.run(["git", "apply", str(TOOL_DIR / "actor_observation.patch")], cwd=root, check=True)
            shutil.copyfile(optimization_config, root / "precision_optimization_config.json")
        if motion_estimation_config is not None:
            subprocess.run(["git", "apply", str(TOOL_DIR / "motion_estimation.patch")], cwd=root, check=True)
            subprocess.run(["git", "apply", str(TOOL_DIR / "reference_tracking.patch")], cwd=root, check=True)
            subprocess.run(["git", "apply", str(TOOL_DIR / "expert_reference_training.patch")], cwd=root, check=True)
            for module in ("phase_invariant_tracking.py", "expert_bank_admission.py", "checkpoint_clock.py"):
                shutil.copyfile(TOOL_DIR / module, root / "go2w_supermimic/core" / module)
        if had_probe or experiment_training:
            subprocess.run(["git", "apply", str(TOOL_DIR / "had_rollout.patch")], cwd=root, check=True)
        if experiment_training:
            subprocess.run(["git", "apply", str(TOOL_DIR / "had_training.patch")], cwd=root, check=True)
        if had_probe or experiment_training:
            for module in ("had_physics.py", "had_training.py"):
                shutil.copyfile(TOOL_DIR / module, root / "go2w_supermimic/core" / module)
            includes = [] if experiment_training else ["--include=go2w_supermimic/core/imagine.py"]
            subprocess.run(["git", "apply", *includes, str(TOOL_DIR / "had_gradient.patch")], cwd=root, check=True)
        yield root
