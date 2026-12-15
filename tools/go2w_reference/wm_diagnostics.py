"""Opt-in capture of real WM batches and pre-update diagnostics."""

import json
from statistics import median

import torch


REPORT_STEPS = (1, 2, 4, 8, 16, 32, 50, 100, 250, 500, 750, 1000,
                1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000,
                3500, 4000, 4500, 5000)


class WMDiagnostics:
    def __init__(self, output, capture_batches):
        self.output = output
        self.capture_batches = capture_batches
        self.captured = 0
        self.last_iteration = None
        self.metrics = None
        self.sampling = None
        self.learner = None
        self.gradient_norm = None
        self.actor_snapshot = None
        self.gradient_finite = None
        if capture_batches:
            (output / "wm_batches").mkdir()

    def bind(self, learner):
        self.learner = learner
        self.actor_snapshot = {key: value.detach().cpu().clone()
                               for key, value in learner.actor.state_dict().items()}

    def verify_actor_frozen(self, learner, iteration):
        if self.actor_snapshot is None:
            raise RuntimeError("Frozen Actor baseline was not captured")
        current = learner.actor.state_dict()
        changed = [key for key, value in current.items()
                   if not torch.equal(value.detach().cpu(), self.actor_snapshot[key])]
        optimizer_steps = int(learner.optimizer_steps["actor"])
        policy_updates = int(learner.policy_updates)
        row = {"iteration": int(iteration), "actor_state_bitwise_identical": not changed,
               "changed_actor_state_keys": changed, "actor_optimizer_steps": optimizer_steps,
               "policy_updates": policy_updates, "passed": not changed and optimizer_steps == 0
               and policy_updates == 0}
        with (self.output / "actor_freeze_checks.jsonl").open("a") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
        if not row["passed"]:
            raise RuntimeError(f"Actor changed during frozen pretraining: {row}")
        return row

    def sample(self, function, replay, batch, *args, **kwargs):
        result = function(replay, batch, *args, **kwargs)
        if replay.success_archive is not None:
            priority = batch // 4
            success = batch // 8 if replay.success_archive.size else 0
            rare = batch // 8 if replay.archive.size else 0
            self.sampling = dict(uniform=batch - priority - success - rare, priority=priority,
                                 rare=rare, success=success)
        return result

    def fit(self, function, learner, batch, iteration):
        if self.actor_snapshot is None:
            # Checkpoints and init_actor are loaded after Learner.__init__;
            # bind on the first real batch so the reference is restored Actor.
            self.bind(learner)
        selected = iteration in REPORT_STEPS
        capture = self.captured < self.capture_batches
        if not (selected or capture):
            skipped = learner.skipped_updates
            result = function(learner, batch)
            self._fail_if_update_skipped(learner, iteration, skipped, result)
            return result
        model = learner.model
        optimizer = learner.optimizers[0]
        norm = {key: value.detach().cpu() for key, value in model.named_buffers()}
        if capture:
            if self.captured == 0:
                torch.save({"model": model.checkpoint(), "optimizer": optimizer.state_dict(),
                            "field": (learner.field.h, tuple(map(float, learner.field.origin)),
                                      learner.field.res)}, self.output / "wm_initial.pt")
            torch.save({"batch": batch, "buffers": norm, "iteration": iteration,
                        "sampling": self.sampling},
                       self.output / "wm_batches" / f"batch_{self.captured:04d}.pt")
            if self.captured == 0 and next(model.parameters()).is_cuda:
                self._profile_components(learner, batch)
            self.captured += 1
        if not selected:
            return function(learner, batch)

        parts = []
        original = model.terrain_loss_parts

        def record(batch_slice, field, *args, **kwargs):
            result = original(batch_slice, field, *args, **kwargs)
            parts.append(torch.stack([value.detach().float() for value in result]))
            return result

        model.terrain_loss_parts = record
        self.gradient_norm = None
        self.gradient_finite = None
        skipped = learner.skipped_updates
        try:
            loss = function(learner, batch)
        finally:
            del model.terrain_loss_parts
        main, collision, contact, force, labels, positives, _, valid = torch.stack(parts).sum(0).tolist()
        self.metrics = {
            "wm_loss": None if loss is None else float(loss),
            "dynamics_loss": (main - .1 * (contact + force)) / max(1, valid),
            "contact_bce": contact / max(1, valid), "contact_force_loss": force / max(1, valid),
            "collision_bce": collision / max(1, labels),
            "valid_dynamics": int(valid), "collision_labels": int(labels), "collision_positives": int(positives),
            "gradient_norm": self.gradient_norm,
            "gradient_finite": self.gradient_finite,
            "sampling_counts": self.sampling,
            "normalizers": {key: value.tolist() for key, value in norm.items()},
        }
        self._fail_if_update_skipped(learner, iteration, skipped, loss)
        return loss

    def _fail_if_update_skipped(self, learner, iteration, skipped_before, loss):
        if learner.skipped_updates == skipped_before:
            return
        record = {
            "iteration": int(iteration), "wm_optimizer_steps": int(learner.optimizer_steps["world_model"]),
            "skipped_updates": int(learner.skipped_updates),
            "gradient_finite": self.gradient_finite,
            "gradient_norm": self.gradient_norm,
            "loss_finite": bool(torch.isfinite(loss)) if isinstance(loss, torch.Tensor) else None,
            "reason": "The WM update was rejected by the finite loss/gradient safety check.",
        }
        path = self.output / "wm_update_failure.json"
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        raise RuntimeError(f"Stopping after a rejected WM update; details: {path}")

    def _profile_components(self, learner, batch):
        """Time isolated WM components on one real batch without changing learner state."""
        source = learner.model
        model = type(source).from_checkpoint(source.checkpoint(), source.device if hasattr(source, "device")
                                             else next(source.parameters()).device)
        field = learner.field
        device = next(model.parameters()).device
        state, pose = batch["state"][:, 0], batch["world_pose"][:, 0]
        action, previous = batch["action"][:, 0], batch["previous"][:, 0]
        context = batch["context"][:, 0]
        target, pose_delta = batch["next"][:, 0], batch["pose"][:, 0]
        events = []

        def measure(function, repeats=5):
            for _ in range(2):
                function()
            torch.cuda.synchronize(device)
            samples = []
            for _ in range(repeats):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                function()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            return median(samples)

        scan_ms = measure(lambda: field.scan(state, pose))
        wheel_ms = measure(lambda: field.wheel_geometry(state, pose))
        feature_ms = measure(lambda: field.features(state, pose))
        features = field.features(state, pose)
        model_context = torch.cat((context, features), -1)
        inputs = model.inputs(state, action, previous, model_context)
        norm_ms = measure(lambda: model.input_norm(inputs))
        mlp_ms = measure(lambda: model._raw(state, action, previous, model_context))
        raw, _, _ = model._raw(state, action, previous, model_context)
        target_encode_ms = measure(lambda: model.encode_targets(
            state, target, pose, pose_delta, field))
        integration_ms = measure(lambda: model.integrate(state, pose, raw, field))

        optimizer = torch.optim.Adam(model.parameters(), lr=learner.args.lr)
        forward_samples, backward_samples = [], []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            start.record()
            loss = model.terrain_loss(batch, field)
            middle.record()
            loss.backward()
            end.record()
            end.synchronize()
            forward_samples.append(start.elapsed_time(middle))
            backward_samples.append(middle.elapsed_time(end))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss in isolated WM component profile")
        forward_ms, backward_ms = median(forward_samples), median(backward_samples)
        step_ms = measure(optimizer.step, repeats=3)
        result = {
            "batch_size": len(state), "window": int(batch["action"].shape[1]),
            "execution": "isolated eager component timing on a copy of a captured real-batch model; CUDA events",
            "median_ms": {
                "terrain_height_scan": scan_ms,
                "wheel_fk_and_clearance": wheel_ms,
                "combined_terrain_features": feature_ms,
                "wm_input_normalization": norm_ms,
                "wm_mlp_forward": mlp_ms,
                "structured_target_encoding": target_encode_ms,
                "structured_integration": integration_ms,
                "full_wm_forward": forward_ms,
                "full_wm_backward": backward_ms,
                "optimizer_step": step_ms,
            },
            "notes": [
                "The isolated profile uses real Replay rows and unchanged WM parameters copied before the first update.",
                "Component timings overlap inside full WM forward and should not be summed.",
                "The training wrapper separately records synchronized physical, replay, WM update and optimizer phases.",
            ],
        }
        (self.output / "wm_component_profile.json").write_text(json.dumps(result, indent=2) + "\n")

    def gradients(self, parameters, iteration):
        if iteration in REPORT_STEPS:
            grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads)
            self.gradient_finite = bool(torch.isfinite(norm))
            self.gradient_norm = float(norm) if self.gradient_finite else None

    def iteration(self, iteration, wm_updates):
        if iteration not in REPORT_STEPS or iteration == self.last_iteration or self.learner is None:
            return
        metrics = self.metrics or {
            "wm_loss": None,
            "normalizers": {key: value.detach().tolist() for key, value in self.learner.model.named_buffers()},
        }
        row = {"iteration": iteration, "wm_optimizer_steps": wm_updates, **metrics}
        with (self.output / "wm_diagnostics.jsonl").open("a") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")
        self.last_iteration = iteration
        self.metrics = None
