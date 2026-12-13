"""Opt-in capture of real WM batches and pre-update diagnostics."""

import json

import torch


REPORT_STEPS = (1, 2, 4, 8, 16, 32)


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
        if capture_batches:
            (output / "wm_batches").mkdir()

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
        selected = iteration in REPORT_STEPS
        capture = self.captured < self.capture_batches
        if not (selected or capture):
            return function(learner, batch)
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
            self.captured += 1
        if not selected:
            return function(learner, batch)

        parts = []
        original = model.terrain_loss_parts

        def record(batch_slice, field):
            result = original(batch_slice, field)
            parts.append(torch.stack([value.detach().float() for value in result]))
            return result

        model.terrain_loss_parts = record
        self.gradient_norm = None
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
            "sampling_counts": self.sampling,
            "normalizers": {key: value.tolist() for key, value in norm.items()},
        }
        return loss

    def gradients(self, parameters, iteration):
        if iteration in REPORT_STEPS:
            grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
            self.gradient_norm = float(torch.nn.utils.get_total_norm(grads))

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
