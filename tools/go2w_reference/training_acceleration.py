"""Opt-in execution and learner kernels for the pinned Go2W Blind task."""

from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F


def set_precision(precision, device):
    if precision != "fp32" and torch.device(device).type != "cuda":
        raise ValueError("TF32 and BF16 require CUDA")
    if precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("Native BF16 is unavailable on this CUDA device")
    # This PyTorch build's Inductor cache key still calls the legacy precision
    # getter. A backend-specific precision override raises in that getter.
    torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
    torch.backends.cudnn.allow_tf32 = False


@contextmanager
def ordered_physics(execution, device):
    """Bind zero-copy Warp reads and writes to the same stream as their Torch consumers."""
    if execution != "queued" or torch.device(device).type != "cuda":
        yield
        return
    import warp as wp

    # MJLab caches ExternalStream(warp_stream.cuda_stream) when wrapping arrays.
    # ExternalStream(0) selects a pooled Torch stream on this runtime, so binding
    # Warp to Torch's default stream separates control writes from physics.
    # Use Warp's existing explicit, blocking stream. Warp's asynchronous allocator
    # frees on the legacy stream outside capture and relies on blocking-stream ordering.
    wp.init()
    caller = torch.cuda.current_stream(device)
    warp_stream = wp.get_stream(str(caller.device))
    if not warp_stream.cuda_stream or not warp_stream.is_blocking:
        raise RuntimeError("Queued MJLab execution requires an explicit blocking Warp stream")
    stream = wp.stream_to_torch(warp_stream)
    if stream.cuda_stream != warp_stream.cuda_stream:
        raise RuntimeError("Torch failed to wrap the Warp simulator stream")
    stream.wait_stream(caller)
    # Keep Torch there for simulator construction, stepping, learner and teardown.
    with torch.cuda.stream(stream):
        yield
    caller.wait_stream(stream)


def autocast_mlp(module):
    if getattr(module, "_bf16_mlp", False):
        # The Actor, target and WM weights can be frozen/unfrozen each iteration.
        # Recreate their BF16 casts in each MLP call.
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


def compile_kernel(fn, *, preserve_eager_rounding=False):
    # Keep the learner independent of MJLab's separate CUDA Graph support.
    options = {"triton.cudagraphs": False}
    if preserve_eager_rounding:
        # Triton FMA can round a rematerialized wheel extremum differently
        # from the saved forward value used by PyTorch's reduction backward.
        options["emulate_precision_casts"] = True
    return torch.compile(fn, dynamic=False, fullgraph=True, options=options)


def learner_execution_modes(args):
    """Resolve independent overrides and the legacy grouped compile modes."""
    legacy = args.compile_learning
    wm = getattr(args, "wm_execution", None)
    critic = getattr(args, "compile_critic_loss", None)
    returns = getattr(args, "compile_lambda_returns", None)
    if wm is None:
        wm = "fixed_shape_compiled" if legacy in ("wm", "all") else "dynamic_eager"
    return wm, legacy == "all" if critic is None else critic, legacy == "all" if returns is None else returns


def initialize_learner(learner):
    args = learner.args
    learner.target._share_rollout_inputs = args.execution == "queued"
    if args.precision == "bf16":
        for module in (learner.actor, learner.critic, learner.target, learner.model):
            module._bf16_mlp = True
    wm_execution, compile_critic, compile_lambda = learner_execution_modes(args)
    learner.execution_modes = {
        "wm_execution": wm_execution,
        "wm_fixed_shape_path_installed": wm_execution != "dynamic_eager",
        "wm_compiled": wm_execution == "fixed_shape_compiled",
        "critic_loss_compiled": bool(compile_critic),
        "lambda_returns_compiled": bool(compile_lambda),
        "imagination_requested_compiled": bool(args.compile_imagination),
        "imagination_compiled": False,
        "execution": args.execution,
        "precision": args.precision,
    }
    if wm_execution == "fixed_shape_eager":
        learner.model._fixed_wm_step = fixed_wm_step
    elif wm_execution == "fixed_shape_compiled":
        learner.model._fixed_wm_step = compile_kernel(
            fixed_wm_step, preserve_eager_rounding=getattr(learner.model, "structured_dynamics", False))
    elif wm_execution != "dynamic_eager":
        raise ValueError(f"Unsupported WM execution mode: {wm_execution}")

    learner.critic_loss = compile_kernel(critic_loss) if compile_critic else critic_loss
    if compile_lambda:
        from .imagine import lambda_returns
        learner.target._lambda_returns = compile_kernel(lambda_returns)


def critic_loss(critic, inputs, targets, indices):
    prediction = critic(inputs[indices]).squeeze(-1)
    selected = targets[indices]
    if selected.ndim == 2:
        values, active = selected.unbind(-1)
        return ((prediction - values).square() * active).sum() / active.sum().clamp_min(1)
    return F.mse_loss(prediction, selected)


def mask_rows(tensor, mask):
    return torch.where(mask[:, None], tensor, 0.)


def mask_state_rows(state, mask):
    """Use an upright finite sentinel for inactive rows to avoid singular angles."""
    sentinel = torch.zeros_like(state)
    sentinel[:, 3] = -1.
    return torch.where(mask[:, None], state, sentinel)


def fixed_wm_step(model, field, state, pose, context, action, previous,
                  next_state, pose_delta, contacts, label,
                  current, collision_prefix, label_valid, dt=None, decimation=None):
    """One autoregressive WM step for the Blind contact and collision heads."""
    from .terrain import advance_pose

    usable = collision_prefix & label_valid & torch.isfinite(label).all(-1)
    active = current | usable
    state = mask_state_rows(state, active)
    pose = mask_rows(pose, active)
    model_context = mask_rows(context, active)
    if getattr(model, "structured_dynamics", False):
        # This base sample is shared by the scan, wheel geometry, target
        # encoding and structured height integration for this predicted state.
        ground_base = field.sample(pose[:, :2])
        terrain = field.features(state, pose, ground_base)
        model_context = torch.cat((model_context, terrain), -1)
        raw, contact, collision = model._raw(
            state, mask_rows(action, active), mask_rows(previous, active), model_context,
        )
        target = model.encode_targets(state, mask_state_rows(next_state, current), pose,
                                      mask_rows(pose_delta, current), field, dt, decimation,
                                      ground_base=ground_base)
        error = mask_rows(raw - target, current)
        pred, delta, next_pose = model.integrate(state, pose, raw, field, dt, decimation,
                                                 ground_base=ground_base)
    else:
        model_context = torch.cat((model_context, field.scan(state, pose)), -1)
        pred, delta, contact, collision = model.forward_all(
            state, mask_rows(action, active), mask_rows(previous, active), model_context,
        )
        error = torch.cat((mask_rows(pred, current) - mask_rows(next_state, current),
                           mask_rows(delta, current) - mask_rows(pose_delta, current)), -1)
        next_pose = advance_pose(mask_rows(pose, current), mask_rows(delta, current))
    dynamics = (error / model.output_norm.scale).square().mean(-1).sum()

    finite_contacts = current & torch.isfinite(contacts).all(-1)
    contact_output = mask_rows(contact, finite_contacts)
    contacts = mask_rows(contacts, finite_contacts)
    classification = F.binary_cross_entropy_with_logits(
        contact_output[:, :4], contacts[:, :4], reduction="none",
    ).mean(-1)
    force = F.smooth_l1_loss(
        contact_output[:, 4:], torch.asinh(contacts[:, 4:] / 100.), reduction="none",
    ).mean(-1)
    auxiliary = torch.where(finite_contacts, classification + force, 0.).sum()
    logits = mask_rows(collision, usable)
    labels = mask_rows(label, usable)
    collision_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    collision_loss = mask_rows(collision_loss, usable).sum()
    return (
        mask_rows(pred, current), next_pose, dynamics + .1 * auxiliary, collision_loss,
        torch.where(finite_contacts, classification.detach(), 0.).sum(),
        torch.where(finite_contacts, force.detach(), 0.).sum(),
        usable.sum(), labels.sum(), mask_rows(logits.detach().sigmoid(), usable).sum(),
    )


def fixed_wm_loss_parts(model, batch, field, valid, dt=None, decimation=None):
    """Reduce over exactly the reference valid prefix and first collision label."""
    prefix = torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), 1)
    state, pose = batch["state"][:, 0], batch["world_pose"][:, 0]
    context = batch["context"][:, 0]
    total = next(model.parameters()).sum() * 0.
    totals = (total,) + (total.detach(),) * 6
    for t in range(valid.shape[1]):
        state, pose, *values = model._fixed_wm_step(
            model, field, state, pose, context, batch["action"][:, t], batch["previous"][:, t],
            batch["next"][:, t], batch["pose"][:, t], batch["next_contacts"][:, t],
            batch["collision"][:, t], valid[:, t], prefix[:, t],
            batch["collision_valid"][:, t, 0].bool(), dt, decimation,
        )
        totals = tuple(a + b for a, b in zip(totals, values))
    return (*totals, valid.sum())
