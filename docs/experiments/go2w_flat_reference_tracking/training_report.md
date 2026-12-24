# Training report

No formal 45,000-iteration training run was started. The configured budget is
45,000 iterations with 2,048 environments, H32 imagination, FP32 execution,
and the flat-only pure reference reward.

The completed GPU smoke used the `go2_unilab` Conda environment, an NVIDIA
RTX 4070 SUPER, four environments, and one WM-only iteration. It collected 300
warmup steps into Replay, compiled the fixed-shape World Model, completed the
update, and saved `ckpt_000001.pt`. The final smoke metrics were `wm_loss=5.749`,
`wm_err8=16.315`, and wall time about 3 seconds. This is an engineering smoke
result and is not a policy-quality result.
