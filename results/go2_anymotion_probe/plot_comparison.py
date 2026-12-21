from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent
data = json.loads((root / "second_swing_actual_audit.json").read_text())
planned, physical = data["dense_records"], data["physical_records"]
physical = [r for r in physical if r["t"] <= 2.26]
t = np.array([r["t"] for r in planned])
tp = np.array([r["t"] for r in physical])
q = np.array([r["q"] for r in planned])
qp = np.array([r["qpos"] for r in physical])
feet = np.array([r["foot_pos"] for r in planned])
feetp = np.array([r["foot_pos"] for r in physical])
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
ax = axes[0]
for label, planned_path, replay_path, color in (
    ("Base", q[:, :3], qp[:, :3], "#2166ac"),
    ("FL", feet[:, 0], feetp[:, 0], "#1b9e77"),
    ("FR", feet[:, 1], feetp[:, 1], "#d95f02"),
):
    ax.plot(planned_path[:, 0], planned_path[:, 2], c=color, label=label)
    ax.plot(replay_path[:, 0], replay_path[:, 2], c=color, ls="--", alpha=.85)
    ax.scatter(planned_path[0, 0], planned_path[0, 2], c=color, marker="o", s=18)
ax.axvline(0, color="0.35", lw=2)
ax.axhline(0, color="0.35", lw=2)
ax.set(xlabel="World x (m)", ylabel="World z (m)", title="Planned (solid) and PD replay (dashed)")
ax.set_aspect("equal")
ax.legend(frameon=False)
ax = axes[1]
for k, color in [(0, "#1b9e77"), (1, "#d95f02")]:
    ax.plot(tp, [r["wall"][k] for r in physical], c=color, label=["FL", "FR"][k])
ax.axhline(2.5, color="0.5", ls=":", label="Load threshold")
ax.axvline(.84, color="#b2182b", ls="--", label="First collision")
ax.set(xlabel="Time (s)", ylabel="Normal force (N)", title="Actual wall loads")
ax.legend(frameon=False)
ax=axes[2]
ax.plot(tp, [100*r["base_error_m"] for r in physical], c="#2166ac", label="Base error (cm)")
ax.set(xlabel="Time (s)", ylabel="Position error (cm)", title="Tracking divergence")
ax.axvline(.84, color="#b2182b", ls="--")
other=ax.twinx()
other.plot(tp,[r["orientation_error_deg"] for r in physical],c="#d95f02",label="Orientation error")
other.set_ylabel("Orientation error (deg)",color="#d95f02")
for ax in axes:
    ax.grid(alpha=.18)
fig.suptitle("Go2 90° wall – AnyTO second forefoot transfer pilot", fontsize=13)
fig.savefig(root/"second_swing_comparison.png",dpi=165)
