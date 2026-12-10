#!/usr/bin/env bash
# One-time Go2W job for 2026-12-11 04:00 China Standard Time.
set -Eeuo pipefail
umask 027

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
job=Dec11_0400_5h
base="$repo/logs/tgi_blind_v1"
job_dir="$base/${job}_schedule"
run_dir="$base/$job"
manifest="$job_dir/validated.json"
profile="$repo/src/unisupermimic/conf/supermimic/task/go2w_velocity/go2w_tgi_blind_v1.yaml"
conda_root=/home/yifeiy/miniconda3
target_epoch=1796932800

mkdir -p -- "$job_dir"
exec 8>>"$job_dir/launch.lock"
if ! flock -n 8; then
    printf '%s\tSKIPPED\t%s\n' "$(date -Is)" 'same scheduled job already holds the lock' \
        >>"$job_dir/status.tsv"
    exit 75
fi

record() {
    printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" >>"$job_dir/status.tsv"
}

skip() {
    record SKIPPED "$*"
    printf 'Go2W %s skipped: %s\n' "$job" "$*" >&2
    exit 75
}

verify_manifest() {
    cd -- "$repo"
    local commit branch
    commit="$(git rev-parse HEAD)"
    branch="$(git branch --show-current)"
    [[ "$branch" == experiment/go2w-tgi-blind-v1 ]] || skip "unexpected branch $branch"
    [[ -z "$(git status --porcelain --untracked-files=normal -- src tools)" ]] ||
        skip "worktree source or tools differ from the validated commit"
    [[ -f "$manifest" ]] || skip "GPU validation manifest is absent"
    /usr/bin/python3 - "$manifest" "$commit" "$profile" "$target_epoch" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

manifest, commit, profile, target = sys.argv[1:]
data = json.loads(Path(manifest).read_text())
if data["approved"] is not True or data["commit"] != commit:
    raise SystemExit("GPU validation approval or commit differs")
if data["profile_sha256"] != hashlib.sha256(Path(profile).read_bytes()).hexdigest():
    raise SystemExit("V1 profile fingerprint differs")
if data["completed_epoch"] >= int(target):
    raise SystemExit("GPU validation finished after the start deadline")
required = {"a_h8", "a_h16", "a_h32", "b_physics", "c_selected", "d_short"}
if not required <= set(data["evidence"]):
    raise SystemExit("Missing validation stage evidence")
for row in data["evidence"].values():
    if row["passed"] is not True:
        raise SystemExit("A required validation stage failed")
    if hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]:
        raise SystemExit("GPU evidence fingerprint differs")
config = data["training"]
if config["num_envs"] not in (1024, 2048, 4096) or config["horizon"] != 8:
    raise SystemExit("Unexpected validated environment count or horizon")
for key in ("num_envs", "horizon", "wm_batch", "pi_batch", "min_gpu_free_mib",
            "min_ram_available_mib", "min_disk_free_gib"):
    value = config[key]
    if type(value) is not int or value <= 0:
        raise SystemExit(f"Invalid validated setting {key}")
    print(value)
print(commit)
PY
}

if [[ "${1-}" == "--verify" && "$#" == 1 ]]; then
    verify_manifest
    exit
fi
[[ "$#" == 0 ]] || skip "unexpected script arguments"
now="$(date +%s)"
(( now >= target_epoch && now <= target_epoch + 120 )) ||
    skip "outside the 04:00 CST start window"

settings="$(verify_manifest 2>>"$job_dir/launcher.stderr.log")" ||
    skip "validation approval failed (see launcher.stderr.log)"
mapfile -t values <<<"$settings"
(( ${#values[@]} == 8 )) || skip "incomplete validation settings"
read -r total used < <(nvidia-smi -i 0 --query-gpu=memory.total,memory.used \
    --format=csv,noheader,nounits | tr -d ',') ||
    skip "GPU unavailable"
pids="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ||
    skip "GPU process query failed"
[[ -z "${pids//[[:space:]]/}" ]] ||
    skip "GPU occupied by compute PID(s) ${pids//$'\n'/,}"
[[ "$total" =~ ^[0-9]+$ && "$used" =~ ^[0-9]+$ ]] || skip "invalid GPU memory read"
(( total - used >= values[4] )) || skip "GPU free memory below validated requirement"

available_kib="$(awk '$1 == "MemAvailable:" {print $2}' /proc/meminfo)"
disk_kib="$(df -Pk "$base" | awk 'NR == 2 {print $4}')"
[[ "$available_kib" =~ ^[0-9]+$ && "$disk_kib" =~ ^[0-9]+$ ]] ||
    skip "invalid host resource read"
(( available_kib >= values[5] * 1024 )) || skip "host available RAM below validated requirement"
(( disk_kib >= values[6] * 1024 * 1024 )) || skip "free disk below validated requirement"
[[ ! -e "$run_dir" ]] || skip "formal run directory already exists"
if ps -C python -C python3 -o args= | awk -v dest="$run_dir" \
    'index($0, "tools.train_go2w_tgi_blind_v1") && index($0, dest) {found=1} END {exit !found}'; then
    skip "same formal training is already running"
fi

cd -- "$repo"
trap 'record FAILED "launcher setup failed near line $LINENO"' ERR
# Conda activation hooks are not required to be nounset-safe.
set +u
source "$conda_root/etc/profile.d/conda.sh"
conda activate "$conda_root/envs/go2_unilab"
set -u
export PATH="$conda_root/envs/go2_unilab/bin:/usr/bin:/bin"
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WARP_CACHE_PATH="$repo/logs/tgi_gpu_validation/warp-cache"

cmd=("$conda_root/envs/go2_unilab/bin/python" -u -m tools.train_go2w_tgi_blind_v1
     --output "$run_dir" --seconds 18000 --eval-every 1800
     "algo.num_envs=${values[0]}" "algo.horizon=${values[1]}"
     "algo.wm_batch=${values[2]}" "algo.pi_batch=${values[3]}")
{
    printf 'commit=%s\n' "${values[7]}"
    printf 'started_at=%s\n' "$(date -Is)"
    printf 'command='
    printf '%q ' "${cmd[@]}"
    printf '\n'
} >"$job_dir/launch.log"
record STARTING "commit=${values[7]} environments=${values[0]} gpu_initial_used_mib=$used"

live_pids="$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)" ||
    skip "final GPU process query failed"
[[ -z "${live_pids//[[:space:]]/}" ]] || skip "GPU became occupied during launcher setup"
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu \
    --format=csv,noheader,nounits -l 10 >"$job_dir/gpu_10s.csv" 2>"$job_dir/gpu_monitor.stderr.log" &
monitor_pid=$!
"${cmd[@]}" >>"$job_dir/training.stdout.log" 2>>"$job_dir/training.stderr.log" &
training_pid=$!
trap - ERR
printf 'pid=%s\n' "$training_pid" >>"$job_dir/launch.log"
record RUNNING "pid=$training_pid"

stop_monitor() {
    kill -TERM "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
}
request_stop() {
    record SIGNAL "requesting graceful checkpoint from pid=$training_pid"
    kill -TERM "$training_pid" 2>/dev/null || true
}
trap stop_monitor EXIT
trap request_stop INT TERM

set +e
wait "$training_pid"
exit_code=$?
while kill -0 "$training_pid" 2>/dev/null; do
    wait "$training_pid"
    exit_code=$?
done
set -e
printf 'ended_at=%s\nexit_status=%s\n' "$(date -Is)" "$exit_code" >>"$job_dir/launch.log"
if (( exit_code != 0 )); then
    record FAILED "exit_status=$exit_code (see training.stderr.log)"
    exit "$exit_code"
fi
if [[ -s "$run_dir/last.pt" && -s "$run_dir/latest_actor.pt" && -s "$run_dir/best.pt" ]] &&
    /usr/bin/python3 -c 'import json,sys; x=json.load(open(sys.argv[1])); sys.exit(not (x["budget_reached"] and x["wall_time"] >= 18000))' \
        "$run_dir/summary.json"; then
    record COMPLETED "five-hour active budget reached and checkpoints present"
else
    record INCOMPLETE "exited cleanly without full budget or required artifacts"
    exit 1
fi
