#!/usr/bin/env bash
# DSRL smoke test: checks that the DSRL code path runs end to end on this checkout.
#   1. CPU unit tests (noise policy, shared SAC, trainer monitor, Dynamic LIBERO v2 config)
#   2. short training on train_v1 (600 control steps, SAC updates start after 20 decisions)
#   3. evaluation of the checkpoint written by step 2 (1 episode, +x 2cm)
#   4. regression: Frozen Base on +x 2cm, episodes 0-1, must reproduce the committed test
#      results (docs/evidence/dsrl_test/T_episodes.csv) exactly
#   5. regression with a trained checkpoint, only when results/dsrl_train_v1_s42 exists
#      (server only): s42_val on +y 4cm, episodes 0-1
# Steps 2-5 need a GPU (about 2.5 GB). Without a GPU index the script waits for a free one.
# usage: bash scripts/smoke_dsrl.sh [gpu index]      (run from anywhere; takes about 10 minutes)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
MIN_FREE_MIB=5000
OUT=results/dsrl_smoke/$(date '+%Y%m%d_%H%M%S')
mkdir -p "$OUT"
FAILED=0
say() { echo "[$(date '+%F %T')] $*"; }
check() {  # check <name> <command...>
  local name=$1; shift
  if "$@" > "$OUT/$name.log" 2>&1; then say "PASS $name"; else say "FAIL $name (see $OUT/$name.log)"; FAILED=1; fi
}

say "checkout: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), output: $OUT"
source scripts/server_env.sh 0
check unit_tests env CUDA_VISIBLE_DEVICES="" "$PY" -B -m pytest -q -p no:cacheprovider \
  tests/test_noise_policy.py tests/test_sac.py tests/test_training_monitor.py tests/test_dynamic_libero_v2.py

GPU=${1:-}
while [ -z "$GPU" ]; do
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t, -k2 -n -r | head -1 | awk -F', ' -v m="$MIN_FREE_MIB" '$2 >= m {print $1}')
  [ -n "$GPU" ] || { say "no GPU with ${MIN_FREE_MIB} MiB free, waiting"; sleep 60; }
done
source scripts/server_env.sh "$GPU"
say "using GPU $GPU"

check train "$PY" -B train_dsrl.py --seed 0 --total-env-steps 600 --warmup-steps 200 --batch-size 16 \
  --checkpoint-every 100 --log-every 50 --run-dir "$OUT/train"
check train_outputs "$PY" -B - "$OUT/train" <<'PY'
import csv, json, math, sys
from pathlib import Path
run = Path(sys.argv[1])
for name in ("config.json", "base_config.json", "episodes.csv", "budget.csv", "summary.json"):
    assert (run / name).exists(), f"missing {name}"
rows = list(csv.DictReader(open(run / "train.csv")))
updated = [r for r in rows if int(float(r["grad_updates"])) > 0]
assert updated, "no SAC update was logged"
for key in ("actor_loss", "critic_loss", "q1_mean", "entropy"):
    assert all(math.isfinite(float(r[key])) for r in updated), f"non-finite {key}"
# train.csv is written every few decisions; the budget actually spent is in summary.json
summary = json.loads((run / "summary.json").read_text())
assert summary["control_steps"] >= 600, "budget not reached"
assert summary["grad_updates"] > 0 and summary["actor_changed"], "actor was not updated"
assert summary["vla_frozen"], "VLA weights changed"
ckpts = sorted((run / "checkpoints").glob("ckpt_*.pt"))
assert ckpts, "no checkpoint written"
print(f"updates={summary['grad_updates']} control_steps={summary['control_steps']} "
      f"decisions={summary['decisions']} last={ckpts[-1].name}")
PY
CKPT=$(ls "$OUT"/train/checkpoints/ckpt_*.pt 2>/dev/null | sort | tail -1)
if [ -n "$CKPT" ]; then
  check eval_checkpoint "$PY" -B scripts/eval_dsrl.py --policy "$CKPT" --set primary --condition=+x2 \
    --episodes 1 --out "$OUT/eval_checkpoint.json"
else
  say "FAIL eval_checkpoint (no checkpoint from training)"; FAILED=1
fi

compare() {  # compare <report.json> <policy name in T_episodes.csv> <condition>
  "$PY" -B - "$1" "$2" "$3" <<'PY'
import csv, json, sys
report, policy, cond = sys.argv[1:]
want = {int(r["episode"]): (int(r["success"]), int(r["env_steps"]), r["initial_state_hash"])
        for r in csv.DictReader(open("docs/evidence/dsrl_test/T_episodes.csv"))
        if r["policy"] == policy and r["condition"] == cond}
for e in json.load(open(report))["conditions"][cond]["episodes"]:
    got = (int(bool(e["success"])), e["env_steps"], e["initial_state_hash"][:12])
    print(policy, cond, e["episode"], "got", got, "recorded", want[e["episode"]])
    assert got == want[e["episode"]], "differs from the recorded test result"
PY
}
check eval_base "$PY" -B scripts/eval_dsrl.py --policy base --set primary --condition=+x2 --episodes 2 \
  --out "$OUT/eval_base.json"
check regression_base compare "$OUT/eval_base.json" base +x2
S42=results/dsrl_train_v1_s42/checkpoints/ckpt_00001500.pt
if [ -f "$S42" ]; then
  check eval_s42_val "$PY" -B scripts/eval_dsrl.py --policy "$S42" --set distance_4cm --condition=+y4 \
    --episodes 2 --out "$OUT/eval_s42_val.json"
  check regression_s42_val compare "$OUT/eval_s42_val.json" s42_val +y4
else
  say "SKIP regression_s42_val ($S42 not on this machine)"
fi

if [ "$FAILED" -eq 0 ]; then say "SMOKE TEST PASSED"; else say "SMOKE TEST FAILED"; fi
exit "$FAILED"
