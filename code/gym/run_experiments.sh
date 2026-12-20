#!/usr/bin/env bash
# Chay cac thi nghiem theo gop y cua thay (xem KE_HOACH_SUA.md):
#   seeds    (2.3) sparse, DQN + PPO, 10 seed
#   lambda   (5.1) sparse + phat soft-FP lambda = 0.25 / 0.5 / 1 / 2, PPO 5 seed  -> Pareto
#   dense    (5.2) dense mac dinh / bonus 1 lan / PBRS / PBRS + lambda=1, PPO 5 seed
#   features (4.4) bo tung nhom dac trung, PPO 5 seed
#   actions  (4.3) gioi han khong gian hanh dong, PPO 5 seed
#   loso     (4.5) leave-one-scenario-out ca 44 kich ban, PPO 3 seed (LAU ~5 gio)
# Moi thi nghiem: train_agents.py roi supervised_baseline.py (danh gia theo vet,
# kem classifier cung split / cung nhom dac trung).
# Thi nghiem da xong (co sup/summary.csv) se duoc bo qua -> chay lai an toan khi bi ngat.
#
# Dung (tu thu muc gym/, da source ~/rl-venv/bin/activate):
#   nohup bash run_experiments.sh seeds lambda dense features actions > exp.log 2>&1 &
#   nohup bash run_experiments.sh loso > exp_loso.log 2>&1 &
#   tail -f exp.log
set -euo pipefail
cd "$(dirname "$0")"

TR=${TRACES:-$HOME/SOC-MLD_work/data/run1_2026-10-22/traces_full_v2.csv}
OUT=${OUTROOT:-$HOME/SOC-MLD_work/data/run1_2026-10-22/exp}
STEPS=${STEPS:-200000}
SEEDS5="0 1 2 3 4"
SEEDS10="0 1 2 3 4 5 6 7 8 9"
mkdir -p "$OUT"
[ -f "$TR" ] || { echo "Khong thay traces: $TR"; exit 1; }

run() {  # run <ten> <tham so them cho train_agents.py ...>
  local name=$1; shift
  local d="$OUT/$name"
  if [ -f "$d/sup/summary.csv" ]; then echo "[bo qua] $name (da xong)"; return; fi
  echo "[$(date '+%F %T')] BAT DAU $name"
  python3 train_agents.py --traces "$TR" --timesteps "$STEPS" --reward-mode sparse \
      ${TEST_RUNS:+--test-runs $TEST_RUNS} --out "$d" "$@" > "$d.train.log" 2>&1
  python3 supervised_baseline.py --run-dir "$d" --out "$d/sup" > "$d.eval.log" 2>&1
  echo "[$(date '+%F %T')] XONG    $name"
}

groups=("$@")
[ ${#groups[@]} -eq 0 ] && groups=(seeds lambda dense features actions)

for g in "${groups[@]}"; do
  case "$g" in
    seeds)
      run E1_sparse_10seeds --algos dqn ppo --seeds $SEEDS10 ;;
    lambda)
      for lam in 0.25 0.5 1 2; do
        run "E2_lambda_${lam}" --algos ppo --seeds $SEEDS5 --soft-fp-penalty "$lam"
      done ;;
    dense)
      run E3_dense_default --algos ppo --seeds $SEEDS5 --reward-mode dense
      run E3_dense_once    --algos ppo --seeds $SEEDS5 --reward-mode dense --dense-variant once
      run E3_pbrs          --algos ppo --seeds $SEEDS5 --reward-mode dense --dense-variant pbrs
      run E3_pbrs_lambda1  --algos ppo --seeds $SEEDS5 --reward-mode dense --dense-variant pbrs \
          --soft-fp-penalty 1 ;;
    features)
      for grp in L3L4_flow L7_payload L7_time NIDS session; do
        run "E4_drop_${grp}" --algos ppo --seeds $SEEDS5 --drop-groups "$grp"
      done ;;
    actions)
      run E5_act_Allow_Block          --algos ppo --seeds $SEEDS5 --actions Allow Block
      run E5_act_Allow_Redirect_Block --algos ppo --seeds $SEEDS5 --actions Allow Redirect Block
      run E5_act_Allow_RateLimit_Block --algos ppo --seeds $SEEDS5 --actions Allow RateLimit Block ;;
    loso)
      scen=$(python3 -c "
import pandas as pd
d = pd.read_csv('$TR', usecols=['kind', 'scenario', 'is_attack'])
print(' '.join(sorted(d[(d.kind == 'main') & (d.is_attack == 1)].scenario.unique())))")
      for sc in $scen; do
        run "E6_loso_${sc}" --algos ppo --seeds 0 1 2 --holdout-scenarios "$sc"
      done ;;
    *) echo "Nhom khong ton tai: $g"; exit 1 ;;
  esac
done
echo "[$(date '+%F %T')] HOAN TAT: ${groups[*]}"
