#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TR=${TRACES:-$HOME/SOC-MLD_work/data/traces_all.csv}
OUT=${OUTROOT:-$HOME/SOC-MLD_work/data/final_exp}
STEPS=${STEPS:-100000}; TEST_RUNS=${TEST_RUNS:-run4}; SEEDS=${SEEDS:-0}
run() { local name=$1; shift; local d="$OUT/$name"
  if [ -f "$d/sup/summary.csv" ]; then echo "[bo qua] $name"; return; fi
  echo "[$(date '+%F %T')] BAT DAU $name"
  python3 train_agents.py --traces "$TR" --timesteps "$STEPS" --reward-mode sparse \
    --test-runs $TEST_RUNS --out "$d" --algos ppo --seeds $SEEDS "$@" > "$d.train.log" 2>&1
  python3 supervised_baseline.py --run-dir "$d" --out "$d/sup" > "$d.eval.log" 2>&1
  echo "[$(date '+%F %T')] XONG    $name"; }
scen=$(python3 -c "import pandas as pd; d=pd.read_csv('$TR',usecols=['kind','scenario','is_attack']); print(' '.join(sorted(d[(d.kind=='main')&(d.is_attack==1)].scenario.unique())))")
for sc in $scen; do run "E6_loso_${sc}" --holdout-scenarios "$sc"; done
run "E6_loso_CAT-flood"    --holdout-scenarios ACK_FLOOD ICMP_FLOOD SYN_FLOOD ICMP_FRAG ICMP_PING SLOW_SYN
run "E6_loso_CAT-scan"     --holdout-scenarios MASSCAN SYN_SCAN TCP_SCAN UDP_SCAN SERVICE_ENUM OS_DETECTION DECOY_SCAN BANNER_GRAB TLS_FINGERPRINT
run "E6_loso_CAT-webrecon" --holdout-scenarios DIR_ENUM DIR_FUZZ WEB_SCAN WEB_CRAWL WEB_FINGERPRINT WAF_DETECT
run "E6_loso_CAT-webinj"   --holdout-scenarios SQLI_ATTEMPT SQLMAP SQLI_EVASION SQLMAP_EVASION XSS_ATTEMPT REFLECTED_XSS XSS_EVASION LFI_ATTEMPT LFI_EVASION PATH_TRAVERSAL CMD_INJECTION SSRF_ATTEMPT HPP_ATTACK HEADER_INJECTION HTTP_SMUGGLING
run "E6_loso_CAT-webauth"  --holdout-scenarios WEB_BRUTEFORCE SSH_BRUTEFORCE CREDENTIAL_STUFFING SLOW_BRUTEFORCE
run "E6_loso_CAT-adaptive" --holdout-scenarios ADV_LOWSLOW ADV_MIMIC ADV_ROTATE ADV_WAIT SLOWLORIS UA_ROTATION UA_SPOOF
echo "[$(date '+%F %T')] HOAN TAT"
