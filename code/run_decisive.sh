#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TR=$HOME/SOC-MLD_work/data/traces_3day.csv
OUT=$HOME/SOC-MLD_work/data/decisive_3day
STEPS=200000
S="0 1 2 3 4"
mkdir -p "$OUT"
run() { local name=$1; shift; local d="$OUT/$name"
  if [ -f "$d/sup/summary.csv" ]; then echo "[bo qua] $name (da xong)"; return; fi
  echo "[$(date '+%F %T')] BAT DAU $name"
  python3 train_agents.py --traces "$TR" --timesteps "$STEPS" --reward-mode sparse \
    --test-frac 0.3 --split-seed 0 --out "$d" "$@" > "$d.train.log" 2>&1
  python3 supervised_baseline.py --run-dir "$d" --out "$d/sup" > "$d.eval.log" 2>&1
  echo "[$(date '+%F %T')] XONG    $name"; }

run E1_main          --algos dqn ppo --seeds $S
run E6_loco_flood    --algos ppo --seeds $S --holdout-scenarios ACK_FLOOD ICMP_FLOOD SYN_FLOOD ICMP_FRAG ICMP_PING SLOW_SYN
run E6_loco_scan     --algos ppo --seeds $S --holdout-scenarios MASSCAN SYN_SCAN TCP_SCAN UDP_SCAN SERVICE_ENUM OS_DETECTION DECOY_SCAN BANNER_GRAB TLS_FINGERPRINT
run E6_loco_webrecon --algos ppo --seeds $S --holdout-scenarios DIR_ENUM WEB_CRAWL WEB_FINGERPRINT WAF_DETECT
run E6_loco_webinj   --algos ppo --seeds $S --holdout-scenarios SQLI_ATTEMPT SQLMAP SQLI_EVASION SQLMAP_EVASION XSS_ATTEMPT REFLECTED_XSS XSS_EVASION LFI_ATTEMPT LFI_EVASION PATH_TRAVERSAL CMD_INJECTION SSRF_ATTEMPT HPP_ATTACK HEADER_INJECTION HTTP_SMUGGLING
run E6_loco_webauth  --algos ppo --seeds $S --holdout-scenarios WEB_BRUTEFORCE SSH_BRUTEFORCE CREDENTIAL_STUFFING SLOW_BRUTEFORCE
run E6_loco_adaptive --algos ppo --seeds $S --holdout-scenarios ADV_LOWSLOW ADV_MIMIC ADV_ROTATE ADV_WAIT SLOWLORIS UA_ROTATION UA_SPOOF
echo "[$(date '+%F %T')] HOAN TAT DECISIVE"
