#!/usr/bin/env bash
# range_watch.sh - canh range suot buoi thu. Chay tren HOST:  sudo bash range_watch.sh
# Ly do: 04/11/2026 card ens33 rot luc 11:18:41 giua SYN_FLOOD, IP phu .50 khong duoc gan lai, hong 38 vet.
# Moi 5 giay: (1) IP muc tieu con tren card khong, mat thi GAN LAI; (2) nginx con chay khong;
#             (3) access.log con dong moi khong (nguoi dung thuong phai dang chay). Loi -> keu chuong + ghi log.
# LOG dung lam bang chung: moi khoang OUTAGE phai bi loai khoi du lieu (check_run.py tu doc).
set -u
IFACE="${IFACE:-ens33}"; VIP="${VIP:-192.168.70.50}"; PREFIX="${PREFIX:-24}"
ACCESS="${ACCESS:-/var/log/nginx/access.log}"; STALE="${STALE:-30}"
LOG="${LOG:-/var/log/range_watch.csv}"
[[ $EUID -eq 0 ]] || { echo "Can sudo"; exit 1; }
[[ -s "$LOG" ]] || echo "epoch,time,event,detail" > "$LOG"
ev() { echo "$(date +%s),$(date '+%F %T'),$1,$2" >> "$LOG"; echo "$(date '+%T') $1 $2"; }
bad=""; ev START "$IFACE $VIP"
trap 'ev STOP ""; exit 0' INT TERM
while true; do
    why=""
    [[ "$(cat /sys/class/net/$IFACE/carrier 2>/dev/null)" == 1 ]] || why="mat_link"
    if ! ip -4 addr show dev "$IFACE" | grep -q "inet $VIP/"; then
        why="$why mat_IP"
        ip addr add "$VIP/$PREFIX" dev "$IFACE" label "$IFACE:fw" 2>/dev/null && ev REPAIR "gan lai $VIP"
    fi
    pgrep -x nginx >/dev/null || why="$why nginx_tat"
    age=$(( $(date +%s) - $(stat -c %Y "$ACCESS" 2>/dev/null || echo 0) ))
    (( age > STALE )) && why="$why access_log_im_${age}s"
    if [[ -n "$why" && -z "$bad" ]]; then ev OUTAGE_BEGIN "$why"; bad=1
    elif [[ -z "$why" && -n "$bad" ]]; then ev OUTAGE_END ""; bad=""; fi
    [[ -n "$bad" ]] && printf '\a!!! RANGE HONG: %s -> DUNG thu tren Kali, bao lai\n' "$why"
    sleep 5
done
