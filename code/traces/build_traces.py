#!/usr/bin/env python3
"""build_traces.py - Ghep dac trung tung buoc (socfeat) voi nhan theo KHOANG (exec_log)
-> file traces dung dinh dang SOC-MLD-Gym. Ho tro 3 loai vet (--mode):

  main      : vet khong phong thu. May tan cong -> vet is_attack=1 theo exec_log;
              may hop le (.132) -> vet NORMAL is_attack=0.
  honeypot  : vet thu khi EP Redirect (cach A). Them cot hp_interaction
              = 1 neu buoc co request (attacker tuong tac honeypot).
  ratelimit : vet thu khi EP RateLimit. Them cot reached_web_ratio
              = ti le request KHONG bi 429 (tinh tu access.log that).

Gan nhan moi buoc: cua so [t-10,t), uu tien dot tan cong giao lon nhat (payload
L7 gui ~0,1 s nen phai uu tien hon idle 10 s). Buoc khong giao -> bo.

Thu du lieu moi (gop y cua thay, THIET_KE_THU_DU_LIEU.md) — tuy chon them, mac dinh
giu nguyen hanh vi cu:
  --exec-log a.csv b.csv   nhieu exec_log (Kali + may nguoi dung)
  --labeled-ips auto       gan nhan THEO TUNG IP NGUON (cot src_ip cua exec_log): moi IP
                           chi dung khoang cua chinh no. Kich ban BENIGN_* -> is_attack=0.
                           Dot dai duoc cat thanh cac vet <= --max-steps buoc.
  --run-id run2            them cot run_id va tien to trace_id (split theo dot thu)
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gym"))
sys.path.insert(0, os.path.join(HERE, "..", "socfeat"))
from soc_mld_gym.features import FEATURES  # noqa: E402
from socfeat import parse_nginx_line        # noqa: E402

STEP = 10.0
BENIGN_SCENARIOS = {"idle", "NORMAL"}
BENIGN_PREFIX = "BENIGN_"      # ho so benign moi (benign_profiles.py)
BASE_COLS = ["trace_id", "kind", "scenario", "is_attack", "step"] + FEATURES


def is_benign(scenario):
    return scenario in BENIGN_SCENARIOS or scenario.startswith(BENIGN_PREFIX)


def load_intervals(exec_logs):
    """(exec_id, scenario, start, end, src_ip). Nhieu file -> exec_id them tien to so thu
    tu file de khong trung (mot file -> giu nguyen exec_id nhu cu)."""
    paths = [exec_logs] if isinstance(exec_logs, str) else list(exec_logs)
    out = []
    for k, path in enumerate(paths):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    eid = r["exec_id"] if len(paths) == 1 else f"{k}.{r['exec_id']}"
                    out.append((eid, r["scenario"], float(r["start_epoch"]),
                                float(r["end_epoch"]), (r.get("src_ip") or "").strip()))
                except (KeyError, ValueError):
                    continue
    return out


def best_interval(t, intervals):
    """Uu tien kich ban CO TEN (tan cong hoac NORMAL) hon idle.

    Dot payload L7 (ke ca NORMAL) gui ~0,1 s nen khoang rat ngan; neu so "giao
    lon nhat" voi idle 10 s thi idle luon thang va dot ngan bi bo. Vi vay: neu co
    kich ban khac 'idle' giao voi cua so, lay cai giao lon nhat; khong co thi lay idle.
    """
    lo, hi = t - STEP, t
    best_named, ov_named = None, 0.0
    best_any, ov_any = None, 0.0
    for iv in intervals:
        ov = min(hi, iv[3]) - max(lo, iv[2])
        if ov <= 0:
            continue
        if ov > ov_any:
            ov_any, best_any = ov, iv
        if iv[1] != "idle" and ov > ov_named:
            ov_named, best_named = ov, iv
    return best_named or best_any


def reached_ratio_by_step(access_log, ip):
    """Ti le request KHONG bi 429 cua ip, theo tung buoc 10 s (tinh tu access.log that)."""
    tot, blk = defaultdict(int), defaultdict(int)
    with open(access_log, errors="replace") as f:
        for line in f:
            r = parse_nginx_line(line)
            if r and r["ip"] == ip:
                t = int(math.floor(r["ts"] / STEP) * STEP + STEP)
                tot[t] += 1
                if r["status"] == 429:
                    blk[t] += 1
    return {t: (tot[t] - blk[t]) / tot[t] for t in tot}


def attacker_traces(steps, intervals, kind, reached=None, max_steps=None, prefix=""):
    """Gom buoc may tan cong theo exec_id cua khoang giao lon nhat.

    main      : chi giu scenario tan cong (bo idle/NORMAL cua attacker).
    honeypot/ratelimit: giu CA NORMAL (nguon hop le bi phong thu nham) de env hoc
                phan thuong phat khi redirect/ratelimit nham.
    max_steps: neu dat, dot dai (vd ho so benign chay nhieu phut) cat thanh nhieu vet.
    """
    rows = []
    groups = {}
    for _, s in steps.sort_values("t").iterrows():
        iv = best_interval(s["t"], intervals)
        if iv is None:
            continue
        scen = iv[1]
        if scen == "idle":
            continue
        if kind == "main" and scen in BENIGN_SCENARIOS:
            continue
        groups.setdefault(iv[0], (scen, []))[1].append(s)
    for exec_id, (scenario, srows) in groups.items():
        is_att = 0 if is_benign(scenario) else 1
        chunks = ([srows] if not max_steps else
                  [srows[i:i + max_steps] for i in range(0, len(srows), max_steps)])
        for c, chunk in enumerate(chunks):
            tid = f"{prefix}{kind[0]}{exec_id}_{scenario}" + (f"_c{c}" if len(chunks) > 1 else "")
            rows += _rows(tid, kind, scenario, is_att, chunk, reached)
    return rows


def _rows(tid, kind, scenario, is_att, srows, reached):
    rows = []
    for step, s in enumerate(srows):
        row = {"trace_id": tid, "kind": kind, "scenario": scenario,
               "is_attack": is_att, "step": step, **{k: s[k] for k in FEATURES}}
        if kind == "honeypot":
            row["hp_interaction"] = int(s["f_req_count_10s"] > 0)
        elif kind == "ratelimit":
            row["reached_web_ratio"] = round(reached.get(int(s["t"]), 1.0), 3) if reached else 1.0
        rows.append(row)
    return rows


def benign_traces(steps, max_steps, prefix):
    rows = []
    steps = steps.sort_values("t").reset_index(drop=True)
    cur, tid_n = [], 0

    def flush():
        nonlocal cur, tid_n
        for i in range(0, len(cur), max_steps):
            chunk = cur[i:i + max_steps]
            tid = f"{prefix}{tid_n}"
            tid_n += 1
            for step, s in enumerate(chunk):
                rows.append({"trace_id": tid, "kind": "main", "scenario": "NORMAL",
                             "is_attack": 0, "step": step, **{k: s[k] for k in FEATURES}})
        cur = []

    prev_t = None
    for _, s in steps.iterrows():
        if prev_t is not None and (s["t"] - prev_t > STEP + 0.5):
            flush()
        if s["f_req_count_10s"] > 0:         # hoat dong = co request trong 10 s qua
            cur.append(s)                    # (cua so 10 s de moi phien tach thanh vet rieng)
        elif cur:
            flush()
        prev_t = s["t"]
    flush()
    return rows


def main():
    ap = argparse.ArgumentParser(description="Dung file traces tu steps + exec_log")
    ap.add_argument("--steps", required=True)
    ap.add_argument("--exec-log", required=True, nargs="+", help="mot hoac nhieu exec_log")
    ap.add_argument("--mode", choices=["main", "honeypot", "ratelimit"], default="main")
    ap.add_argument("--access-log", default=None, help="chi mode ratelimit: tinh reached_web_ratio")
    ap.add_argument("--attacker-ip", default="192.168.70.130")
    ap.add_argument("--benign-ips", default="192.168.70.132")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--labeled-ips", default=None,
                    help="'auto' (moi src_ip trong exec_log) hoac danh sach IP, cach nhau dau phay")
    ap.add_argument("--run-id", default=None, help="ten dot thu, vd run2 (split theo dot)")
    ap.add_argument("--out", default="traces_main.csv")
    a = ap.parse_args()
    prefix = f"{a.run_id}_" if a.run_id else ""

    steps = pd.read_csv(a.steps)
    intervals = load_intervals(a.exec_log)

    reached = None
    if a.mode == "ratelimit":
        if not a.access_log:
            ap.error("--mode ratelimit can --access-log de tinh reached_web_ratio")
        reached = reached_ratio_by_step(a.access_log, a.attacker_ip)

    if a.labeled_ips:
        # moi IP nguon chi dung khoang cua chinh no (Kali nhieu IP, ho so benign tung IP)
        ips = (sorted({iv[4] for iv in intervals if iv[4]}) if a.labeled_ips == "auto"
               else [x.strip() for x in a.labeled_ips.split(",") if x.strip()])
        rows = []
        for ip in ips:
            ivs = [iv for iv in intervals if iv[4] == ip]
            rch = reached_ratio_by_step(a.access_log, ip) if a.mode == "ratelimit" else None
            rows += attacker_traces(steps[steps["ip"] == ip], ivs, a.mode, rch,
                                    max_steps=a.max_steps, prefix=prefix)
    else:
        ips = [a.attacker_ip]
        rows = attacker_traces(steps[steps["ip"] == a.attacker_ip], intervals, a.mode, reached,
                               prefix=prefix)
    if a.mode == "main":
        for ip in [x for x in a.benign_ips.split(",") if x.strip()]:
            if ip in ips:
                continue   # IP da co nhan theo khoang -> khong gan NORMAL lan nua
            rows += benign_traces(steps[steps["ip"] == ip], a.max_steps,
                                  prefix=f"{prefix}b_{ip.split('.')[-1]}_")

    cols = list(BASE_COLS)
    if a.mode == "honeypot":
        cols.append("hp_interaction")
    elif a.mode == "ratelimit":
        cols.append("reached_web_ratio")
    df = pd.DataFrame(rows, columns=cols)
    if a.run_id:
        df.insert(0, "run_id", a.run_id)
    df.to_csv(a.out, index=False)

    n_att = df[df["is_attack"] == 1]["trace_id"].nunique()
    n_ben = df[df["is_attack"] == 0]["trace_id"].nunique()
    print(f"[traces/{a.mode}] {len(df)} cua so | {n_att} vet tan cong | {n_ben} vet hop le -> {a.out}")
    for sc, n in df.drop_duplicates("trace_id")["scenario"].value_counts().items():
        print(f"  {sc:<22} {n}")

    try:
        from soc_mld_gym.traces import TraceStore
        if a.mode == "main":
            print("\nTraceStore:\n" + TraceStore.from_csv(a.out).summary())
        else:
            print(f"\n(vet {a.mode}: kiem hop nhat o buoc gop cuoi)")
    except Exception as e:
        print(f"\n[CANH BAO] {e}")


if __name__ == "__main__":
    main()
