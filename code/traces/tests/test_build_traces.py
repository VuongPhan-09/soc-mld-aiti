#!/usr/bin/env python3
"""Kiem thu build_traces.py (du lieu gia, khong can range)."""
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "..", "gym"))
import build_traces as bt  # noqa: E402
from soc_mld_gym.features import FEATURES  # noqa: E402

passed = 0


def ok(m):
    global passed
    passed += 1
    print(f"  [OK] {m}")


def write_steps(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "ip"] + FEATURES)
        w.writeheader()
        for t, ip, feats in rows:
            d = {k: 0 for k in FEATURES}
            d.update(feats)
            w.writerow({"t": t, "ip": ip, **d})


def write_exec(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exec_id", "scenario", "start_epoch", "end_epoch", "command"])
        for r in rows:
            w.writerow(r)


def main():
    # best_interval: chon khoang giao lon nhat
    ivs = [("1", "idle", 100.0, 150.0), ("2", "SQLI_ATTEMPT", 150.0, 158.0)]
    assert bt.best_interval(160.0, ivs)[1] == "SQLI_ATTEMPT"   # [150,160): giao SQLi
    assert bt.best_interval(155.0, ivs)[1] == "SQLI_ATTEMPT"   # [145,155): uu tien tan cong hon idle
    assert bt.best_interval(140.0, ivs)[1] == "idle"           # [130,140): chi giao idle
    assert bt.best_interval(90.0, ivs) is None                 # [80,90): khong giao
    # dot tan cong RAT NGAN (0,1 s) van thang idle 10 s nho uu tien tan cong
    short = [("1", "idle", 100.0, 110.0), ("2", "XSS_ATTEMPT", 110.0, 110.1), ("3", "idle", 110.1, 120.0)]
    assert bt.best_interval(120.0, short)[1] == "XSS_ATTEMPT"
    ok("best_interval uu tien dot tan cong hon idle (ca dot rat ngan)")

    with tempfile.TemporaryDirectory() as d:
        steps = os.path.join(d, "steps.csv")
        elog = os.path.join(d, "exec.csv")
        out = os.path.join(d, "traces.csv")
        # attacker .130: idle [1000,1010], SQLI [1012,1030], idle [1032,1042]
        # benign .132: hoat dong rai rac
        T0 = 1000.0
        srows = []
        for k in range(12):   # buoc 1010..1120
            t = T0 + 10 * (k + 1)
            sqli = 1 if 1012 <= t - 10 < 1030 or 1012 < t <= 1030 else 0
            srows.append((int(t), "192.168.70.130",
                          {"f_has_sqli": 1 if 1012 <= t <= 1040 else 0,
                           "f_req_count_60s": 5 if 1012 <= t <= 1040 else 0}))
        # benign: 3 buoc hoat dong, nghi, 2 buoc hoat dong
        for t in (1200, 1210, 1220, 1260, 1270):
            srows.append((t, "192.168.70.132", {"f_req_count_60s": 3}))
        write_steps(steps, srows)
        write_exec(elog, [
            ("1", "idle", "1000.0", "1010.0", "sleep 10"),
            ("2", "SQLI_ATTEMPT", "1012.0", "1030.0", "python3 -c 'x,y\nz'"),  # lenh nhieu dong
            ("3", "idle", "1032.0", "1042.0", "sleep 10"),
        ])

        r = subprocess.run([sys.executable, os.path.join(ROOT, "build_traces.py"),
                            "--steps", steps, "--exec-log", elog, "--out", out,
                            "--max-steps", "3"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))

        # 1. Cot dung dinh dang gym
        assert list(rows[0]) == bt.OUT_COLS
        ok("file traces dung cot dinh dang gym")

        # 2. Co vet SQLi is_attack=1, khong co vet idle tu attacker
        att = [r for r in rows if r["is_attack"] == "1"]
        assert att and all(r["scenario"] == "SQLI_ATTEMPT" for r in att)
        assert all(r["trace_id"].startswith("a2_") for r in att)
        ok(f"vet tan cong: {len(att)} cua so, deu SQLI_ATTEMPT, khong co idle attacker")

        # 3. Exec_log nhieu dong van doc dung (khong vo nhan)
        iv = bt.load_intervals(elog)
        assert len(iv) == 3 and iv[1][1] == "SQLI_ATTEMPT"
        ok("doc exec_log co truong lenh nhieu dong -> dung 3 khoang")

        # 4. Vet hop le tu .132, is_attack=0, scenario NORMAL, chia theo max-steps
        ben = [r for r in rows if r["is_attack"] == "0"]
        assert ben and all(r["scenario"] == "NORMAL" for r in ben)
        bt_ids = {r["trace_id"] for r in ben}
        assert all(t.startswith("b_132_") for t in bt_ids)
        # 3 buoc + 2 buoc, max-steps 3 -> it nhat 2 vet
        assert len(bt_ids) >= 2
        ok(f"vet hop le: {len(ben)} cua so, {len(bt_ids)} vet NORMAL tu .132")

        # 5. step tang 0,1,2 trong moi vet
        from collections import defaultdict
        bytid = defaultdict(list)
        for r in rows:
            bytid[r["trace_id"]].append(int(r["step"]))
        assert all(v == list(range(len(v))) for v in bytid.values())
        ok("step moi vet la 0,1,2,... lien tuc")

        # 6. TraceStore cua gym doc duoc
        from soc_mld_gym.traces import TraceStore
        store = TraceStore.from_csv(out)
        assert store.main_attack and store.main_benign
        ok(f"TraceStore doc duoc: {len(store.main_attack)} vet tan cong, {len(store.main_benign)} vet hop le")

    print(f"\nTat ca {passed} kiem thu build_traces deu dat.")


if __name__ == "__main__":
    main()
