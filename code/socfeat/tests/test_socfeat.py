#!/usr/bin/env python3
"""Kiem thu socfeat.py (khong can range).

Dung (tu thu muc socfeat/):
  python3 tests/test_socfeat.py
"""
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
import socfeat as sf  # noqa: E402

TZ = timezone(timedelta(hours=7))
T0 = 1792656000          # moc chan 10 s
A, B = "192.168.70.130", "192.168.70.132"
passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


def nginx_line(ts, ip, path="/", status=200, nbytes=277, ua=None):
    t = datetime.fromtimestamp(ts, TZ).strftime("%d/%b/%Y:%H:%M:%S %z")
    line = f'{ip} - - [{t}] "GET {path} HTTP/1.1" {status} {nbytes}'
    if ua is not None:
        line += f' "-" "{ua}"'
    return line


def iso(ts):
    return datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%dT%H:%M:%S.%f%z")


def eve_alert(ts, ip, sev=2, sig="ET SCAN"):
    return json.dumps({"timestamp": iso(ts), "event_type": "alert", "src_ip": ip,
                       "alert": {"severity": sev, "signature": sig}})


def eve_flow(start, end, ip, pin=5, pout=6, bin_=500, bout=600, syn=True, rst=False):
    return json.dumps({"timestamp": iso(start), "event_type": "flow", "src_ip": ip,
                       "flow": {"start": iso(start), "end": iso(end), "pkts_toserver": pout,
                                "pkts_toclient": pin, "bytes_toserver": bout, "bytes_toclient": bin_},
                       "tcp": {"syn": syn, "ack": True, "fin": not rst, "rst": rst}})


def random_logs(seed, n=400, span=300):
    rng = random.Random(seed)
    paths = ["/", "/favicon.ico", "/?id=1' or 1=1--", "/../../etc/passwd", "/admin", "/?q=<script>"]
    acc, eve = [], []
    for _ in range(n):
        ts = T0 + rng.randrange(span)
        ip = rng.choice([A, B])
        p = rng.choice(paths)
        acc.append((ts, nginx_line(ts, ip, p, rng.choice([200, 404, 429]))))
        if rng.random() < 0.3:
            ets = ts + rng.random()
            eve.append((ets, eve_alert(ets, ip, rng.choice([1, 2, 3]), rng.choice(["s1", "s2", "s3"]))))
        if rng.random() < 0.3:
            st = ts + rng.random()
            en = st + rng.random() * 40
            eve.append((en, eve_flow(st, en, ip, pin=rng.choice([0, 3]), syn=True, rst=rng.random() < .3)))
    return sorted(acc), sorted(eve)


def main():
    # 1. Du 41 dac trung, dung ten va thu tu cua Gym
    assert len(sf.FEATURES) == 41 and len(set(sf.FEATURES)) == 41
    gym = os.path.join(ROOT, "..", "gym")
    if os.path.isdir(gym):
        sys.path.insert(0, gym)
        from soc_mld_gym.features import FEATURES as GYM
        assert sf.FEATURES == GYM
        ok("41 dac trung, trung ten va thu tu voi SOC-MLD-Gym")
    else:
        ok("41 dac trung, khong trung ten (khong thay thu muc gym de doi chieu)")

    # 2. Parse dong nginx dinh dang 'soc' (khong UA) va co UA; parse eve alert/flow
    r = sf.parse_nginx_line('192.168.70.130 - - [22/Oct/2026:15:18:45 +0700] "GET /?a=1 HTTP/1.1" 200 277')
    assert r["ts"] == 1792657125.0 and r["ip"] == A and r["path"] == "/" and r["query"] == "a=1" and r["ua"] == ""
    r = sf.parse_nginx_line(nginx_line(T0, A, ua="sqlmap/1.8"))
    assert r["ua"] == "sqlmap/1.8"
    k, d = sf.parse_eve_line(eve_flow(T0 + 1, T0 + 5, A))
    assert k == "flow" and abs(d["ts"] - (T0 + 5)) < 1e-6 and abs(d["duration"] - 4) < 1e-6
    k, d = sf.parse_eve_line('{"timestamp":"2026-10-22T15:18:45.500000+0700","event_type":"alert",'
                             '"src_ip":"1.2.3.4","alert":{"severity":1,"signature":"x"}}')
    assert k == "alert" and d["ts"] == 1792657125.5
    assert sf.parse_nginx_line("rac") is None and sf.parse_eve_line("{rac") is None
    ok("parse nginx (log 'soc' khong UA, co UA), eve alert/flow (+0700), bo dong rac")

    # 3. NHAN QUA: dac trung tai t khong doi khi them su kien xay ra tu t tro di
    acc, eve = random_logs(1)
    base = sf.build_steps([l for _, l in acc], [l for _, l in eve], start=T0, end=T0 + 300)
    for cut in (T0 + 100, T0 + 200):
        a2 = [l for ts, l in acc if ts < cut]
        e2 = [l for ts, l in eve if ts < cut]
        part = sf.build_steps(a2, e2, start=T0, end=cut)
        want = [x for x in base if x["t"] <= cut]
        assert part == want, cut
    ok("nhan qua: cat bo moi su kien tu t tro di, dac trung tai moi buoc <= t khong doi")

    # 4. ONLINE == OFFLINE: nap tung chut xen ke snapshot (nhu dashboard) cho ket qua giong het
    fz = sf.StepFeaturizer()
    online = []
    events = sorted([(ts, "a", l) for ts, l in acc] + [(ts, "e", l) for ts, l in eve])
    i, t = 0, T0 + 10
    while t <= T0 + 300:
        while i < len(events) and events[i][0] < t:
            (fz.add_nginx_line if events[i][1] == "a" else fz.add_eve_line)(events[i][2])
            i += 1
        for ip, f in fz.snapshot(t).items():
            online.append({"t": int(t), "ip": ip, **f})
        t += 10
    assert online == base and fz.late == 0
    ok(f"online (nap dan, {len(online)} dong) giong het offline, 0 su kien den muon")

    # 5. Cua so thoi gian: dem dung, request dung tai t KHONG tinh
    fz = sf.StepFeaturizer()
    for k in range(12):
        fz.add_request(T0 + 5 * k, A, "/" if k % 2 else "/x", "", 404 if k % 3 == 1 else 200)
    fz.add_request(T0 + 60, A, "/", "", 200)       # dung tai t -> khong tinh
    f = fz.snapshot(T0 + 60)[A]
    assert f["f_req_count_60s"] == 12 and f["f_req_count_10s"] == 2 and f["f_req_count_1s"] == 0
    assert f["f_req_rate_60s"] == 0.2 and f["f_404_count_60s"] == 4
    assert f["f_404_count_10s"] == 1 and f["f_error_ratio_10s"] == 0.5 and f["f_unique_paths_10s"] == 2
    ok("cua so 1/10/60 s dem dung; request co ts = t chua duoc tinh")

    # 6. Payload gop theo buoc: co SQLi trong buoc -> 1; buoc sau khong con
    fz = sf.StepFeaturizer()
    fz.add_request(T0 + 3, A, "/", "id=1' or 1=1-- ", 200)
    fz.add_request(T0 + 4, A, "/a/b/c", "", 200)
    f1 = fz.snapshot(T0 + 10)[A]
    f2 = fz.snapshot(T0 + 20)[A]
    assert f1["f_has_sqli"] == 1 and f1["f_has_sql_comment"] == 1 and f1["f_path_depth"] == 3
    assert f1["f_query_len"] == len("id=1' or 1=1-- ")
    assert f2["f_has_sqli"] == 0 and f2["f_path_depth"] == 0
    ok("payload gop theo buoc (co/lon nhat), het buoc thi ve 0")

    # 7. Flow tinh theo luc KET THUC: flow bat dau truoc t nhung chua ket thuc thi chua thay
    fz = sf.StepFeaturizer()
    fz.add_eve_line(eve_flow(T0 + 2, T0 + 15, A, pin=0, rst=True))
    f1 = fz.snapshot(T0 + 10).get(A)
    f2 = fz.snapshot(T0 + 20)[A]
    assert f1 is None
    assert f2["f_flow_count_60s"] == 1 and f2["f_flow_syn_ratio"] == 1.0 and f2["f_tcp_rst"] == 1
    assert f2["f_flow_duration"] == 13.0 and f2["f_flow_pkts_total"] == 6 and f2["f_flow_bytes_total"] == 1100
    ok("flow chi xuat hien sau khi ket thuc; dac trung L3/L4 + NIDS dung")

    # 8. Phien: nghi >= 30 s thi phien moi; het phien thi ve 0
    fz = sf.StepFeaturizer()
    for ts, st in ((T0 + 1, 200), (T0 + 5, 404), (T0 + 21, 200)):
        fz.add_request(ts, B, "/" if st == 200 else "/favicon.ico", "", st)
    f = fz.snapshot(T0 + 30)[B]
    assert f["f_session_req_count"] == 3 and f["f_session_duration"] == 20.0
    assert f["f_session_unique_paths"] == 2 and f["f_session_error_count"] == 1 and f["f_session_req_rate"] == 0.15
    fz.add_request(T0 + 55, B, "/", "", 200)          # cach request truoc 34 s -> phien moi
    f = fz.snapshot(T0 + 60)[B]
    assert f["f_session_req_count"] == 1 and f["f_session_duration"] == 0.0
    f = fz.snapshot(T0 + 90)[B]                      # 35 s khong hoat dong
    assert f["f_session_req_count"] == 0
    ok("phien: tinh den t, nghi >= 30 s thi phien moi, het phien thi ve 0")

    # 9. Su kien den muon duoc dem; snapshot lui thoi gian bi tu choi
    fz = sf.StepFeaturizer()
    fz.snapshot(T0 + 10)
    fz.add_request(T0 + 5, A, "/", "", 200)
    assert fz.late == 1
    try:
        fz.snapshot(T0)
        raise AssertionError("snapshot lui")
    except ValueError:
        pass
    ok("dem su kien den muon; tu choi snapshot lui thoi gian")

    # 10. Dong lenh: ghi CSV dung cot
    with tempfile.TemporaryDirectory() as d:
        pa, pe, po = (os.path.join(d, n) for n in ("access.log", "eve.json", "steps.csv"))
        with open(pa, "w") as f:
            f.write("\n".join(l for _, l in acc) + "\n")
        with open(pe, "w") as f:
            f.write("\n".join(l for _, l in eve) + "\n")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "socfeat.py"), "--access-log", pa,
                            "--eve", pe, "--out", po, "--start", str(T0), "--end", str(T0 + 300)],
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        with open(po, newline="") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == ["t", "ip"] + sf.FEATURES and len(rows) == len(base)
    ok(f"dong lenh: {len(rows)} dong, cot t, ip + 41 dac trung")

    print(f"\nTat ca {passed} kiem thu socfeat deu dat.")


if __name__ == "__main__":
    main()
