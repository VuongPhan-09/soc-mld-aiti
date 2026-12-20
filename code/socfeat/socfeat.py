#!/usr/bin/env python3
"""socfeat.py - Tinh 41 dac trung SOC-MLD theo tung IP, moi buoc 10 giay, KHONG nhin truoc.

Mot module DUY NHAT dung cho ca hai viec:
  - offline: doc lai log da thu -> dac trung tung buoc -> traces -> huan luyen agent
  - online : dashboard nap su kien khi log ghi ra, moi 10 s goi snapshot(t) -> agent

Nguyen tac nhan qua (causal): dac trung tai thoi diem t CHI dung su kien co
thoi diem < t. Ca offline lan online deu di qua cung mot ham snapshot(t).

Dinh nghia lay theo extractor 41 dac trung V1 cua SOC-MLD (cung ten cot, cung
regex payload); cach tinh theo buoc thoi gian xem DINH_NGHIA.md.

Chi dung thu vien chuan (dashboard import duoc, khong can numpy).

Dung (offline):
  python3 socfeat.py --access-log access.log --eve eve.json --out steps.csv
"""
import argparse
import bisect
import csv
import heapq
import json
import math
import re
from collections import defaultdict
from datetime import datetime

STEP = 10.0             # giay moi buoc quyet dinh
SESSION_IDLE = 30.0     # nghi >= 30 s thi bat dau phien moi (V1: cua so 30 s)
KEEP = 60.0             # cua so dai nhat can giu lai
MARGIN = 600.0          # offline: nap them 600 s truoc --start de cua so/phien dau khong bi hut

L3L4_FLOW = ["f_flow_duration", "f_flow_pkts_total", "f_flow_bytes_total",
             "f_tcp_syn", "f_tcp_ack", "f_tcp_fin", "f_tcp_rst"]
L7_PAYLOAD = ["f_has_sqli", "f_has_xss", "f_has_lfi", "f_has_cmd", "f_has_ssrf",
              "f_has_traversal", "f_is_scanner_ua", "f_query_len", "f_path_depth",
              "f_has_encoded", "f_has_sql_comment"]
L7_TIME = ["f_req_count_1s", "f_req_rate_1s", "f_req_count_10s", "f_req_rate_10s",
           "f_req_count_60s", "f_req_rate_60s", "f_error_ratio_10s",
           "f_unique_paths_10s", "f_404_count_10s", "f_404_count_60s"]
NIDS = ["f_suricata_alerts_60s", "f_suricata_high_sev_60s", "f_suricata_unique_sigs",
        "f_flow_pkts_out_60s", "f_flow_pkts_in_60s", "f_flow_bytes_out_60s",
        "f_flow_syn_ratio", "f_flow_count_60s"]
SESSION = ["f_session_req_count", "f_session_duration", "f_session_unique_paths",
           "f_session_error_count", "f_session_req_rate"]
FEATURES = L3L4_FLOW + L7_PAYLOAD + L7_TIME + NIDS + SESSION
assert len(FEATURES) == 41

# ── Regex payload: GIU NGUYEN tu extractor V1 (dinh nghia dac trung khong doi) ──
SQLI_RE = re.compile(r"union[\s/*]+select|'\s*or\s|\bor\s+1=1|--\s|;\s*drop|%27|\bselect\b.*\bfrom\b|0x[0-9a-f]{4,}|char\(", re.I)
XSS_RE = re.compile(r"<script|javascript:|onerror=|onload=|%3cscript|svg|alert\(|<img", re.I)
CMD_RE = re.compile(r"[;|&`]\s*(cat|ls|id|whoami|uname|wget|curl|nc|bash|sh)\b|\$\([^)]+\)|%3b|%7c", re.I)
LFI_RE = re.compile(r"(etc/passwd|etc/shadow|boot\.ini|win\.ini|proc/self|%252fetc|%252fpasswd|etc%252f)", re.I)
TRAV_RE = re.compile(r"\.\./|\.\.\\|%2e%2e%2f|\.\.%2f|%c0%ae|%252e", re.I)
SSRF_RE = re.compile(r"url=\w+://|redirect=\w+://|fetch=\w+://|169\.254\.169\.254|localhost|127\.0\.0\.1|0\.0\.0\.0", re.I)
SCAN_UA_RE = re.compile(r"nmap|nikto|sqlmap|masscan|gobuster|dirbuster|zgrab|whatweb|wfuzz|nuclei", re.I)

NGINX_RE = re.compile(
    r'(?P<ip>\S+) - - \[(?P<time>[^\]]+)\] '
    r'"(?P<method>\S+) (?P<path>\S+) (?P<proto>[^"]+)" '
    r'(?P<status>\d+) (?P<bytes>\d+)'
    r'(?: "(?P<referer>[^"]*)" "(?P<ua>[^"]*)")?'
)
_TZ_NOCOLON = re.compile(r"([+-]\d{2})(\d{2})$")


def payload_feats(path, query, ua):
    """Giong payload_feats cua V1 (tren mot request)."""
    full = (path + "?" + query).lower()
    return {
        "f_has_sqli": int(bool(SQLI_RE.search(full))),
        "f_has_xss": int(bool(XSS_RE.search(full))),
        "f_has_lfi": int(bool(LFI_RE.search(full))),
        "f_has_cmd": int(bool(CMD_RE.search(full))),
        "f_has_ssrf": int(bool(SSRF_RE.search(full))),
        "f_has_traversal": int(bool(TRAV_RE.search(full))),
        "f_is_scanner_ua": int(bool(SCAN_UA_RE.search(ua))),
        "f_query_len": len(query),
        "f_path_depth": path.count("/"),
        "f_has_encoded": int("%" in query),
        "f_has_sql_comment": int("--" in query or "/*" in query),
    }


# ══════════════════════════════════════════════════════════════
#  PARSE LOG
# ══════════════════════════════════════════════════════════════

def parse_ts(s):
    """ISO 8601 (ca dang '+0700' khong dau hai cham cua Suricata) -> epoch."""
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()      # Python 3.11+: doc thang '+0700', 'Z'
    except ValueError:
        pass
    try:                                                  # du phong cho Python cu (<3.11)
        return datetime.fromisoformat(_TZ_NOCOLON.sub(r"\1:\2", s.strip().replace("Z", "+00:00"))).timestamp()
    except ValueError:
        return None


def parse_nginx_line(line):
    """Mot dong access.log (dinh dang 'soc', co/khong User-Agent) -> dict hoac None.

    nginx ghi thoi diem den GIAY: request ghi '15:18:45' xay ra trong [45, 46).
    """
    m = NGINX_RE.match(line.strip())
    if not m:
        return None
    d = m.groupdict()
    try:
        ts = datetime.strptime(d["time"], "%d/%b/%Y:%H:%M:%S %z").timestamp()
    except ValueError:
        return None
    path, _, query = d["path"].partition("?")
    return {"ts": ts, "ip": d["ip"], "method": d["method"], "path": path, "query": query,
            "status": int(d["status"]), "bytes": int(d["bytes"]), "ua": d.get("ua") or ""}


def parse_eve_line(line):
    """Mot dong eve.json -> ('alert', dict) | ('flow', dict) | None.

    Flow: thoi diem dung la flow.end (luc ket noi KET THUC) - truoc do Suricata
    chua ghi ban ghi flow, nen luc chay that chua the biet.
    """
    try:
        ev = json.loads(line)
    except ValueError:
        return None
    et, ip = ev.get("event_type"), ev.get("src_ip", "")
    if et == "alert":
        ts = parse_ts(ev.get("timestamp", ""))
        if ts is None:
            return None
        a = ev.get("alert", {})
        return "alert", {"ts": ts, "ip": ip, "severity": a.get("severity", 3),
                         "signature": a.get("signature", "")}
    if et == "flow":
        fl, tcp = ev.get("flow", {}), ev.get("tcp", {})
        end = parse_ts(fl.get("end", "")) or parse_ts(ev.get("timestamp", ""))
        start = parse_ts(fl.get("start", ""))
        if end is None:
            return None
        return "flow", {"ts": end, "ip": ip,
                        "duration": max(0.0, end - start) if start is not None else 0.0,
                        "pkts_out": fl.get("pkts_toserver", 0), "pkts_in": fl.get("pkts_toclient", 0),
                        "bytes_out": fl.get("bytes_toserver", 0), "bytes_in": fl.get("bytes_toclient", 0),
                        "syn": int(bool(tcp.get("syn"))), "ack": int(bool(tcp.get("ack"))),
                        "fin": int(bool(tcp.get("fin"))), "rst": int(bool(tcp.get("rst")))}
    return None


# ══════════════════════════════════════════════════════════════
#  TINH DAC TRUNG THEO BUOC
# ══════════════════════════════════════════════════════════════

CAP_DETAIL = 4000   # gioi han so canh bao duyet chi tiet (high_sev, unique_sigs) khi flood;
                    # SO DEM (f_suricata_alerts_60s) van la so THAT (bang chi so), khong bi chan.


class _IPState:
    def __init__(self):
        # Moi loai giu song song danh sach item va mang ts (de bisect dem O(log n)).
        self.req = []
        self.req_ts = []    # (ts, status, path, payload_dict)
        self.alert = []
        self.alert_ts = []  # (ts, severity, signature)
        self.flow = []
        self.flow_ts = []   # (ts_end, flow_dict)
        self.sess = None    # [start, last, count, paths(set), errors]


class StepFeaturizer:
    """Nap su kien bat ky luc nao; snapshot(t) chi dung su kien co ts < t.

    Su kien den MUON (ts < lan snapshot truoc) van duoc nap va dem vao self.late.
    """

    def __init__(self, session_idle=SESSION_IDLE):
        self.session_idle = session_idle
        self._pending = []           # heap (ts, seq, kind, ip, data)
        self._seq = 0
        self._ip = defaultdict(_IPState)
        self.last_t = -math.inf
        self.late = 0

    # ── nap su kien ──
    def _push(self, ts, kind, ip, data):
        if ts < self.last_t:
            self.late += 1
        self._seq += 1
        heapq.heappush(self._pending, (ts, self._seq, kind, ip, data))

    def add_request(self, ts, ip, path, query, status, ua=""):
        self._push(ts, "req", ip, (status, path, payload_feats(path, query, ua)))

    def add_alert(self, ts, ip, severity, signature):
        self._push(ts, "alert", ip, (severity, signature))

    def add_flow(self, ts_end, ip, **f):
        self._push(ts_end, "flow", ip, f)

    def add_nginx_line(self, line):
        r = parse_nginx_line(line)
        if r:
            self.add_request(r["ts"], r["ip"], r["path"], r["query"], r["status"], r["ua"])
        return r is not None

    def add_eve_line(self, line):
        p = parse_eve_line(line)
        if not p:
            return False
        kind, d = p
        if kind == "alert":
            self.add_alert(d["ts"], d["ip"], d["severity"], d["signature"])
        else:
            self.add_flow(d.pop("ts"), d.pop("ip"), **d)
        return True

    # ── tinh ──
    def _ingest(self, t):
        ready = []
        while self._pending and self._pending[0][0] < t:
            ready.append(heapq.heappop(self._pending))
        for ts, _, kind, ip, data in ready:
            st = self._ip[ip]
            if kind == "req":
                status, path, pf = data
                _add(st.req, st.req_ts, ts, (ts, status, path, pf))
                s = st.sess
                if s is None or ts - s[1] >= self.session_idle:
                    st.sess = [ts, ts, 1, {path}, int(status >= 400)]
                else:
                    s[1] = max(s[1], ts)
                    s[2] += 1
                    s[3].add(path)
                    s[4] += int(status >= 400)
            elif kind == "alert":
                _add(st.alert, st.alert_ts, ts, (ts,) + data)
            else:
                _add(st.flow, st.flow_ts, ts, (ts, data))

    def _prune(self, t):
        lo = t - KEEP
        for ip in list(self._ip):
            st = self._ip[ip]
            for name in ("req", "alert", "flow"):
                ts_arr = getattr(st, name + "_ts")
                i = bisect.bisect_left(ts_arr, lo)
                if i:
                    setattr(st, name, getattr(st, name)[i:])
                    setattr(st, name + "_ts", ts_arr[i:])
            if not st.req and not st.alert and not st.flow and \
                    (st.sess is None or t - st.sess[1] >= self.session_idle):
                del self._ip[ip]

    def features(self, ip, t):
        """41 dac trung cua ip tai t (goi sau snapshot/advance toi t)."""
        st = self._ip.get(ip) or _IPState()

        def bounds(ts_arr, w):
            """Chi so [lo, hi) cua cua so [t-w, t) tren mang ts da sap xep."""
            return bisect.bisect_left(ts_arr, t - w), bisect.bisect_left(ts_arr, t)

        f = {}
        # L3/L4: flow KET THUC trong buoc vua qua [t-10, t)
        lo, hi = bounds(st.flow_ts, STEP)
        fl = [d for _, d in st.flow[lo:hi]]
        f["f_flow_duration"] = round(max((d["duration"] for d in fl), default=0.0), 3)
        f["f_flow_pkts_total"] = sum(d["pkts_out"] + d["pkts_in"] for d in fl)
        f["f_flow_bytes_total"] = sum(d["bytes_out"] + d["bytes_in"] for d in fl)
        for k in ("syn", "ack", "fin", "rst"):
            f[f"f_tcp_{k}"] = sum(d[k] for d in fl)
        # L7 payload: gop cac request trong buoc vua qua (co / lon nhat)
        rlo, rhi = bounds(st.req_ts, STEP)
        r10 = st.req[rlo:rhi]
        for k in L7_PAYLOAD:
            f[k] = max((pf[k] for _, _, _, pf in r10), default=0)
        # L7 thoi gian (dem bang chi so, khong tao danh sach)
        for w, cname, rname in ((1, "f_req_count_1s", "f_req_rate_1s"),
                                (10, "f_req_count_10s", "f_req_rate_10s"),
                                (60, "f_req_count_60s", "f_req_rate_60s")):
            a, b = bounds(st.req_ts, w)
            n = b - a
            f[cname], f[rname] = n, round(n / w, 3)
        f["f_error_ratio_10s"] = round(sum(s >= 400 for _, s, _, _ in r10) / len(r10), 3) if r10 else 0.0
        f["f_unique_paths_10s"] = len({p for _, _, p, _ in r10})
        f["f_404_count_10s"] = sum(s == 404 for _, s, _, _ in r10)
        a60, b60 = bounds(st.req_ts, 60)
        f["f_404_count_60s"] = sum(s == 404 for _, s, _, _ in st.req[a60:b60])
        # NIDS: canh bao trong [t-60, t). So dem = chi so (THAT); chi tiet duyet mau CAP_DETAIL cuoi.
        alo, ahi = bounds(st.alert_ts, 60)
        al_detail = st.alert[max(alo, ahi - CAP_DETAIL):ahi]
        flo, fhi = bounds(st.flow_ts, 60)
        fl60 = [d for _, d in st.flow[flo:fhi]]
        f["f_suricata_alerts_60s"] = ahi - alo
        f["f_suricata_high_sev_60s"] = sum(sev <= 2 for _, sev, _ in al_detail)
        f["f_suricata_unique_sigs"] = len({sig for _, _, sig in al_detail})
        f["f_flow_pkts_out_60s"] = sum(d["pkts_out"] for d in fl60)
        f["f_flow_pkts_in_60s"] = sum(d["pkts_in"] for d in fl60)
        f["f_flow_bytes_out_60s"] = sum(d["bytes_out"] for d in fl60)
        f["f_flow_syn_ratio"] = round(sum(d["pkts_in"] == 0 for d in fl60) / len(fl60), 3) if fl60 else 0.0
        f["f_flow_count_60s"] = fhi - flo
        # Session: phien hien tai TINH DEN t (request cuoi cach t < 30 s)
        s = st.sess
        if s is not None and t - s[1] < self.session_idle:
            dur = s[1] - s[0]
            f["f_session_req_count"] = s[2]
            f["f_session_duration"] = round(dur, 3)
            f["f_session_unique_paths"] = len(s[3])
            f["f_session_error_count"] = s[4]
            f["f_session_req_rate"] = round(s[2] / dur, 3) if dur > 0 else float(s[2])
        else:
            for k in SESSION:
                f[k] = 0
        return {k: f[k] for k in FEATURES}

    def snapshot(self, t, ips=None):
        """Nap moi su kien ts < t, tra ve {ip: 41 dac trung} tai t.

        ips=None: moi IP co hoat dong trong 60 s qua hoac dang trong phien.
        """
        if t < self.last_t:
            raise ValueError(f"snapshot phai theo thu tu thoi gian: {t} < {self.last_t}")
        self._ingest(t)
        self.last_t = t
        self._prune(t)
        if ips is None:
            ips = sorted(self._ip)
        return {ip: self.features(ip, t) for ip in ips}


def _add(lst, ts_arr, ts, item):
    """Them item (va ts) giu danh sach sap xep theo ts. Thuong gap: ts >= cuoi -> append O(1)."""
    if not ts_arr or ts_arr[-1] <= ts:
        lst.append(item)
        ts_arr.append(ts)
    else:                                    # su kien den muon (hiem) -> chen dung cho
        i = bisect.bisect_right(ts_arr, ts)
        lst.insert(i, item)
        ts_arr.insert(i, ts)


# ══════════════════════════════════════════════════════════════
#  OFFLINE: log -> CSV dac trung theo buoc
# ══════════════════════════════════════════════════════════════

def build_steps(access_lines, eve_lines=(), start=None, end=None, ips=None, step=STEP):
    """Doc lai log CUON CHIEU, tra ve list dong {t, ip, 41 dac trung}. Cung code voi online.

    Merge access + eve theo thoi gian va tinh tung buoc ngay khi vuot ranh gioi, nen
    bo nho chi giu ~60 s su kien (xu ly duoc eve.json nhieu GB). Neu co start/end: chi
    nap su kien trong [start - MARGIN, end); phien bat dau truoc do se bi tinh thieu.
    """
    lo = start - MARGIN if start is not None else -math.inf
    hi = end if end is not None else math.inf

    def access_events():
        for line in access_lines:
            r = parse_nginx_line(line)
            if r and lo <= r["ts"] < hi:
                yield r["ts"], "req", r

    def eve_events():
        for line in eve_lines:
            p = parse_eve_line(line)
            if p and lo <= p[1]["ts"] < hi:
                yield p[1]["ts"], p[0], p[1]

    merged = heapq.merge(access_events(), eve_events(), key=lambda x: x[0])
    fz = StepFeaturizer()
    rows = []

    def emit(t):
        for ip, feat in fz.snapshot(t, ips).items():
            rows.append({"t": int(t), "ip": ip, **feat})

    next_t, last_ts = None, None
    for ts, kind, d in merged:
        if next_t is None:
            base = start if start is not None else ts
            next_t = math.floor(base / step) * step + step
        while next_t <= ts:            # tinh moi buoc da hoan tat truoc su kien nay
            emit(next_t)
            next_t += step
        if kind == "req":
            fz.add_request(d["ts"], d["ip"], d["path"], d["query"], d["status"], d["ua"])
        elif kind == "alert":
            fz.add_alert(d["ts"], d["ip"], d["severity"], d["signature"])
        else:
            fz.add_flow(d["ts"], d["ip"], **{k: v for k, v in d.items() if k not in ("ts", "ip")})
        last_ts = ts

    if next_t is None:                 # khong co su kien nao
        if start is None or end is None:
            return []
        next_t = math.floor(start / step) * step + step
    stop = end if end is not None else last_ts + step
    while next_t <= stop:
        emit(next_t)
        next_t += step
    return rows


def main():
    ap = argparse.ArgumentParser(description="41 dac trung SOC-MLD theo tung IP, moi buoc 10 s (nhan qua)")
    ap.add_argument("--access-log", required=True)
    ap.add_argument("--eve", default=None)
    ap.add_argument("--out", default="steps.csv")
    ap.add_argument("--start", type=float, default=None, help="epoch bat dau (mac dinh: su kien dau)")
    ap.add_argument("--end", type=float, default=None, help="epoch ket thuc (mac dinh: su kien cuoi)")
    ap.add_argument("--ips", default=None, help="danh sach IP, cach nhau dau phay (mac dinh: moi IP)")
    a = ap.parse_args()
    ips = a.ips.split(",") if a.ips else None
    fe = open(a.eve, errors="replace") if a.eve else None
    try:
        with open(a.access_log, errors="replace") as fa:
            rows = build_steps(fa, fe or (), a.start, a.end, ips)
    finally:
        if fe:
            fe.close()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "ip"] + FEATURES)
        w.writeheader()
        w.writerows(rows)
    print(f"[socfeat] {len(rows)} dong (ip x buoc 10 s) -> {a.out}")


if __name__ == "__main__":
    main()
