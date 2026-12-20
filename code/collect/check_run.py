#!/usr/bin/env python3
"""check_run.py - kiem tra mot dot thu TRUOC khi dung vet. Chi doc.
Dung: python3 check_run.py --access-log access.log --exec-log collect_exec_log.csv [adv_exec_log.csv ...] [--watch range_watch.csv]
Bao loi (ma thoat 1) khi:
  - kich ban web co 0 yeu cau tai gateway trong khoang nhan (+-1 s);
  - khoang lang > --gap giay khong IP nao gui yeu cau (nguoi dung thuong phai chay suot buoi);
  - nhan trung voi khoang OUTAGE cua range_watch.sh."""
import argparse
import bisect
import collections
import csv
import datetime as dt
import re
import sys

LINE = re.compile(r'^(\S+).*?\[([^\]]+)\].*?"\s+(\d{3})\s')
WEB = set("""SQLI_ATTEMPT SQLI_EVASION SQLMAP SQLMAP_EVASION XSS_ATTEMPT REFLECTED_XSS XSS_EVASION LFI_ATTEMPT LFI_EVASION
PATH_TRAVERSAL CMD_INJECTION SSRF_ATTEMPT HPP_ATTACK HEADER_INJECTION HTTP_SMUGGLING WEB_BRUTEFORCE CREDENTIAL_STUFFING
SLOW_BRUTEFORCE UA_SPOOF UA_ROTATION SLOWLORIS WAF_DETECT WEB_CRAWL WEB_FINGERPRINT DIR_ENUM""".split())


def hhmm(t):
    return dt.datetime.fromtimestamp(t).strftime("%d/%m %H:%M:%S")


def read_access(path):
    per = collections.defaultdict(list)
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.match(line)
            if m:
                try:
                    per[m[1]].append(dt.datetime.strptime(m[2], "%d/%b/%Y:%H:%M:%S %z").timestamp())
                except ValueError:
                    pass
    return {k: sorted(v) for k, v in per.items()}


def read_labels(paths):
    out = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    out.append((r["scenario"], float(r["start_epoch"]), float(r["end_epoch"]), (r.get("src_ip") or "").strip()))
                except (KeyError, TypeError, ValueError):
                    continue
    return [x for x in out if x[0] != "idle"]


def read_outages(path):
    out, beg = [], None
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["event"] == "OUTAGE_BEGIN":
                beg = float(r["epoch"])
            elif r["event"] in ("OUTAGE_END", "STOP") and beg is not None:
                out.append((beg, float(r["epoch"])))
                beg = None
    return out + ([(beg, float("inf"))] if beg is not None else [])


def check(per, labels, outages=(), gap=60):
    empty = [(s, a, ip) for s, a, b, ip in labels if s in WEB
             and bisect.bisect_right(per.get(ip, []), b + 1) == bisect.bisect_left(per.get(ip, []), a - 1)]
    t0, t1 = min(a for _, a, _, _ in labels), max(b for _, _, b, _ in labels)
    ts = [t0] + [t for t in sorted(t for v in per.values() for t in v) if t0 <= t <= t1] + [t1]
    quiet = [(x, y) for x, y in zip(ts, ts[1:]) if y - x > gap]
    hit = [(s, a, ip) for s, a, b, ip in labels if any(a < y and b > x for x, y in outages)]
    return empty, quiet, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--access-log", required=True)
    ap.add_argument("--exec-log", required=True, nargs="+")
    ap.add_argument("--watch")
    ap.add_argument("--gap", type=float, default=60)
    a = ap.parse_args()
    labels = read_labels(a.exec_log)
    if not labels:
        sys.exit("KHONG doc duoc nhan nao")
    empty, quiet, hit = check(read_access(a.access_log), labels, read_outages(a.watch) if a.watch else (), a.gap)
    print(f"{len(labels)} dot co nhan")
    for name, xs in (("Kich ban web 0 yeu cau", empty), ("Nhan trung luc range hong", hit)):
        print(f"{name}: {len(xs)}")
        for s, t, ip in xs[:15]:
            print("   ", hhmm(t), s, ip)
    print(f"Khoang lang > {a.gap:.0f}s: {len(quiet)}")
    for x, y in quiet[:10]:
        print("   ", hhmm(x), "->", hhmm(y), f"{y - x:.0f}s")
    ok = not (empty or quiet or hit)
    print("=> DAT" if ok else "=> KHONG DAT: dung thu / loai cac khoang tren truoc khi dung vet")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
