#!/usr/bin/env python3
"""compare_run.py - so dot thu moi voi cac dot cu: thoi luong moi kich ban va so yeu cau web. Chi doc.
python3 compare_run.py <thu muc moi> <thu muc cu> [<thu muc cu> ...]   (moi thu muc co access.log + collect_exec_log.csv)
Bao LECH khi thoi luong < 0.5 x nho nhat cu hoac > 2 x lon nhat cu, hoac so yeu cau web khac ngoai khoang cu +-20%."""
import bisect
import collections
import os
import sys

import check_run as C


def load(d):
    per = C.read_access(os.path.join(d, "access.log"))
    out = collections.defaultdict(list)
    for s, a, b, ip in C.read_labels([os.path.join(d, "collect_exec_log.csv")]):
        t = per.get(ip, [])
        out[s].append((b - a, bisect.bisect_right(t, b + 1) - bisect.bisect_left(t, a - 1)))
    return out


def compare(new, olds):
    bad = []
    for s, v in new.items():
        o = [x for d in olds for x in d.get(s, [])]
        if not o:
            continue
        dur, req = [x[0] for x in o], [x[1] for x in o]
        for i, (d, r) in enumerate(v, 1):
            why = []
            if d < 0.5 * min(dur) or d > 2 * max(dur) + 1:
                why.append(f"thoi luong {d:.1f}s (cu {min(dur):.1f}..{max(dur):.1f})")
            if r < 0.8 * min(req) or r > 1.2 * max(req) + 2:
                why.append(f"yeu cau web {r} (cu {min(req)}..{max(req)})")
            if why:
                bad.append((s, i, "; ".join(why)))
    return bad


if __name__ == "__main__":
    new = load(sys.argv[1])
    bad = compare(new, [load(d) for d in sys.argv[2:]])
    n = sum(len(v) for v in new.values())
    for s, i, w in bad:
        print(f"LECH {s} lan {i}: {w}")
    print(f"{n - len(bad)}/{n} dot giong thang 11")
