#!/usr/bin/env python3
"""Sinh file traces GIA (so ngau nhien) CHI DE KIEM THU CODE.

KHONG dung file nay cho bat ky ket qua nao trong bai bao.
Ten file dau ra luon co chu DUMMY de tranh nham lan.

Dung:
  python3 tools/make_dummy_traces.py --out DUMMY_traces.csv
  python3 tools/make_dummy_traces.py --out DUMMY_traces_main_only.csv --main-only
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from soc_mld_gym.features import FEATURES  # noqa: E402

SCENARIOS_ATTACK = ["SCENARIO_A", "SCENARIO_B", "SCENARIO_C"]


def make(n_main, rng, main_only):
    rows = []
    tid = 0

    def add_trace(kind, scenario, is_attack, length, extra=None):
        nonlocal tid
        tid += 1
        base = rng.gamma(2.0, 1.0 + 2.0 * is_attack, size=len(FEATURES))
        for step in range(length):
            x = np.abs(base + rng.normal(0, 0.5, size=len(FEATURES)))
            r = {"trace_id": f"DUMMY_{tid:05d}", "kind": kind, "scenario": scenario,
                 "is_attack": is_attack, "step": step}
            r.update(dict(zip(FEATURES, x)))
            if extra:
                r.update(extra(step))
            rows.append(r)

    for _ in range(n_main):
        if rng.random() < 0.5:
            add_trace("main", "NORMAL", 0, int(rng.integers(3, 13)))
        else:
            add_trace("main", str(rng.choice(SCENARIOS_ATTACK)), 1, int(rng.integers(3, 13)))
    if not main_only:
        for sc in SCENARIOS_ATTACK + ["NORMAL"]:
            for _ in range(5):
                atk = 0 if sc == "NORMAL" else 1
                add_trace("honeypot", sc, atk, int(rng.integers(3, 10)),
                          lambda s: {"hp_interaction": int(rng.random() < 0.6)})
                add_trace("ratelimit", sc, atk, int(rng.integers(3, 10)),
                          lambda s: {"reached_web_ratio": float(rng.uniform(0, 0.5))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-main", type=int, default=200)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if "DUMMY" not in os.path.basename(a.out).upper():
        sys.exit("Ten file dau ra phai chua chu DUMMY")
    df = make(a.n_main, np.random.default_rng(a.seed), a.main_only)
    df.to_csv(a.out, index=False)
    print(f"[DUMMY] {len(df)} cua so, {df.trace_id.nunique()} vet -> {a.out}")
