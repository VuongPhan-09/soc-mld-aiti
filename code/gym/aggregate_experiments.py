#!/usr/bin/env python3
"""Gom ket qua cac thi nghiem (run_experiments.sh) thanh bang cho bai.

Moi thi nghiem <exp>/sup/per_trace.csv (danh gia theo vet). Voi moi chinh sach:
  - Agent RL (nhieu seed): mean +- std qua seed; IQM qua seed (Agarwal et al.,
    NeurIPS 2021) kem CI 95% bootstrap HAI TANG (lay mau lai ca vet lan seed).
  - Chinh sach khong co seed (classifier, luat): ti le + CI 95% bootstrap theo vet.
Metric: S (chan-truoc-khi-lot, tren vet tan cong), hardFP va softFP (tren vet hop le).
Thi nghiem LOSO (E6_loso_*): chi tinh tren vet cua kich ban bi go khoi train.

Dung:
  python3 aggregate_experiments.py --root ~/SOC-MLD_work/data/run1_2026-10-22/exp
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

METRICS = [("S", "stopped", 1), ("hardFP", "hard_fp", 0), ("softFP", "soft_fp", 0)]


def iqm(x):
    return float(trim_mean(np.asarray(x, dtype=float), 0.25))


def boot_ci(M, b, rng):
    """M: ma tran (seed x vet). Bootstrap hai tang: lay mau lai vet va seed, thong ke = IQM
    qua seed cua trung binh theo vet."""
    ns, nt = M.shape
    if nt == 0:
        return float("nan"), float("nan")
    stats = np.empty(b)
    for i in range(b):
        ti = rng.integers(0, nt, nt)
        si = rng.integers(0, ns, ns)
        stats[i] = iqm(M[si][:, ti].mean(axis=1))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize(pt, b, rng):
    pt = pt.copy()
    m = pt["policy"].str.extract(r"^(dqn|ppo)_seed(\d+)$")
    pt["group"] = m[0].fillna(pt["policy"])
    rows = []
    for grp, g in pt.groupby("group", sort=False):
        row = {"policy": grp, "n_seeds": g["policy"].nunique()}
        for key, col, is_att in METRICS:
            part = g[g["is_attack"] == is_att]
            M = part.pivot(index="policy", columns="trace_id", values=col).to_numpy(dtype=float)
            per_seed = M.mean(axis=1) if M.size else np.array([np.nan])
            row[f"n_{key}_traces"] = M.shape[1] if M.size else 0
            row[f"{key}_mean"] = float(np.mean(per_seed))
            row[f"{key}_std"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
            row[f"{key}_iqm"] = iqm(per_seed)
            row[f"{key}_lo"], row[f"{key}_hi"] = boot_ci(M, b, rng) if M.size else (np.nan, np.nan)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-dummy", action="store_true", help="CHI de kiem thu code")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    rows, loso = [], []
    for f in sorted(glob.glob(os.path.join(a.root, "E*", "sup", "per_trace.csv"))):
        exp = os.path.basename(os.path.dirname(os.path.dirname(f)))
        prov = json.load(open(os.path.join(os.path.dirname(f), "provenance.json"), encoding="utf-8"))
        if prov.get("data_source") != "REAL" and not a.allow_dummy:
            print(f"!!! {exp}: du lieu {prov.get('data_source')} -> bo qua")
            continue
        pt = pd.read_csv(f)
        targs = prov["train_args"]
        if exp.startswith("E6_loso_"):
            held = targs.get("holdout_scenarios") or []
            pt = pt[pt["scenario"].isin(held)]
            for r in summarize(pt, a.bootstrap, rng):
                loso.append(dict(r, experiment=exp, scenario="|".join(held)))
            continue
        for r in summarize(pt, a.bootstrap, rng):
            rows.append(dict(r, experiment=exp, reward_mode=targs.get("reward_mode"),
                             dense_variant=targs.get("dense_variant", "default"),
                             soft_fp_penalty=targs.get("soft_fp_penalty", 0.0),
                             drop_groups="|".join(targs.get("drop_groups") or []),
                             actions="|".join(prov.get("train_args", {}).get("actions") or [])))

    pd.set_option("display.width", 200)
    show = ["experiment", "policy", "n_seeds", "S_mean", "S_std", "S_iqm", "S_lo", "S_hi",
            "hardFP_mean", "softFP_mean", "softFP_lo", "softFP_hi"]
    if rows:
        df = pd.DataFrame(rows)
        out = os.path.join(a.root, "aggregate.csv")
        df.to_csv(out, index=False)
        print(df[show].round(3).to_string(index=False))
        print(f"\n-> {out}")
    if loso:
        dl = pd.DataFrame(loso)
        out = os.path.join(a.root, "loso_by_scenario.csv")
        dl.to_csv(out, index=False)
        wide = dl.pivot_table(index="scenario", columns="policy", values="S_mean")
        print("\nLOSO — S tren kich ban bi go khoi train (moi dong 1 kich ban):")
        print(wide.round(3).to_string())
        print("\nPhan phoi qua cac kich ban (mean / median / ti le kich ban S=0):")
        print(pd.DataFrame({"mean": wide.mean(), "median": wide.median(),
                            "frac_S0": (wide == 0).mean()}).round(3).to_string())
        print(f"\n-> {out}")
    if not rows and not loso:
        print("Chua co ket qua nao trong", a.root)


if __name__ == "__main__":
    main()
