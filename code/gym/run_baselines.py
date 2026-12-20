#!/usr/bin/env python3
"""Chay cac chinh sach so sanh tren SOC-MLD-Gym va ghi ket qua ra CSV.

Dung:
  python3 run_baselines.py --traces traces.csv --episodes 2000 --out results/baselines.csv

Neu ten file traces co chu DUMMY, ket qua bi danh dau DUMMY va KHONG duoc
dung trong bai bao.
"""
import argparse
import os

import pandas as pd

from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.policies import AlwaysAllow, RandomPolicy, RuleAutoRedirect, AlertBlock
from soc_mld_gym.evaluate import run_episodes, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    ap.add_argument("--benign-ratio", type=float, default=0.5)
    ap.add_argument("--out", default="results/baselines.csv")
    a = ap.parse_args()

    dummy = "DUMMY" in os.path.basename(a.traces).upper()
    if dummy:
        print("!!! CANH BAO: du lieu GIA (DUMMY). Ket qua chi de kiem tra code, KHONG dung cho bai. !!!\n")

    store = TraceStore.from_csv(a.traces)
    print("Traces:\n" + store.summary() + "\n")

    rows = []
    for pol in (AlwaysAllow(), RandomPolicy(seed=a.seed), RuleAutoRedirect(), AlertBlock()):
        env = SOCMLDEnv(store, reward_mode=a.reward_mode, benign_ratio=a.benign_ratio)
        m = metrics(run_episodes(env, pol, a.episodes, seed0=a.seed))
        m.update(policy=pol.name, reward_mode=a.reward_mode, benign_ratio=a.benign_ratio,
                 traces=os.path.basename(a.traces), data_source="DUMMY" if dummy else "REAL",
                 actions="|".join(env.action_names()))
        rows.append(m)
        print(f"{pol.name:<20} chan-truoc-khi-lot {m['stopped_before_leak']:.3f} "
              f"[{m['stopped_before_leak_lo']:.3f},{m['stopped_before_leak_hi']:.3f}] | "
              f"chan-nham {m['false_positive']:.3f} "
              f"[{m['false_positive_lo']:.3f},{m['false_positive_hi']:.3f}] | "
              f"return {m['mean_return']:.2f}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
