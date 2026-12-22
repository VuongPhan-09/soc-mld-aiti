#!/usr/bin/env python3
"""Huan luyen agent RL (DQN, PPO) tren SOC-MLD-Gym va danh gia cung baseline.

Quy trinh:
  1. Chia vet thanh tap huan luyen / kiem tra (khong chong trace_id).
  2. Chuan hoa dac trung bang thong ke cua TAP HUAN LUYEN.
  3. Danh gia 4 baseline tren tap kiem tra.
  4. Voi moi thuat toan va moi seed: huan luyen tren tap huan luyen,
     danh gia tren tap kiem tra (cung chuoi episode voi baseline).
  5. Ghi ket qua tung lan chay, ket qua tong hop (trung binh +- do lech chuan
     qua cac seed), va file provenance (ma bam du lieu, phien ban thu vien,
     tham so, thoi gian) de truy nguoc moi con so.

Dung:
  python3 train_agents.py --traces traces.csv --algos dqn ppo --seeds 0 1 2 \
      --timesteps 100000 --out results/run1

Neu ten file traces co chu DUMMY, moi ket qua bi danh dau DUMMY va KHONG
duoc dung trong bai bao.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime

import gymnasium
import numpy as np
import pandas as pd
import stable_baselines3
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.evaluate import run_episodes, metrics
from soc_mld_gym.policies import (AlwaysAllow, RandomPolicy, RuleAutoRedirect,
                                  AlertBlock, SB3Policy)
from soc_mld_gym.split import split_traces, split_by_run
from soc_mld_gym.features import ACTION_NAMES, LAYER_GROUPS

ACTION_IDS = {v: k for k, v in ACTION_NAMES.items()}

ALGOS = {"dqn": DQN, "ppo": PPO}
EVAL_SEED0 = 100_000  # tach biet voi seed huan luyen
KEY_METRICS = ["stopped_before_leak", "eventually_mitigated", "false_positive",
               "mean_time_to_mitigate", "honeypot_capture", "mean_return"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--algos", nargs="+", default=["dqn", "ppo"], choices=list(ALGOS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--reward-mode", choices=["dense", "sparse"], default="dense")
    ap.add_argument("--benign-ratio", type=float, default=0.5)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--holdout-scenarios", nargs="*", default=[])
    ap.add_argument("--test-runs", nargs="*", default=[],
                    help="split theo dot thu: cac dot lam tap kiem tra (can cot run_id)")
    ap.add_argument("--train-runs", nargs="*", default=[],
                    help="cac dot lam tap huan luyen (mac dinh: moi dot con lai)")
    ap.add_argument("--eval-episodes", type=int, default=2000)
    # --- tuy chon cho ablation / reward (gop y cua thay muc 1.5, 1.7); mac dinh = hanh vi cu
    ap.add_argument("--soft-fp-penalty", type=float, default=0.0,
                    help="lambda: phat nguon hop le bi RateLimit (sparse/pbrs)")
    ap.add_argument("--dense-variant", choices=["default", "once", "pbrs"], default="default")
    ap.add_argument("--drop-groups", nargs="*", default=[], choices=list(LAYER_GROUPS))
    ap.add_argument("--actions", nargs="*", default=None, choices=list(ACTION_IDS),
                    help="gioi han khong gian hanh dong, vd: Allow Block")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--features-file", default=None,
                    help="file .txt liet ke ten cot dac trung (1 dong/ten). "
                         "Mac dinh = 41 dac trung SOC-MLD. Dung cho dataset khac (vd CIC).")
    a = ap.parse_args()

    feat_cols = None
    if a.features_file:
        with open(a.features_file, encoding="utf-8") as f:
            feat_cols = [ln.strip() for ln in f if ln.strip()]
        print(f"[FEATURES] dung {len(feat_cols)} dac trung tuy bien tu {a.features_file}")

    started = datetime.now().isoformat(timespec="seconds")
    dummy = "DUMMY" in os.path.basename(a.traces).upper()
    source = "DUMMY" if dummy else "REAL"
    if dummy:
        print("!!! CANH BAO: du lieu GIA (DUMMY). Ket qua chi de kiem tra code, KHONG dung cho bai. !!!\n")
    os.makedirs(a.out, exist_ok=True)

    # ---------------------------------------------------------- 1-2. chia du lieu
    df = pd.read_csv(a.traces)
    if a.test_runs:
        train_df, test_df = split_by_run(df, a.test_runs, a.train_runs, a.holdout_scenarios)
    else:
        train_df, test_df = split_traces(df, a.test_frac, a.split_seed, a.holdout_scenarios)
    train_store = TraceStore(train_df, feature_cols=feat_cols)
    test_store = TraceStore(test_df, norm=(train_store.mean, train_store.std),
                            feature_cols=feat_cols)
    # Chi vet MAIN moi la mau danh gia; vet phong thu (honeypot/ratelimit) la kho noi
    # dung chung nen co the xuat hien o ca hai phia (split_by_run). Chi cam ro ri vet main.
    _tr_main = {t.trace_id for t in train_store.main_attack + train_store.main_benign}
    _te_main = {t.trace_id for t in test_store.main_attack + test_store.main_benign}
    assert not _tr_main & _te_main, "vet main ro ri giua train va test"
    print("TAP HUAN LUYEN:\n" + train_store.summary())
    print("TAP KIEM TRA:\n" + test_store.summary() + "\n")

    env_kwargs = dict(reward_mode=a.reward_mode, benign_ratio=a.benign_ratio,
                      soft_fp_penalty=a.soft_fp_penalty, dense_variant=a.dense_variant,
                      drop_groups=a.drop_groups)
    if a.actions:
        actions = [ACTION_IDS[n] for n in a.actions]
    else:
        actions = SOCMLDEnv(train_store, **env_kwargs).actions
    try:
        SOCMLDEnv(test_store, actions=actions, **env_kwargs)
    except ValueError as e:
        raise SystemExit(f"Tap kiem tra thieu vet cho mot hanh dong: {e}")

    def test_env():
        return SOCMLDEnv(test_store, actions=actions, **env_kwargs)

    rows = []

    def record(policy, algo, seed, train_seconds=None):
        m = metrics(run_episodes(test_env(), policy, a.eval_episodes, seed0=EVAL_SEED0))
        m.update(policy=policy.name, algo=algo, seed=seed, train_seconds=train_seconds,
                 data_source=source)
        rows.append(m)
        print(f"  {policy.name:<22} chan-truoc-khi-lot {m['stopped_before_leak']:.3f} | "
              f"chan-nham {m['false_positive']:.3f} | return {m['mean_return']:.2f}")

    # ---------------------------------------------------------- 3. baseline
    print("Baseline tren tap kiem tra:")
    for pol in (AlwaysAllow(), RandomPolicy(seed=0), RuleAutoRedirect(), AlertBlock()):
        record(pol, "baseline", None)

    # ---------------------------------------------------------- 4. agent RL
    hyper = {}
    for algo in a.algos:
        for seed in a.seeds:
            print(f"\nHuan luyen {algo.upper()} seed={seed} ({a.timesteps} buoc)...")
            # Monitor ghi return/do dai tung episode huan luyen -> learning curve
            env = Monitor(SOCMLDEnv(train_store, actions=actions, seed=seed, **env_kwargs),
                          filename=os.path.join(a.out, f"{algo}_seed{seed}"))
            model = ALGOS[algo]("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
            t0 = time.time()
            model.learn(total_timesteps=a.timesteps)
            dt = round(time.time() - t0, 1)
            model.save(os.path.join(a.out, f"{algo}_seed{seed}.zip"))
            hp_names = ["learning_rate", "gamma", "batch_size", "n_steps", "n_epochs",
                        "gae_lambda", "clip_range", "ent_coef", "vf_coef", "buffer_size",
                        "learning_starts", "train_freq", "target_update_interval",
                        "exploration_fraction", "exploration_initial_eps",
                        "exploration_final_eps"]
            hyper[algo] = {k: str(getattr(model, k)) for k in hp_names if hasattr(model, k)}
            hyper[algo]["net_arch"] = str(getattr(model.policy, "net_arch", None))
            hyper[algo]["policy"] = type(model.policy).__name__
            record(SB3Policy(model, f"{algo}_seed{seed}"), algo, seed, dt)

    # ---------------------------------------------------------- 5. ghi ket qua
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "results_per_run.csv"), index=False)

    res["group"] = np.where(res["algo"] == "baseline", res["policy"], res["algo"])
    agg = res.groupby("group")[KEY_METRICS].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["data_source"] = source
    agg.to_csv(os.path.join(a.out, "results_summary.csv"))

    prov = {
        "data_source": source,
        "traces_file": os.path.abspath(a.traces),
        "traces_sha256": sha256(a.traces),
        "n_traces_train": len(train_store.trace_ids),
        "n_traces_test": len(test_store.trace_ids),
        "actions": [ACTION_NAMES[x] for x in actions],
        "args": vars(a),
        "eval_seed0": EVAL_SEED0,
        "hyperparameters_sb3_default": hyper,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "stable_baselines3": stable_baselines3.__version__,
                     "gymnasium": gymnasium.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "host": platform.node(),
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(a.out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)

    print(f"\nKet qua: {a.out}/results_per_run.csv, results_summary.csv, provenance.json")
    print(agg[[f"{m}_mean" for m in ("stopped_before_leak", "false_positive", "mean_return")]].round(3))


if __name__ == "__main__":
    main()
