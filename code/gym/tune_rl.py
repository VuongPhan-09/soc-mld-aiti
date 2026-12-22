#!/usr/bin/env python3
"""HPO (Optuna) + reward-shaping search for RL on SOC-MLD-Gym -- Viec A.

Chay TREN VM trong thu muc gym/ (cung cho voi train_agents.py).
Khong ro ri test: tach validation tu TAP HUAN LUYEN de tune; test chi dung o cuoi.

Vi du:
  python3 tune_rl.py --traces ../data/traces_3day.csv --algo ppo \
      --trials 40 --search-timesteps 80000 --final-timesteps 200000 \
      --seeds 0 1 2 3 4 --fp-cap 0.05 --out ../data/tune_ppo

Can: pip install optuna  (neu chua co trong rl-venv)
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import optuna

from stable_baselines3 import DQN, PPO
from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.evaluate import run_episodes, metrics
from soc_mld_gym.policies import SB3Policy
from soc_mld_gym.split import split_traces

ALGOS = {"ppo": PPO, "dqn": DQN}
EVAL_SEED0 = 100_000


def make_stores(traces, test_frac, split_seed, feature_cols=None):
    df = pd.read_csv(traces)
    train_df, test_df = split_traces(df, test_frac, split_seed, [])
    # validation tach TU train (khong dung test) de tune
    tr2_df, val_df = split_traces(train_df, 0.25, split_seed + 1, [])
    tr2 = TraceStore(tr2_df, feature_cols=feature_cols)
    val = TraceStore(val_df, norm=(tr2.mean, tr2.std), feature_cols=feature_cols)
    train = TraceStore(train_df, feature_cols=feature_cols)
    test = TraceStore(test_df, norm=(train.mean, train.std), feature_cols=feature_cols)
    return tr2, val, train, test


def sample_ppo(trial):
    na = trial.suggest_categorical("net_arch", ["64_64", "128_128", "256_256"])
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        n_steps=trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096]),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256]),
        n_epochs=trial.suggest_categorical("n_epochs", [3, 5, 10]),
        gamma=trial.suggest_categorical("gamma", [0.95, 0.99, 0.999]),
        gae_lambda=trial.suggest_categorical("gae_lambda", [0.9, 0.95, 0.98]),
        clip_range=trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        ent_coef=trial.suggest_float("ent_coef", 1e-4, 5e-2, log=True),
        vf_coef=trial.suggest_float("vf_coef", 0.25, 1.0),
        policy_kwargs=dict(net_arch=[int(x) for x in na.split("_")]),
    )


def sample_dqn(trial):
    na = trial.suggest_categorical("net_arch", ["64_64", "128_128", "256_256"])
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True),
        buffer_size=trial.suggest_categorical("buffer_size", [50_000, 100_000]),
        batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
        gamma=trial.suggest_categorical("gamma", [0.95, 0.99, 0.999]),
        train_freq=trial.suggest_categorical("train_freq", [4, 8]),
        target_update_interval=trial.suggest_categorical("target_update_interval", [500, 1000, 2000]),
        exploration_fraction=trial.suggest_categorical("exploration_fraction", [0.1, 0.2, 0.3]),
        exploration_final_eps=trial.suggest_categorical("exploration_final_eps", [0.02, 0.05, 0.1]),
        policy_kwargs=dict(net_arch=[int(x) for x in na.split("_")]),
    )


def train_eval(algo, hp, train_store, eval_store, env_kwargs, timesteps, seed, eval_episodes):
    env = SOCMLDEnv(train_store, seed=seed, **env_kwargs)
    model = ALGOS[algo]("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **hp)
    model.learn(total_timesteps=timesteps)
    m = metrics(run_episodes(SOCMLDEnv(eval_store, **env_kwargs), SB3Policy(model, algo),
                             eval_episodes, seed0=EVAL_SEED0))
    return m, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--algo", choices=list(ALGOS), default="ppo")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--search-timesteps", type=int, default=80_000)
    ap.add_argument("--final-timesteps", type=int, default=200_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=2000)
    ap.add_argument("--fp-cap", type=float, default=0.05,
                    help="nguong hardFP; FP vuot bi phat trong objective")
    ap.add_argument("--reward-mode", choices=["sparse", "dense"], default="sparse")
    ap.add_argument("--search-reward", action="store_true",
                    help="cho Optuna thu ca reward-mode/dense-variant/soft_fp_penalty")
    ap.add_argument("--out", default="../data/tune_rl")
    ap.add_argument("--features-file", default=None,
                    help="file .txt liet ke ten cot dac trung (mac dinh = 41 SOC-MLD).")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    feat_cols = None
    if a.features_file:
        with open(a.features_file, encoding="utf-8") as f:
            feat_cols = [ln.strip() for ln in f if ln.strip()]
        print(f"[FEATURES] dung {len(feat_cols)} dac trung tuy bien tu {a.features_file}")

    tr2, val, train, test = make_stores(a.traces, a.test_frac, a.split_seed, feat_cols)
    print(f"tr2={len(tr2.trace_ids)}  val={len(val.trace_ids)}  "
          f"train={len(train.trace_ids)}  test={len(test.trace_ids)}")

    sampler = {"ppo": sample_ppo, "dqn": sample_dqn}[a.algo]

    def base_env_kwargs(trial=None):
        ek = dict(reward_mode=a.reward_mode, benign_ratio=0.5, dense_variant="default",
                  soft_fp_penalty=0.0, drop_groups=[])
        if a.search_reward and trial is not None:
            ek["reward_mode"] = trial.suggest_categorical("reward_mode", ["sparse", "dense"])
            if ek["reward_mode"] == "dense":
                ek["dense_variant"] = trial.suggest_categorical("dense_variant", ["default", "once", "pbrs"])
            ek["soft_fp_penalty"] = trial.suggest_categorical("soft_fp_penalty", [0.0, 0.25, 0.5])
        return ek

    def objective(trial):
        hp = sampler(trial)
        ek = base_env_kwargs(trial)
        m, _ = train_eval(a.algo, hp, tr2, val, ek, a.search_timesteps,
                          seed=0, eval_episodes=a.eval_episodes)
        det, fp = m["stopped_before_leak"], m["false_positive"]
        trial.set_user_attr("det", det)
        trial.set_user_attr("fp", fp)
        # toi da detection, phat nang FP vuot nguong (de RL co co hoi vua cao vua sach)
        return det - 5.0 * max(0.0, fp - a.fp_cap)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0))
    t0 = time.time()
    study.optimize(objective, n_trials=a.trials, show_progress_bar=False)
    print(f"\nSEARCH xong {a.trials} trial trong {round(time.time()-t0)}s")
    best = study.best_trial
    print(f"BEST: score={best.value:.4f}  det={best.user_attrs['det']:.3f}  "
          f"fp={best.user_attrs['fp']:.3f}")
    print("BEST params:", json.dumps(best.params, indent=2))

    # --- retrain best tren FULL train, eval tren TEST, nhieu seed ---
    hp = sampler(optuna.trial.FixedTrial(best.params))
    ek = base_env_kwargs(optuna.trial.FixedTrial(best.params)) if a.search_reward else \
        dict(reward_mode=a.reward_mode, benign_ratio=0.5, dense_variant="default",
             soft_fp_penalty=0.0, drop_groups=[])
    rows = []
    print("\nRETRAIN best tren FULL train -> eval TEST:")
    for sd in a.seeds:
        m, model = train_eval(a.algo, hp, train, test, ek, a.final_timesteps,
                              seed=sd, eval_episodes=a.eval_episodes)
        model.save(os.path.join(a.out, f"{a.algo}_tuned_seed{sd}.zip"))
        rows.append(dict(seed=sd, detection=m["stopped_before_leak"],
                         hardFP=m["false_positive"], mean_return=m["mean_return"]))
        print(f"  seed{sd}: det={m['stopped_before_leak']:.3f}  FP={m['false_positive']:.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, f"{a.algo}_tuned_test.csv"), index=False)
    print(f"\n=== {a.algo.upper()} TUNED tren TEST (mean+-sd, {len(a.seeds)} seed) ===")
    print(f"detection = {res.detection.mean():.4f} +- {res.detection.std():.4f}")
    print(f"hardFP    = {res.hardFP.mean():.4f} +- {res.hardFP.std():.4f}")
    with open(os.path.join(a.out, f"{a.algo}_best_params.json"), "w") as f:
        json.dump({"best_params": best.params, "val_det": best.user_attrs["det"],
                   "val_fp": best.user_attrs["fp"]}, f, indent=2)
    print(f"\nFiles: {a.out}/{a.algo}_tuned_test.csv, {a.algo}_best_params.json")
    print("SO SANH: classifier HGB det=0.952 FP=0.004 | RF det=0.989 FP=0.034 (muc tieu RL phai vuot)")


if __name__ == "__main__":
    main()
