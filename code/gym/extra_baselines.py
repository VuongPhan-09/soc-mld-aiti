#!/usr/bin/env python3
"""Baseline bo sung (gop y reviewer 4.2): contextual bandit + optimal-stopping.

Hai baseline nay cach ly dong gop "tuan tu" cua RL (gan tin dung qua nhieu buoc,
gamma > 0). Neu RL KHONG hon hai baseline nay thi phan tuan tu cua RL khong mang
lai gia tri tren du lieu hien tai.

  contextual_bandit  Chinh sach THIEN CAN (gamma = 0): moi buoc chon hanh dong
                     toi da phan thuong TUC THI cua cua so hien tai. Hoc truc tiep
                     trong env tren tap huan luyen bang linear bandit e-greedy
                     (uoc luong Q(context, action) = phan thuong tuc thi). Vi
                     reward thua (sparse) chi co o cuoi episode, bandit duoc huan
                     luyen voi phan thuong-mot-buoc tu nhan cua CUA SO hien tai
                     (dong nghia mot-buoc cua muc tieu: chan tan cong, khong hai
                     benign) — day la lua chon thiet ke, ghi ro de reviewer thay.

  optimal_stopping   Bai toan DUNG TOI UU kieu CUSUM (theo huong Hammar &
                     Stadler [12]). Tich luy bang chung p_t = P(attack | cua so)
                     qua cac buoc: S_t = max(0, S_{t-1} + p_t - k); DUNG (Block)
                     khi S_t >= h. Khac nguong tuc thoi (supervised_baseline) o
                     cho dung BANG CHUNG TICH LUY. (k, h) chon bang CV theo nhom
                     vet tren tap huan luyen (toi da S - F), khong nhin tap test.

Chay giong supervised_baseline.py: doc 1 run-dir cua train_agents.py, dung lai
split + tham so, cham THEO VET (vet = mau), CI exact (Clopper-Pearson) + bootstrap
theo vet, McNemar ghep cap. Khong nap agent RL (de so, chay supervised_baseline.py
tren cung run-dir).

Dung:
  python3 extra_baselines.py --run-dir results/final_sparse --out results/extra_final
  (them --traces <file> neu duong dan trong provenance khong con dung)
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold

from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.features import (FEATURES, LAYER_GROUPS, ALLOW, RATELIMIT, REDIRECT, BLOCK,
                                  ACTION_NAMES)
from soc_mld_gym.policies import Policy, AlertBlock
from soc_mld_gym.split import split_traces, split_by_run

# Dung lai harness cua supervised_baseline (eval theo vet, CI, McNemar, classifier nguong)
from supervised_baseline import (eval_per_trace, bootstrap_ci, mcnemar, choose_tau,
                                  make_classifiers, ThresholdPolicy, EVAL_SEED0)

ACTION_IDS = {v: k for k, v in ACTION_NAMES.items()}
K_GRID = np.round(np.arange(0.1, 0.95, 0.1), 2)       # troi (drift) cua CUSUM
H_GRID = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]                # nguong dung


# ====================================================================== optimal stopping
def stopping_outcome(probs, labels, k, h, max_steps):
    """Mo phong CUSUM tren mot vet main (chi Allow/Block). Tra (stopped_before_leak,
    benign_harmed) giong trace_outcome cua supervised_baseline nhung kich hoat theo
    bang chung tich luy S_t thay vi p_t >= tau."""
    s = 0.0
    for p, y in zip(probs[:max_steps], labels[:max_steps]):
        s = max(0.0, s + p - k)
        if s >= h:                      # DUNG -> Block cua so nay
            return bool(y == 1), True
        if y == 1:
            return False, False         # cua so attack bi Allow -> da lot
    return False, False


def choose_stopping(clf_factory, train_df, max_steps, feats):
    """Chon (k, h) bang out-of-fold theo nhom vet: toi da S - F tren TAP HUAN LUYEN."""
    main = train_df[train_df["kind"] == "main"].sort_values(["trace_id", "step"])
    X, y, g = main[feats].to_numpy(), main["is_attack"].to_numpy(), main["trace_id"].to_numpy()
    n_groups = len(np.unique(g))
    oof = np.zeros(len(main))
    for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(X, y, g):
        clf = clf_factory()
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    main = main.assign(p=oof)
    best = None
    for k in K_GRID:
        for h in H_GRID:
            s_hits, n_att, f_hits, n_ben = 0, 0, 0, 0
            for _, t in main.groupby("trace_id", sort=False):
                att = int(t["is_attack"].iloc[0]) == 1
                stopped, harmed = stopping_outcome(t["p"].to_numpy(), t["is_attack"].to_numpy(),
                                                   k, h, max_steps)
                if att:
                    n_att += 1; s_hits += stopped
                else:
                    n_ben += 1; f_hits += harmed
            s, f = s_hits / max(n_att, 1), f_hits / max(n_ben, 1)
            score = s - f
            if best is None or score > best[0] + 1e-12:
                best = (score, float(k), float(h), s, f)
    return best   # (score, k, h, S_train, F_train)


class OptimalStoppingPolicy(Policy):
    name = "optimal_stopping"

    def __init__(self, clf, k, h, feat_idx=None, name="optimal_stopping"):
        self.clf, self.k, self.h, self.name = clf, k, h, name
        self.feat_idx = np.arange(len(FEATURES)) if feat_idx is None else np.asarray(feat_idx)
        self.s = 0.0

    def reset(self, env):
        self.s = 0.0

    def act(self, env, obs):
        if env.status in (REDIRECT, BLOCK):
            return self._idx(env, env.status)
        p = self.clf.predict_proba(env.last_raw[self.feat_idx].reshape(1, -1))[0, 1]
        self.s = max(0.0, self.s + p - self.k)
        return self._idx(env, BLOCK if self.s >= self.h else ALLOW)


# ====================================================================== contextual bandit
def myopic_reward(action_id, label):
    """Phan thuong MOT BUOC (dong nghia mot-buoc cua muc tieu sparse): xu ly dung
    cua so hien tai. attack -> nen chan (Block/Redirect); benign -> nen de qua (Allow),
    RateLimit la phong thu nhe (phat nhe), Block/Redirect benign la FP cung."""
    if label == 1:                                   # cua so tan cong
        if action_id in (BLOCK, REDIRECT):
            return 1.0
        if action_id == RATELIMIT:
            return 0.0
        return -1.0                                  # Allow -> de lot
    if action_id == ALLOW:                           # cua so hop le
        return 1.0
    if action_id == RATELIMIT:
        return -0.5                                  # phong thu qua muc nhe
    return -1.0                                      # Block/Redirect benign -> FP cung


class LinearBandit:
    """Contextual bandit tuyen tinh e-greedy: uoc luong Q_a(x) = w_a . x bang ridge."""

    def __init__(self, n_actions, dim, ridge=1.0, eps=0.1, seed=0):
        self.na = n_actions
        self.A = [np.eye(dim) * ridge for _ in range(n_actions)]
        self.b = [np.zeros(dim) for _ in range(n_actions)]
        self.w = [np.zeros(dim) for _ in range(n_actions)]
        self.eps = eps
        self.rng = np.random.default_rng(seed)

    def select(self, x, explore):
        if explore and self.rng.random() < self.eps:
            return int(self.rng.integers(self.na))
        q = [float(self.w[a] @ x) for a in range(self.na)]
        return int(np.argmax(q))

    def update(self, a, x, r):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
        self.w[a] = np.linalg.solve(self.A[a], self.b[a])


def train_bandit(store, actions, env_kwargs, epochs=8, eps=0.1, seed=0):
    """Huan luyen bandit truc tiep trong env tren cac vet main cua tap huan luyen.
    Phan thuong mot-buoc tu nhan cua cua so dang xet (myopic_reward)."""
    env = SOCMLDEnv(store, actions=actions, **env_kwargs)
    dim = env.observation_space.shape[0]
    bandit = LinearBandit(env.action_space.n, dim, eps=eps, seed=seed)
    traces = store.main_attack + store.main_benign
    rng = np.random.default_rng(seed + 1)
    for ep in range(epochs):
        for i in rng.permutation(len(traces)):
            tr = traces[int(i)]
            obs, _ = env.reset(seed=seed + ep * 100000 + int(i), options={"trace": tr})
            step = 0
            done = False
            while not done:
                a = bandit.select(np.asarray(obs, dtype=float), explore=True)
                label = int(tr.is_attack[min(step, len(tr.is_attack) - 1)])
                r = myopic_reward(actions[a], label)
                nobs, _, term, trunc, _ = env.step(a)
                bandit.update(a, np.asarray(obs, dtype=float), r)
                obs = nobs
                step += 1
                done = term or trunc
    return bandit


class ContextualBanditPolicy(Policy):
    name = "contextual_bandit"

    def __init__(self, bandit, name="contextual_bandit"):
        self.bandit, self.name = bandit, name

    def act(self, env, obs):
        return self.bandit.select(np.asarray(obs, dtype=float), explore=False)


# ====================================================================== main
def build_split(traces, args):
    df = pd.read_csv(traces)
    if args.get("test_runs"):
        return split_by_run(df, args["test_runs"], args.get("train_runs"),
                            args.get("holdout_scenarios") or [])
    return split_traces(df, args["test_frac"], args["split_seed"],
                        args.get("holdout_scenarios") or [])


def summarise(pt, bootstrap, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in pt.groupby("policy", sort=False):
        att, ben = g[g["is_attack"] == 1], g[g["is_attack"] == 0]
        row = {"policy": name, "n_attack_traces": len(att), "n_benign_traces": len(ben)}
        for key, col, part in [("S", "stopped", att), ("hardFP", "hard_fp", ben),
                               ("softFP", "soft_fp", ben)]:
            row[key], row[key + "_lo"], row[key + "_hi"] = bootstrap_ci(part[col], bootstrap, rng)
            k, n = int((part[col] >= 0.5).sum()), len(part)
            if n:
                ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
                row[key + "_k"], row[key + "_bin"] = k, k / n
                row[key + "_cp_lo"], row[key + "_cp_hi"] = ci.low, ci.high
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--bandit-epochs", type=int, default=8)
    ap.add_argument("--bandit-eps", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    prov = json.load(open(os.path.join(a.run_dir, "provenance.json"), encoding="utf-8"))
    args = prov["args"]
    traces = a.traces or prov["traces_file"]
    source = prov.get("data_source", "REAL")
    if "DUMMY" in os.path.basename(traces).upper():
        source = "DUMMY"
        print("!!! CANH BAO: du lieu GIA (DUMMY). KHONG dung cho bai. !!!\n")
    os.makedirs(a.out, exist_ok=True)

    train_df, test_df = build_split(traces, args)
    train_store = TraceStore(train_df)
    test_store = TraceStore(test_df, norm=(train_store.mean, train_store.std))
    drop = args.get("drop_groups") or []
    env_kwargs = dict(reward_mode=args["reward_mode"], benign_ratio=args["benign_ratio"],
                      max_steps=a.max_steps, soft_fp_penalty=args.get("soft_fp_penalty", 0.0),
                      dense_variant=args.get("dense_variant", "default"), drop_groups=drop)
    actions = [ACTION_IDS[n] for n in prov["actions"]]
    dropped = {f for gname in drop for f in LAYER_GROUPS[gname]}
    feats = [f for f in FEATURES if f not in dropped]
    feat_idx = [FEATURES.index(f) for f in feats]
    test_traces = test_store.main_attack + test_store.main_benign
    print(f"Tap kiem tra: {len(test_store.main_attack)} vet tan cong, "
          f"{len(test_store.main_benign)} vet hop le (moi vet = 1 mau)\n")

    info = {}
    policies = []

    # -- optimal stopping (CUSUM) --------------------------------------------------
    factory = lambda: make_classifiers(a.seed)["sup_rf"]
    score, k, h, s_tr, f_tr = choose_stopping(factory, train_df, a.max_steps, feats)
    clf = factory()
    tr_main = train_df[train_df["kind"] == "main"]
    clf.fit(tr_main[feats].to_numpy(), tr_main["is_attack"].to_numpy())
    info["optimal_stopping"] = {"k": k, "h": h, "train_S": s_tr, "train_F": f_tr, "clf": "sup_rf"}
    print(f"optimal_stopping: k={k:.2f}, h={h:.2f} (OOF train: S={s_tr:.3f}, F={f_tr:.3f})")
    policies.append(OptimalStoppingPolicy(clf, k, h, feat_idx))

    # -- contextual bandit ---------------------------------------------------------
    bandit = train_bandit(train_store, actions, env_kwargs,
                          epochs=a.bandit_epochs, eps=a.bandit_eps, seed=a.seed)
    info["contextual_bandit"] = {"epochs": a.bandit_epochs, "eps": a.bandit_eps,
                                 "actions": [ACTION_NAMES[x] for x in actions]}
    print(f"contextual_bandit: {a.bandit_epochs} epoch, eps={a.bandit_eps}")
    policies.append(ContextualBanditPolicy(bandit))

    # -- nguong classifier (tham chieu) + alert_block ------------------------------
    score_t, tau, _, _ = choose_tau(factory, train_df, a.max_steps, feats)
    clf_t = factory()
    clf_t.fit(tr_main[feats].to_numpy(), tr_main["is_attack"].to_numpy())
    policies.append(ThresholdPolicy(clf_t, tau, "sup_rf_threshold", feat_idx))
    policies.append(AlertBlock())

    # -- danh gia theo vet ---------------------------------------------------------
    per_trace = []
    for pol in policies:
        env = SOCMLDEnv(test_store, actions=actions, **env_kwargs)
        for r in eval_per_trace(env, pol, test_traces, a.repeats, EVAL_SEED0):
            per_trace.append(dict(r, policy=pol.name))
    pt = pd.DataFrame(per_trace)
    pt.to_csv(os.path.join(a.out, "per_trace.csv"), index=False)

    sm = summarise(pt, a.bootstrap, a.seed)
    sm.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    att = pt[pt["is_attack"] == 1].pivot(index="trace_id", columns="policy", values="stopped")
    names = list(att.columns)
    tests = []
    for i, p1 in enumerate(names):
        for p2 in names[i + 1:]:
            n10, n01, p = mcnemar(att[p1], att[p2])
            tests.append({"policy_a": p1, "policy_b": p2, "a_only": n10, "b_only": n01, "p_value": p})
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "mcnemar_attack.csv"), index=False)

    with open(os.path.join(a.out, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump({"data_source": source, "from_run": os.path.abspath(a.run_dir),
                   "traces_file": os.path.abspath(traces), "train_args": args,
                   "args": vars(a), "baselines": info, "eval_seed0": EVAL_SEED0,
                   "finished": datetime.now().isoformat(timespec="seconds")},
                  f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 160)
    print("\nKet qua THEO VET (CI 95% exact Clopper-Pearson theo vet):")
    print(sm[["policy", "n_attack_traces", "S", "S_bin", "S_cp_lo", "S_cp_hi",
              "n_benign_traces", "hardFP", "hardFP_cp_hi", "softFP", "softFP_bin"]]
          .round(3).to_string(index=False))
    print(f"\n-> {a.out}/summary.csv, per_trace.csv, mcnemar_attack.csv, provenance.json")


if __name__ == "__main__":
    main()
