#!/usr/bin/env python3
"""Kiem thu 2 baseline bo sung: optimal-stopping (CUSUM) va contextual bandit (du lieu GIA).

Dung (tu thu muc gym/):
  python3 tests/test_extra_baselines.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym import SOCMLDEnv, TraceStore  # noqa: E402
from soc_mld_gym.features import FEATURES, ALLOW, RATELIMIT, REDIRECT, BLOCK  # noqa: E402
from supervised_baseline import eval_per_trace, make_classifiers  # noqa: E402
from extra_baselines import (OptimalStoppingPolicy, ContextualBanditPolicy, LinearBandit,  # noqa: E402
                             choose_stopping, stopping_outcome, train_bandit, myopic_reward)
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


ACTIONS = [ALLOW, RATELIMIT, REDIRECT, BLOCK]
df = mk.make(80, np.random.default_rng(0), main_only=False)
main_df = df[df["kind"] == "main"]
store = TraceStore(df)
env = SOCMLDEnv(store, actions=ACTIONS, reward_mode="sparse")
traces = store.main_attack + store.main_benign
feat_idx = list(range(len(FEATURES)))


def split_means(rows):
    att = [r["stopped"] for r in rows if r["is_attack"] == 1]
    ben = [r["hard_fp"] for r in rows if r["is_attack"] == 0]
    return float(np.mean(att)), float(np.mean(ben))


# 1. myopic_reward: dung huong (attack -> chan tot; benign -> de qua tot)
assert myopic_reward(BLOCK, 1) == 1.0 and myopic_reward(ALLOW, 1) == -1.0
assert myopic_reward(ALLOW, 0) == 1.0 and myopic_reward(BLOCK, 0) == -1.0
assert myopic_reward(RATELIMIT, 0) == -0.5
ok("myopic_reward: dung huong cho attack/benign")

# 2. choose_stopping tim duoc (k,h) tren tap huan luyen, S cao hon F
factory = lambda: make_classifiers(0)["sup_rf"]
score, k, h, s_tr, f_tr = choose_stopping(factory, df, env.max_steps, FEATURES)
assert 0.1 <= k <= 0.95 and h in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
assert s_tr > f_tr, (s_tr, f_tr)
ok(f"choose_stopping: k={k:.2f} h={h:.2f} train S={s_tr:.2f} > F={f_tr:.2f}")

# 3. OptimalStoppingPolicy chay tren env: chan attack tot hon hai benign
clf = factory().fit(main_df[FEATURES].to_numpy(), main_df["is_attack"].to_numpy())
pol = OptimalStoppingPolicy(clf, k, h, feat_idx)
rows = eval_per_trace(env, pol, traces, repeats=1, seed0=0)
s_att, f_ben = split_means(rows)
assert s_att > 0.5 and s_att > f_ben, (s_att, f_ben)
ok(f"optimal_stopping: S(attack)={s_att:.2f} > FP(benign)={f_ben:.2f}")

# 4. mo phong CUSUM (stopping_outcome) KHOP ket qua env, tung vet
pol2 = OptimalStoppingPolicy(clf, k, h, feat_idx)
got = eval_per_trace(env, pol2, traces, repeats=1, seed0=0)
for tr, r in zip(traces, got):
    p = clf.predict_proba(tr.X)[:, 1]
    stopped, harmed = stopping_outcome(p, tr.is_attack, k, h, env.max_steps)
    assert bool(r["stopped"]) == stopped, tr.trace_id
    if r["is_attack"] == 0:
        assert bool(r["hard_fp"]) == harmed, tr.trace_id
ok("stopping_outcome khop ket qua env (moi vet)")

# 5. LinearBandit: sau khi thuong hanh dong 3 manh, select chon 3
b = LinearBandit(n_actions=4, dim=5, eps=0.0, seed=0)
x = np.ones(5)
for _ in range(20):
    b.update(3, x, 1.0)
    b.update(0, x, -1.0)
assert b.select(x, explore=False) == 3
ok("LinearBandit: hoc chon hanh dong duoc thuong")

# 6. contextual bandit huan luyen trong env: chan attack, de qua benign
bandit = train_bandit(store, ACTIONS, dict(reward_mode="sparse", benign_ratio=0.5,
                      max_steps=12, soft_fp_penalty=0.0, dense_variant="default",
                      drop_groups=[]), epochs=6, eps=0.1, seed=0)
polb = ContextualBanditPolicy(bandit)
rows_b = eval_per_trace(env, polb, traces, repeats=1, seed0=0)
s_att_b, f_ben_b = split_means(rows_b)
assert s_att_b > 0.5 and s_att_b > f_ben_b, (s_att_b, f_ben_b)
ok(f"contextual_bandit: S(attack)={s_att_b:.2f} > FP(benign)={f_ben_b:.2f}")

print(f"\n{passed} kiem thu extra_baselines dat")
