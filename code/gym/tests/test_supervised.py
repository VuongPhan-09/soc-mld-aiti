#!/usr/bin/env python3
"""Kiem thu baseline hoc giam sat va danh gia theo vet (du lieu GIA).

Dung (tu thu muc gym/):
  python3 tests/test_supervised.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym import SOCMLDEnv, TraceStore  # noqa: E402
from soc_mld_gym.features import FEATURES  # noqa: E402
from supervised_baseline import (ThresholdPolicy, trace_outcome, eval_per_trace,  # noqa: E402
                                 mcnemar, make_classifiers)
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


df = mk.make(60, np.random.default_rng(0), main_only=False)
store = TraceStore(df)
env = SOCMLDEnv(store, reward_mode="sparse")
traces = store.main_attack + store.main_benign

# 1. reset(options={"trace": ...}) chay dung vet duoc chi dinh
for tr in traces[:5]:
    env.reset(seed=1, options={"trace": tr})
    assert env.main is tr and np.allclose(env.last_raw, tr.X[0])
ok("reset(options=trace) chay dung vet chi dinh")

# 2. mo phong dung de chon tau == ket qua cua env, voi moi tau
main = df[df["kind"] == "main"]
clf = make_classifiers(0)["sup_rf"].fit(main[FEATURES].to_numpy(), main["is_attack"].to_numpy())
for tau in (0.1, 0.5, 0.9, 1.01):
    pol = ThresholdPolicy(clf, tau, "t")
    got = eval_per_trace(env, pol, traces, repeats=1, seed0=0)
    for tr, r in zip(traces, got):
        p = clf.predict_proba(tr.X)[:, 1]
        stopped, harmed = trace_outcome(p, tr.is_attack, tau, env.max_steps)
        assert bool(r["stopped"]) == stopped, (tau, tr.trace_id)
        if r["is_attack"] == 0:
            assert bool(r["hard_fp"]) == harmed, (tau, tr.trace_id)
ok("mo phong chon tau khop ket qua env (4 nguong, moi vet)")

# 3. McNemar
n10, n01, p = mcnemar([1, 1, 1, 0], [1, 1, 1, 0])
assert (n10, n01, p) == (0, 0, 1.0)
n10, n01, p = mcnemar([1] * 10, [0] * 10)
assert (n10, n01) == (10, 0) and p < 0.01
ok("McNemar: khong khac biet -> p=1; 10/0 -> p<0.01")

print(f"\n{passed} kiem thu dat")
