#!/usr/bin/env python3
"""Kiem thu bo danh gia va cac chinh sach so sanh (du lieu GIA).

Dung (tu thu muc gym/):
  python3 tests/test_eval.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym import SOCMLDEnv, TraceStore  # noqa: E402
from soc_mld_gym.features import REDIRECT  # noqa: E402
from soc_mld_gym.policies import AlwaysAllow, RandomPolicy, RuleAutoRedirect, AlertBlock  # noqa: E402
from soc_mld_gym.evaluate import run_episodes, metrics, wilson  # noqa: E402
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


def main():
    store = TraceStore(mk.make(300, np.random.default_rng(1), main_only=False))

    # 1. Cong bang: cung seed -> cung chuoi episode cho moi chinh sach
    seqs = []
    for pol in (AlwaysAllow(), RandomPolicy(seed=7)):
        eps = run_episodes(SOCMLDEnv(store), pol, 100, seed0=0)
        seqs.append([(e["scenario"], e["is_attack"]) for e in eps])
    assert seqs[0] == seqs[1]
    ok("moi chinh sach chay tren cung chuoi episode")

    # 2. AlwaysAllow: khong chan gi, khong chan nham
    m = metrics(run_episodes(SOCMLDEnv(store), AlwaysAllow(), 200))
    assert m["stopped_before_leak"] == 0 and m["eventually_mitigated"] == 0 and m["false_positive"] == 0
    assert m["share_Allow"] == 1.0
    ok("always_allow: 0 chan, 0 chan nham, 100% Allow")

    # 3. AlertBlock chi dung Allow va Block
    m = metrics(run_episodes(SOCMLDEnv(store), AlertBlock(), 200))
    assert m.get("share_RateLimit", 0) == 0 and m.get("share_Redirect", 0) == 0
    ok("alert_block chi dung Allow/Block")

    # 4. RuleAutoRedirect giu nguyen trang thai sau khi da Redirect
    env, pol = SOCMLDEnv(store, seed=3), RuleAutoRedirect()
    for _ in range(200):
        obs, _ = env.reset()
        done, redirected = False, False
        while not done:
            a = env.actions[pol.act(env, obs)]
            if redirected:
                assert a == REDIRECT
            redirected = redirected or a == REDIRECT
            obs, _, term, trunc, _ = env.step(env.actions.index(a))
            done = term or trunc
    ok("rule_auto_redirect giu Redirect sau khi da chuyen")

    # 5. Khoang tin cay Wilson
    p, lo, hi = wilson(0, 10)
    assert p == 0 and lo == 0 and 0 < hi < 0.35
    p, lo, hi = wilson(10, 10)
    assert p == 1 and hi == 1 and 0.65 < lo < 1
    ok("khoang tin cay Wilson dung o hai bien")

    # 6. Du ca 6 nhom thuoc do
    for k in ("stopped_before_leak", "false_positive", "mean_time_to_mitigate",
              "honeypot_capture", "mean_return", "share_Allow"):
        assert k in m, k
    ok("bo danh gia tra ve du cac thuoc do trong file MDP")

    print(f"\nTat ca {passed} kiem thu danh gia deu dat (du lieu GIA, chi kiem tra code).")


if __name__ == "__main__":
    main()
