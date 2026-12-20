#!/usr/bin/env python3
"""Kiem thu SOCMLDEnv bang du lieu GIA. Chi kiem tra code chay dung,
khong tao ra ket qua nghien cuu nao.

Dung (tu thu muc gym/):
  python3 tests/test_env.py
"""
import os
import sys
import tempfile

import numpy as np
from gymnasium.utils.env_checker import check_env

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym import SOCMLDEnv, TraceStore  # noqa: E402
from soc_mld_gym.features import ALLOW, REDIRECT, BLOCK  # noqa: E402
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


def main():
    rng = np.random.default_rng(0)
    full = TraceStore(mk.make(200, rng, main_only=False))
    main_only = TraceStore(mk.make(200, rng, main_only=True))
    print("Du lieu GIA:\n" + full.summary())

    # 1. Chuan Gymnasium
    for mode in ("dense", "sparse"):
        check_env(SOCMLDEnv(full, reward_mode=mode, seed=1), skip_render_check=True)
    ok("check_env cua Gymnasium (dense, sparse)")

    # 2. Tu tat hanh dong khi khong co vet du lieu
    e = SOCMLDEnv(main_only)
    assert e.action_names() == ["Allow", "Block"], e.action_names()
    assert SOCMLDEnv(full).action_names() == ["Allow", "RateLimit", "Redirect", "Block"]
    try:
        SOCMLDEnv(main_only, actions=[ALLOW, REDIRECT, BLOCK])
        raise AssertionError("phai bao loi khi bat Redirect ma khong co vet honeypot")
    except ValueError:
        pass
    ok("hanh dong thieu du lieu bi tat / bao loi")

    # 3. Observation hop le, Block ket thuc episode
    e = SOCMLDEnv(full, seed=2)
    obs, _ = e.reset()
    assert obs.shape == (45,) and np.all(np.isfinite(obs))
    assert obs[41:].tolist() == [1, 0, 0, 0]  # bat dau o trang thai Allow
    _, _, term, _, info = e.step(e.actions.index(BLOCK))
    assert term and "episode_summary" in info
    ok("observation 45 chieu, Block ket thuc episode")

    # 4. Khong the 'cay diem' bang Redirect lap lai
    e = SOCMLDEnv(full, seed=3)
    for _ in range(50):
        e.reset()
        if e.episode_is_attack:
            break
    rewards = []
    for _ in range(6):
        _, r, term, trunc, _ = e.step(e.actions.index(REDIRECT))
        rewards.append(r)
        if term or trunc:
            break
    assert rewards[0] >= 10 and all(r <= 5 for r in rewards[1:]), rewards
    ok("Redirect lap lai khong cong +10 nhieu lan")

    # 5. Sparse: chi co thuong o buoc cuoi
    e = SOCMLDEnv(full, reward_mode="sparse", seed=4)
    for _ in range(20):
        e.reset()
        rs, done = [], False
        while not done:
            _, r, term, trunc, _ = e.step(e.action_space.sample())
            rs.append(r)
            done = term or trunc
        assert all(x == 0 for x in rs[:-1]) and rs[-1] in (-1.0, 1.0), rs
    ok("sparse: chi thuong +1/-1 o cuoi episode")

    # 6. Episode khong vuot max_steps
    e = SOCMLDEnv(full, max_steps=12, seed=5)
    for _ in range(100):
        e.reset()
        steps, done = 0, False
        while not done:
            _, _, term, trunc, _ = e.step(e.actions.index(ALLOW))
            steps += 1
            done = term or trunc
        assert steps <= 12
    ok("episode toi da 12 buoc")

    # 7. Cac episode phai khac nhau (bat loi seed bi gieo lai moi lan reset)
    e = SOCMLDEnv(full, seed=6)
    ids, kinds = set(), set()
    for _ in range(200):
        e.reset()
        ids.add(e.main.trace_id)
        kinds.add(e.episode_is_attack)
    assert len(ids) > 50 and kinds == {0, 1}, (len(ids), kinds)
    ok(f"200 lan reset cho {len(ids)} vet khac nhau, co ca tan cong lan hop le")

    # 8. Cot tuy chon trong: khong canh bao, va bao loi neu vet can no lai thieu
    import warnings
    df = mk.make(50, rng, main_only=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        TraceStore(df)
    bad = df.copy()
    bad.loc[bad["kind"] == "honeypot", "hp_interaction"] = np.nan
    try:
        TraceStore(bad)
        raise AssertionError("phai bao loi khi vet honeypot thieu hp_interaction")
    except ValueError:
        pass
    ok("cot tuy chon: khong canh bao, vet honeypot thieu so lieu thi bao loi")

    # 9. Doc tu file CSV
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "DUMMY_traces.csv")
        mk.make(50, rng, main_only=False).to_csv(p, index=False)
        SOCMLDEnv(p).reset(seed=0)
    ok("doc traces tu file CSV")

    print(f"\nTat ca {passed} kiem thu deu dat (du lieu GIA, chi kiem tra code).")


if __name__ == "__main__":
    main()
