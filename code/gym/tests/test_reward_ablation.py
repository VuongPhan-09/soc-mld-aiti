#!/usr/bin/env python3
"""Kiem thu cac tuy chon reward / ablation cua SOCMLDEnv (du lieu GIA).

Dung (tu thu muc gym/):
  python3 tests/test_reward_ablation.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym import SOCMLDEnv, TraceStore  # noqa: E402
from soc_mld_gym.features import (ALLOW, RATELIMIT, REDIRECT, BLOCK,  # noqa: E402
                                  FEATURES, LAYER_GROUPS)
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


df = mk.make(60, np.random.default_rng(0), main_only=False)
store = TraceStore(df)


def run(env, trace, act):
    """Chay 1 episode tren vet chi dinh voi ham chon hanh dong act(t) -> (rewards, summary)."""
    env.reset(seed=0, options={"trace": trace})
    rewards, done, t = [], False, 0
    while not done:
        _, r, term, trunc, info = env.step(env.actions.index(act(t)))
        rewards.append(r)
        done, t = term or trunc, t + 1
    return rewards, info["episode_summary"]


# 1. mac dinh khong doi: sparse, benign bi RateLimit van nhan +1 (hanh vi cu)
env = SOCMLDEnv(store, reward_mode="sparse")
ben = store.main_benign[0]
rw, s = run(env, ben, lambda t: RATELIMIT)
assert rw[-1] == 1.0 and s["benign_ratelimited"] and not s["benign_harmed"]
ok("mac dinh (lambda=0): benign bi RateLimit -> +1 nhu cu")

# 2. lambda: benign bi RateLimit -> 1 - lambda; Allow van +1; Block van -1
for lam in (0.5, 1.0, 2.0):
    env = SOCMLDEnv(store, reward_mode="sparse", soft_fp_penalty=lam)
    assert run(env, ben, lambda t: RATELIMIT)[0][-1] == 1.0 - lam
    assert run(env, ben, lambda t: ALLOW)[0][-1] == 1.0
    assert run(env, ben, lambda t: BLOCK)[0][-1] == -1.0
ok("soft_fp_penalty: RateLimit benign -> 1 - lambda; Allow +1; Block -1")

# 3. dense 'once': bonus honeypot chi tinh 1 lan / episode
att_hp = [t for t in store.main_attack
          if any(h.hp.sum() >= 2 for h in store.by_kind_scenario["honeypot"].get(t.scenario, []))]
assert att_hp, "du lieu gia can co vet honeypot co >= 2 cua so tuong tac"
R = SOCMLDEnv(store).R
for variant in ("default", "once"):
    totals = []
    for tr in att_hp:
        env = SOCMLDEnv(store, reward_mode="dense", dense_variant=variant)
        rw, s = run(env, tr, lambda t: REDIRECT)
        n_bonus = sum(1 for r in rw if r in (R["honeypot_bonus"], R["attack_mitigated"] + R["honeypot_bonus"]))
        totals.append(n_bonus)
    if variant == "once":
        assert max(totals) <= 1, totals
    else:
        assert max(totals) >= 2, totals
ok("dense 'once': bonus honeypot <= 1 lan/episode (default thi nhieu lan)")

# 4. PBRS: tong thuong co chiet khau == thuong sparse co chiet khau, voi MOI chinh sach
rng = np.random.default_rng(1)
for lam in (0.0, 1.0):
    pb = SOCMLDEnv(store, reward_mode="dense", dense_variant="pbrs", soft_fp_penalty=lam, gamma=0.99)
    sp = SOCMLDEnv(store, reward_mode="sparse", soft_fp_penalty=lam)
    for k in range(200):
        tr = (store.main_attack + store.main_benign)[k % (len(store.main_attack) + len(store.main_benign))]
        seq = rng.choice(pb.actions, size=pb.max_steps)
        r_pb, _ = run(pb, tr, lambda t: seq[t])
        r_sp, _ = run(sp, tr, lambda t: seq[t])
        assert len(r_pb) == len(r_sp)
        g = 0.99 ** np.arange(len(r_pb))
        assert abs(np.dot(g, r_pb) - np.dot(g, r_sp)) < 1e-9, (k, np.dot(g, r_pb), np.dot(g, r_sp))
ok("PBRS: tong co chiet khau = sparse co chiet khau (200 episode ngau nhien x 2 lambda)")

# 5. drop_groups: dac trung cua nhom bi bo = 0 trong observation; nhom khac giu nguyen
full = SOCMLDEnv(store, reward_mode="sparse")
for g in LAYER_GROUPS:
    abl = SOCMLDEnv(store, reward_mode="sparse", drop_groups=[g])
    o_full, _ = full.reset(seed=3, options={"trace": ben})
    o_abl, _ = abl.reset(seed=3, options={"trace": ben})
    idx = [FEATURES.index(f) for f in LAYER_GROUPS[g]]
    keep = [i for i in range(len(FEATURES)) if i not in idx]
    assert np.all(o_abl[idx] == 0) and np.allclose(o_abl[keep], o_full[keep])
try:
    SOCMLDEnv(store, drop_groups=["khong_ton_tai"])
    raise AssertionError("phai bao loi")
except ValueError:
    pass
ok("drop_groups: che dung nhom, nhom con lai khong doi; ten sai -> loi")

# 6. ablation hanh dong
env = SOCMLDEnv(store, reward_mode="sparse", actions=[ALLOW, BLOCK])
assert env.action_space.n == 2 and env.action_names() == ["Allow", "Block"]
ok("ablation hanh dong: chi Allow/Block -> action_space = 2")

print(f"\n{passed} kiem thu dat")
