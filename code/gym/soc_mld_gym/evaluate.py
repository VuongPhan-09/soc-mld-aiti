"""Bo danh gia chung cho moi chinh sach (baseline va agent RL).

Moi chinh sach duoc chay tren CUNG mot chuoi episode (cung seed cho tung
episode), de so sanh cong bang. Ti le duoc bao cao kem khoang tin cay 95%
(Wilson).
"""
import math
from collections import Counter

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def run_episodes(env, policy, n_episodes, seed0=0):
    episodes = []
    for k in range(n_episodes):
        obs, info = env.reset(seed=seed0 + k)
        policy.reset(env)
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy.act(env, obs))
            ret += r
            done = term or trunc
        s = dict(info["episode_summary"])
        s["return"] = ret
        episodes.append(s)
    return episodes


def metrics(episodes):
    att = [e for e in episodes if e["is_attack"] == 1]
    ben = [e for e in episodes if e["is_attack"] == 0]
    stopped = sum(1 for e in att if e["mitigated"] and e["leaked_windows"] == 0)
    eventual = sum(1 for e in att if e["mitigated"])
    hp = sum(1 for e in att if e["honeypot_interaction"])
    fp = sum(1 for e in ben if e["benign_harmed"])
    ttm = [e["first_mitigation_step"] for e in att if e["first_mitigation_step"] is not None]
    acts = Counter()
    for e in episodes:
        acts.update(e["action_counts"])
    total = sum(acts.values()) or 1

    out = {"n_episodes": len(episodes), "n_attack": len(att), "n_benign": len(ben)}
    for key, k, n in [("stopped_before_leak", stopped, len(att)),
                      ("eventually_mitigated", eventual, len(att)),
                      ("honeypot_capture", hp, len(att)),
                      ("false_positive", fp, len(ben))]:
        p, lo, hi = wilson(k, n)
        out[key], out[key + "_lo"], out[key + "_hi"] = p, lo, hi
    out["mean_time_to_mitigate"] = float(np.mean(ttm)) if ttm else float("nan")
    out["mean_return"] = float(np.mean([e["return"] for e in episodes]))
    for name, c in sorted(acts.items()):
        out["share_" + name] = c / total
    out["fallback_trace_rate"] = float(np.mean([e["used_other_scenario_trace"] for e in episodes]))
    return out
