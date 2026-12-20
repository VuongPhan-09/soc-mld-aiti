#!/usr/bin/env python3
"""6.2 Sim<->Live action-agreement (buoc 6)."""
import argparse, glob, json, os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.features import ACTION_NAMES
from soc_mld_gym.split import split_traces, split_by_run
from soc_mld_gym.policies import SB3Policy
from stable_baselines3 import PPO

ACTION_IDS = {v: k for k, v in ACTION_NAMES.items()}
REAL = {"Allow", "RateLimit", "Redirect", "Block"}
MIT = {"Block", "RateLimit", "Redirect"}


def sim_actions_by_scenario(sup_dir, traces_override, max_steps, repeats, seed0):
    sup = json.load(open(os.path.join(sup_dir, "provenance.json"), encoding="utf-8"))
    run_dir = sup["from_run"]
    traces = traces_override or sup.get("traces_file")
    model_path = os.path.join(run_dir, "ppo_seed0.zip")
    if not os.path.exists(model_path):
        home = os.path.expanduser("~")
        cands = (glob.glob(home + "/**/*v2*sparse*/ppo_seed0.zip", recursive=True)
                 or glob.glob(home + "/**/*sparse*/ppo_seed0.zip", recursive=True))
        if not cands:
            raise SystemExit("[LOI] khong thay ppo_seed0.zip. Chi --sup-dir khac.")
        model_path = max(cands, key=os.path.getmtime)
        run_dir = os.path.dirname(model_path)
        print(f"[SIM] tu dong tim model: {model_path}")
    run = json.load(open(os.path.join(run_dir, "provenance.json"), encoding="utf-8"))
    args = run["args"]
    print(f"[SIM] run_dir={run_dir}\n[SIM] model={model_path}\n[SIM] traces={traces}")

    df = pd.read_csv(traces)
    if args.get("test_runs"):
        train_df, test_df = split_by_run(df, args["test_runs"], args.get("train_runs"),
                                         args.get("holdout_scenarios") or [])
    else:
        train_df, test_df = split_traces(df, args["test_frac"], args["split_seed"],
                                         args.get("holdout_scenarios") or [])
    train_store = TraceStore(train_df)
    test_store = TraceStore(test_df, norm=(train_store.mean, train_store.std))
    env_kwargs = dict(reward_mode=args["reward_mode"], benign_ratio=args["benign_ratio"],
                      max_steps=max_steps, soft_fp_penalty=args.get("soft_fp_penalty", 0.0),
                      dense_variant=args.get("dense_variant", "default"),
                      drop_groups=args.get("drop_groups") or [])
    actions = [ACTION_IDS[n] for n in run["actions"]]
    print(f"[SIM] actions = {run['actions']}  reward={args['reward_mode']}")

    pol = SB3Policy(PPO.load(model_path, device="cpu"), "ppo_live")
    env = SOCMLDEnv(test_store, actions=actions, **env_kwargs)
    by = defaultdict(Counter)
    for i, tr in enumerate(test_store.main_attack):
        for r in range(repeats):
            obs, _ = env.reset(seed=seed0 + i * 1000 + r, options={"trace": tr})
            pol.reset(env)
            done = False
            while not done:
                a = int(pol.act(env, obs))
                by[tr.scenario][ACTION_NAMES[actions[a]]] += 1
                obs, _, term, trunc, info = env.step(a)
                done = term or trunc
    return by


def live_actions_by_scenario(live_csv, exec_csv, atk_ip):
    live = pd.read_csv(live_csv)
    live["t"] = pd.to_numeric(live["t"], errors="coerce")
    live = live[(live.ip == atk_ip) & (live.action.isin(REAL))].dropna(subset=["t"])
    ex = pd.read_csv(exec_csv)
    ex = ex[(ex.src_ip == atk_ip) & (ex.scenario != "idle")].copy()
    ex["s"] = pd.to_numeric(ex.start_epoch, errors="coerce")
    ex["e"] = pd.to_numeric(ex.end_epoch, errors="coerce")
    lo, hi = live.t.min(), live.t.max()
    ex = ex[(ex.e >= lo - 10) & (ex.s <= hi + 10)].dropna(subset=["s", "e"])
    print(f"[LIVE] cua so .130 co hanh dong thuc: {len(live)} | khung {lo:.0f}..{hi:.0f} | exec trong khung: {len(ex)}")
    by = defaultdict(Counter)
    unmapped = 0
    for _, w in live.iterrows():
        t = w.t
        cand = ex[(ex.s < t) & (ex.e > t - 10)]
        if cand.empty:
            unmapped += 1
            continue
        best = None
        for _, e in cand.iterrows():
            ov = min(e.e, t) - max(e.s, t - 10)
            if best is None or ov > best[0]:
                best = (ov, e.scenario)
        by[best[1]][w.action] += 1
    print(f"[LIVE] cua so khong map duoc (idle/giua 2 kich ban): {unmapped}")
    return by


def majority(counter, pool=None):
    c = counter if pool is None else Counter({k: v for k, v in counter.items() if k in pool})
    return c.most_common(1)[0][0] if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sup-dir", default="../data/final_sup")
    ap.add_argument("--live", default="../data/live_campaign.csv")
    ap.add_argument("--exec", default="../data/live_attacker_exec_log.csv")
    ap.add_argument("--traces", default=None)
    ap.add_argument("--atk-ip", default="192.168.70.130")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=200000)
    ap.add_argument("--out", default="../data/action_agreement.csv")
    a = ap.parse_args()

    sim = sim_actions_by_scenario(a.sup_dir, a.traces, a.max_steps, a.repeats, a.seed0)
    live = live_actions_by_scenario(a.live, a.exec, a.atk_ip)

    scns = sorted(set(sim) & set(live))
    rows, agree_all, agree_mit, n_mit = [], 0, 0, 0
    for s in scns:
        sa, la = majority(sim[s]), majority(live[s])
        sm, lm = majority(sim[s], MIT), majority(live[s], MIT)
        ok_all = sa == la
        ok_mit = (sm is not None and lm is not None and sm == lm)
        agree_all += ok_all
        if sm is not None and lm is not None:
            n_mit += 1
            agree_mit += ok_mit
        rows.append({"scenario": s, "sim_major": sa, "live_major": la, "agree_all": ok_all,
                     "sim_mit": sm, "live_mit": lm, "agree_mit": ok_mit,
                     "live_counts": dict(live[s]), "sim_counts": dict(sim[s])})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)

    n = len(scns)
    print("\n" + "=" * 64)
    print(f"SIM<->LIVE ACTION AGREEMENT  ({n} kich ban map duoc ca 2 ben)")
    print("=" * 64)
    print(out[["scenario", "sim_major", "live_major", "agree_all", "sim_mit", "live_mit", "agree_mit"]].to_string(index=False))
    print("-" * 64)
    print(f"Dong thuan hanh dong TROI (gom Allow): {agree_all}/{n} = {agree_all/max(n,1):.1%}")
    print(f"Dong thuan hanh dong GIAM THIEU troi : {agree_mit}/{n_mit} = {agree_mit/max(n_mit,1):.1%}")
    print("\nMa tran (sim_mit -> live_mit):")
    cm = Counter((r["sim_mit"], r["live_mit"]) for r in rows if r["sim_mit"] and r["live_mit"])
    for (sm, lm), c in sorted(cm.items(), key=lambda x: -x[1]):
        print(f"  sim={sm:10s} live={lm:10s} : {c}")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
