#!/usr/bin/env python3
"""Baseline hoc giam sat (classifier + nguong) va danh gia THEO VET.

Tra loi gop y reviewer:
  1.4 (vi sao can RL): classifier RandomForest / HistGradientBoosting hoc tren
      cua so cua TAP HUAN LUYEN; chinh sach: p(attack) >= tau thi Block, nguoc
      lai Allow. tau chon bang cross-validation theo nhom vet tren tap huan
      luyen (khong nhin tap kiem tra).
  1.1 (co mau hieu dung = so vet): moi vet main cua tap kiem tra la MOT mau
      (khong replay 2000 episode). CI bang bootstrap theo vet; so sanh cap
      bang McNemar (exact) giua cac chinh sach tren CUNG cac vet.

Dung lai dung split/tham so cua mot lan chay train_agents.py (doc
provenance.json) va nap cac model DQN/PPO da luu trong thu muc do, de moi
chinh sach duoc cham tren cung mot tap vet.

Dung:
  python3 supervised_baseline.py --run-dir results/run1_v2_sparse --out results/sup_run1_v2
  (them --traces <file> neu duong dan traces trong provenance khong con dung)
"""
import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GroupKFold

from soc_mld_gym import SOCMLDEnv, TraceStore
from soc_mld_gym.features import FEATURES, ALLOW, BLOCK, ACTION_NAMES, LAYER_GROUPS

ACTION_IDS = {v: k for k, v in ACTION_NAMES.items()}
from soc_mld_gym.policies import Policy, AlwaysAllow, RandomPolicy, RuleAutoRedirect, AlertBlock, SB3Policy
from soc_mld_gym.split import split_traces, split_by_run

TAU_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)
EVAL_SEED0 = 200_000


def make_classifiers(seed):
    return {
        "sup_rf": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=seed, n_jobs=-1),
        "sup_hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
    }


class ThresholdPolicy(Policy):
    """Block khi p(attack | cua so hien tai) >= tau. Chi dung dac trung tho cua cua so
    hien tai (env.last_raw) — cung thong tin ma baseline luat duoc dung."""

    def __init__(self, clf, tau, name, feat_idx=None):
        self.clf, self.tau, self.name = clf, tau, name
        self.feat_idx = np.arange(len(FEATURES)) if feat_idx is None else np.asarray(feat_idx)

    def act(self, env, obs):
        p = self.clf.predict_proba(env.last_raw[self.feat_idx].reshape(1, -1))[0, 1]
        return self._idx(env, BLOCK if p >= self.tau else ALLOW)


def trace_outcome(probs, labels, tau, max_steps):
    """Mo phong chinh sach nguong tren mot vet main (chi Allow/Block).
    Tra ve (stopped_before_leak, benign_harmed) giong dinh nghia trong env."""
    for p, y in zip(probs[:max_steps], labels[:max_steps]):
        if p >= tau:
            # Block. Env chi tinh "mitigated" khi cua so bi Block co nhan attack
            return bool(y == 1), True
        if y == 1:
            return False, False   # cua so attack bi Allow -> da lot
    return False, False


def choose_tau(clf_factory, train_df, max_steps, feats):
    """Chon tau bang out-of-fold theo nhom vet: toi da S - F tren TAP HUAN LUYEN."""
    main = train_df[train_df["kind"] == "main"].sort_values(["trace_id", "step"])
    X, y, g = main[feats].to_numpy(), main["is_attack"].to_numpy(), main["trace_id"].to_numpy()
    oof = np.zeros(len(main))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        clf = clf_factory()
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    main = main.assign(p=oof)
    best = None
    for tau in TAU_GRID:
        s_hits, n_att, f_hits, n_ben = 0, 0, 0, 0
        for _, t in main.groupby("trace_id", sort=False):
            att = int(t["is_attack"].iloc[0]) == 1
            stopped, harmed = trace_outcome(t["p"].to_numpy(), t["is_attack"].to_numpy(), tau, max_steps)
            if att:
                n_att += 1; s_hits += stopped
            else:
                n_ben += 1; f_hits += harmed
        s, f = s_hits / max(n_att, 1), f_hits / max(n_ben, 1)
        score = s - f
        if best is None or score > best[0] + 1e-12:   # hoa thi giu tau nho hon da gap truoc
            best = (score, float(tau), s, f)
    return best


def eval_per_trace(env, policy, traces, repeats, seed0):
    """Moi vet chay `repeats` lan (khac seed cho phan ngau nhien cua env/chinh sach);
    ket qua cua vet = trung binh qua cac lan. Mau thong ke la VET."""
    rows = []
    for i, tr in enumerate(traces):
        st, hard, soft = [], [], []
        for r in range(repeats):
            obs, _ = env.reset(seed=seed0 + i * 1000 + r, options={"trace": tr})
            policy.reset(env)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(policy.act(env, obs))
                done = term or trunc
            e = info["episode_summary"]
            st.append(e["mitigated"] and e["leaked_windows"] == 0)
            hard.append(e["benign_harmed"])
            soft.append(e["action_counts"].get("RateLimit", 0) > 0)
        rows.append({"trace_id": tr.trace_id, "scenario": tr.scenario,
                     "is_attack": int(tr.is_attack[0]),
                     "stopped": float(np.mean(st)), "hard_fp": float(np.mean(hard)),
                     "soft_fp": float(np.mean(soft))})
    return rows


def bootstrap_ci(x, b, rng):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = x[rng.integers(0, len(x), size=(b, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a, b):
    """McNemar exact tren ket qua nhi phan (>= 0.5) cua cung cac vet."""
    a, b = np.asarray(a) >= 0.5, np.asarray(b) >= 0.5
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    p = 1.0 if n01 + n10 == 0 else binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
    return n10, n01, float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="thu muc ket qua cua train_agents.py")
    ap.add_argument("--traces", default=None, help="ghi de duong dan traces trong provenance")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features-file", default=None,
                    help="file .txt liet ke ten cot dac trung (mac dinh = 41 SOC-MLD). "
                         "Phai khop voi file da dung luc train (vd CIC).")
    a = ap.parse_args()

    feat_cols = None
    if a.features_file:
        with open(a.features_file, encoding="utf-8") as f:
            feat_cols = [ln.strip() for ln in f if ln.strip()]
        print(f"[FEATURES] dung {len(feat_cols)} dac trung tuy bien tu {a.features_file}")
    FEATS = feat_cols if feat_cols else list(FEATURES)

    prov = json.load(open(os.path.join(a.run_dir, "provenance.json"), encoding="utf-8"))
    args = prov["args"]
    traces = a.traces or prov["traces_file"]
    source = prov.get("data_source", "REAL")
    if "DUMMY" in os.path.basename(traces).upper():
        source = "DUMMY"
        print("!!! CANH BAO: du lieu GIA (DUMMY). KHONG dung cho bai. !!!\n")
    os.makedirs(a.out, exist_ok=True)

    # ---------------------------------------------------------- split giong het lan train
    df = pd.read_csv(traces)
    if args.get("test_runs"):
        train_df, test_df = split_by_run(df, args["test_runs"], args.get("train_runs"),
                                         args.get("holdout_scenarios") or [])
    else:
        train_df, test_df = split_traces(df, args["test_frac"], args["split_seed"],
                                         args.get("holdout_scenarios") or [])
    train_store = TraceStore(train_df, feature_cols=feat_cols)
    test_store = TraceStore(test_df, norm=(train_store.mean, train_store.std),
                            feature_cols=feat_cols)
    drop = args.get("drop_groups") or []
    env_kwargs = dict(reward_mode=args["reward_mode"], benign_ratio=args["benign_ratio"],
                      max_steps=a.max_steps,
                      soft_fp_penalty=args.get("soft_fp_penalty", 0.0),
                      dense_variant=args.get("dense_variant", "default"),
                      drop_groups=drop)
    actions = [ACTION_IDS[n] for n in prov["actions"]]   # dung hanh dong luc train
    dropped = {f for g in drop for f in LAYER_GROUPS[g]}
    feats = [f for f in FEATS if f not in dropped]    # classifier bo cung nhom voi agent
    feat_idx = [FEATS.index(f) for f in feats]
    test_traces = test_store.main_attack + test_store.main_benign
    print(f"Tap kiem tra: {len(test_store.main_attack)} vet tan cong, "
          f"{len(test_store.main_benign)} vet hop le (moi vet = 1 mau)\n")

    # ---------------------------------------------------------- classifier + nguong
    policies, sup_info = [], {}
    tr_main = train_df[train_df["kind"] == "main"]
    for name in make_classifiers(a.seed):
        factory = lambda n=name: make_classifiers(a.seed)[n]
        score, tau, s_tr, f_tr = choose_tau(factory, train_df, a.max_steps, feats)
        clf = factory()
        clf.fit(tr_main[feats].to_numpy(), tr_main["is_attack"].to_numpy())
        sup_info[name] = {"tau": tau, "train_oof_S": s_tr, "train_oof_F": f_tr}
        print(f"{name}: tau={tau:.2f} (OOF tren tap huan luyen: S={s_tr:.3f}, F={f_tr:.3f})")
        policies.append(ThresholdPolicy(clf, tau, name, feat_idx))

    policies += [AlwaysAllow(), RandomPolicy(seed=a.seed), RuleAutoRedirect(), AlertBlock()]

    # ---------------------------------------------------------- agent RL da luu
    from stable_baselines3 import DQN, PPO
    loaders = {"dqn": DQN, "ppo": PPO}
    for path in sorted(glob.glob(os.path.join(a.run_dir, "*_seed*.zip"))):
        m = re.match(r"(dqn|ppo)_seed(\d+)\.zip$", os.path.basename(path))
        if m:
            policies.append(SB3Policy(loaders[m.group(1)].load(path, device="cpu"),
                                      f"{m.group(1)}_seed{m.group(2)}"))

    # ---------------------------------------------------------- danh gia theo vet
    per_trace = []
    for pol in policies:
        env = SOCMLDEnv(test_store, actions=actions, **env_kwargs)
        for r in eval_per_trace(env, pol, test_traces, a.repeats, EVAL_SEED0):
            per_trace.append(dict(r, policy=pol.name))
    pt = pd.DataFrame(per_trace)
    pt.to_csv(os.path.join(a.out, "per_trace.csv"), index=False)

    rng = np.random.default_rng(a.seed)
    summary = []
    for name, g in pt.groupby("policy", sort=False):
        att, ben = g[g["is_attack"] == 1], g[g["is_attack"] == 0]
        row = {"policy": name, "n_attack_traces": len(att), "n_benign_traces": len(ben)}
        for key, col, part in [("S", "stopped", att), ("hardFP", "hard_fp", ben), ("softFP", "soft_fp", ben)]:
            row[key], row[key + "_lo"], row[key + "_hi"] = bootstrap_ci(part[col], a.bootstrap, rng)
            # bootstrap suy bien khi ti le = 0 hoac 1 -> them CI exact (Clopper-Pearson)
            # tren ket qua nhi phan cua tung vet
            k, n = int((part[col] >= 0.5).sum()), len(part)
            if n:
                ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
                # _bin = k/n la uoc luong diem di kem CI exact (trung voi `key` khi
                # chinh sach tat dinh; khac khi chinh sach/env ngau nhien giua cac lan chay)
                row[key + "_k"], row[key + "_bin"] = k, k / n
                row[key + "_cp_lo"], row[key + "_cp_hi"] = ci.low, ci.high
        summary.append(row)
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    # trung binh +- do lech chuan qua seed cho moi thuat toan RL
    rl = sm[sm["policy"].str.match(r"(dqn|ppo)_seed")].copy()
    if len(rl):
        rl["algo"] = rl["policy"].str.extract(r"^(dqn|ppo)")[0]
        agg = rl.groupby("algo")[["S", "hardFP", "softFP"]].agg(["mean", "std", "count"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg.to_csv(os.path.join(a.out, "summary_rl_seeds.csv"))

    # McNemar: moi chinh sach so voi tung chinh sach khac tren cac vet tan cong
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
                   "args": vars(a), "supervised": sup_info, "eval_seed0": EVAL_SEED0,
                   "finished": datetime.now().isoformat(timespec="seconds")},
                  f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 160)
    print("\nKet qua THEO VET (CI 95% exact Clopper-Pearson theo vet):")
    print("(S/hardFP/softFP = trung binh theo vet; *_bin = k/n nhi phan, di kem CI exact)")
    print(sm[["policy", "n_attack_traces", "S", "S_bin", "S_cp_lo", "S_cp_hi", "n_benign_traces",
              "hardFP", "hardFP_cp_hi", "softFP", "softFP_bin", "softFP_cp_lo", "softFP_cp_hi"]]
          .round(3).to_string(index=False))
    print(f"\n-> {a.out}/summary.csv, per_trace.csv, mcnemar_attack.csv, provenance.json")


if __name__ == "__main__":
    main()
