#!/usr/bin/env python3
"""threshold_sweep.py -- quet TOAN BO nguong classifier de dung frontier
detection (S) vs false-block (F) tren TAP KIEM TRA, chong cac diem RL len,
va rut quy tac trien khai (deployment rule).

Tai dung dung split / feature / logic cua supervised_baseline.py, nen diem
tren frontier tai nguong classifier da chon TRUNG voi hang classifier trong
bang chinh -> tu nhat quan, khong lech so.

Dung:
  python3 threshold_sweep.py --run-dir <thu muc train_agents> \
      --sup-dir <thu muc output supervised_baseline (co summary.csv)> \
      --out ../data/sweep_indist
  (them --traces / --features-file neu can, giong supervised_baseline.py)
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

from soc_mld_gym.features import FEATURES, LAYER_GROUPS
from soc_mld_gym.split import split_traces, split_by_run
from supervised_baseline import trace_outcome, make_classifiers


def frontier(clf, test_main, feats, taus, max_steps):
    """Voi moi nguong tau: tinh S tren vet tan cong, F tren vet hop le,
    dung dung ham trace_outcome ma supervised_baseline/env dung."""
    groups = []
    for _, t in test_main.groupby("trace_id", sort=False):
        p = clf.predict_proba(t[feats].to_numpy())[:, 1]
        y = t["is_attack"].to_numpy()
        att = int(t["is_attack"].iloc[0]) == 1
        groups.append((att, p, y))
    rows = []
    for tau in taus:
        s_hits = n_att = f_hits = n_ben = 0
        for att, p, y in groups:
            stopped, harmed = trace_outcome(p, y, float(tau), max_steps)
            if att:
                n_att += 1; s_hits += stopped
            else:
                n_ben += 1; f_hits += harmed
        rows.append({"tau": float(tau), "S": s_hits / max(n_att, 1),
                     "F": f_hits / max(n_ben, 1), "n_att": n_att, "n_ben": n_ben})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sup-dir", required=True,
                    help="thu muc output supervised_baseline (co summary.csv)")
    ap.add_argument("--traces", default=None)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features-file", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    feat_cols = None
    if a.features_file:
        with open(a.features_file, encoding="utf-8") as f:
            feat_cols = [ln.strip() for ln in f if ln.strip()]
        print(f"[FEATURES] dung {len(feat_cols)} dac trung tu {a.features_file}")
    FEATS = feat_cols if feat_cols else list(FEATURES)

    prov = json.load(open(os.path.join(a.run_dir, "provenance.json"), encoding="utf-8"))
    args = prov["args"]
    traces = a.traces or prov["traces_file"]
    df = pd.read_csv(traces)
    if args.get("test_runs"):
        train_df, test_df = split_by_run(df, args["test_runs"], args.get("train_runs"),
                                         args.get("holdout_scenarios") or [])
    else:
        train_df, test_df = split_traces(df, args["test_frac"], args["split_seed"],
                                         args.get("holdout_scenarios") or [])
    drop = args.get("drop_groups") or []
    dropped = {f for g in drop for f in LAYER_GROUPS[g]}
    feats = [f for f in FEATS if f not in dropped]

    tr_main = train_df[train_df["kind"] == "main"]
    test_main = test_df[test_df["kind"] == "main"].sort_values(["trace_id", "step"])
    print(f"Tap kiem tra: {test_main['trace_id'].nunique()} vet "
          f"({(test_main.groupby('trace_id')['is_attack'].first() == 1).sum()} tan cong)")

    taus = np.round(np.arange(0.02, 1.00, 0.02), 2)
    fronts = {}
    for name in make_classifiers(a.seed):
        clf = make_classifiers(a.seed)[name]
        clf.fit(tr_main[feats].to_numpy(), tr_main["is_attack"].to_numpy())
        fr = frontier(clf, test_main, feats, taus, a.max_steps)
        fr.to_csv(os.path.join(a.out, f"frontier_{name}.csv"), index=False)
        fronts[name] = fr
        print(f"[{name}] {len(fr)} diem | S {fr.S.min():.3f}-{fr.S.max():.3f} "
              f"| F {fr.F.min():.3f}-{fr.F.max():.3f}")

    # Diem RL tu summary.csv da co (khong tinh lai RL)
    sm = pd.read_csv(os.path.join(a.sup_dir, "summary.csv"))
    rl = sm[sm["policy"].str.match(r"(dqn|ppo)_seed")][["policy", "S", "hardFP"]].copy()
    rl.to_csv(os.path.join(a.out, "rl_points.csv"), index=False)

    # Kiem tra thong tri: voi moi seed RL, classifier dat F <= F_rl co S >= S_rl khong?
    print("\n=== DOMINANCE CHECK (classifier tai cung/thap hon muc false-block cua moi seed RL) ===")
    out_rows = []
    for name, fr in fronts.items():
        for _, r in rl.iterrows():
            cand = fr[fr["F"] <= r["hardFP"] + 1e-9]
            if len(cand):
                best = cand.loc[cand["S"].idxmax()]
                clf_S, clf_F, clf_tau = best["S"], best["F"], best["tau"]
            else:
                clf_S = clf_F = clf_tau = float("nan")
            out_rows.append({"clf": name, "rl": r["policy"], "rl_S": r["S"], "rl_F": r["hardFP"],
                             "clf_S_at_budget": clf_S, "clf_F": clf_F, "clf_tau": clf_tau,
                             "clf_dominates": bool(clf_S >= r["S"])})
    dom = pd.DataFrame(out_rows)
    dom.to_csv(os.path.join(a.out, "dominance.csv"), index=False)
    print(dom.round(3).to_string(index=False))
    n_ok = int(dom["clf_dominates"].sum())
    print(f"\nclassifier thong tri {n_ok}/{len(dom)} truong hop (S >= S_rl tai F <= F_rl)")
    print(f"-> {a.out}/frontier_sup_rf.csv, frontier_sup_hgb.csv, rl_points.csv, dominance.csv")


if __name__ == "__main__":
    main()
