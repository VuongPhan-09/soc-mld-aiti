#!/usr/bin/env python3
"""Viec B (dataset thu 3): UNSW-NB15 -> dinh dang traces cua ta.
PA2: moi flow = 1 trace 1-buoc (giong cic_to_traces.py; UNSW preprocessed khong co
IP/timestamp de gom theo nguon). Dung CA 2 file train-set + test-set, tu chia stratified.

UNSW-NB15 (45 cot): id, dur, proto, service, state, spkts..is_sm_ips_ports, attack_cat, label.
  - BO: id (chi so, tranh leak), proto/service/state (phan loai), attack_cat, label.
  - GIU: 39 feature SO. UNSW preprocessed KHONG co cot port -> tranh shortcut cua CIC.
  - benign = label==0 ; attack = label==1 ; scenario = attack_cat (cho LOCO), benign="BENIGN".

Chay TREN VM (cung cho cic_to_traces.py). Vi du:
  python3 unsw_to_traces.py \
    --in ../data/UNSW_NB15_training-set.csv ../data/UNSW_NB15_testing-set.csv \
    --out ../data/unsw_traces.csv --feats-out unsw_feats.txt \
    --cap-per-attack 20000 --benign-mult 1.0 --seed 0
"""
import argparse, re
import numpy as np
import pandas as pd

DROP = {"id", "proto", "service", "state", "attack_cat", "label"}


def sanitize(names):
    out, seen = [], {}
    for n in names:
        s = re.sub(r"[^0-9a-zA-Z]+", "_", str(n).strip()).strip("_").lower() or "f"
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 1
        out.append(s)
    return out


def norm_label(lbl):
    lbl = re.sub(r"[^0-9a-zA-Z ]+", " ", str(lbl)).strip()
    return re.sub(r"\s+", "_", lbl) or "UNK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="+", required=True,
                    help="mot hoac nhieu file CSV UNSW (train + test)")
    ap.add_argument("--out", default="../data/unsw_traces.csv")
    ap.add_argument("--feats-out", default="unsw_feats.txt")
    ap.add_argument("--cap-per-attack", type=int, default=20000)
    ap.add_argument("--benign-mult", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # doc + gop cac file, chuan hoa ten cot
    parts = []
    for fp in a.inp:
        df = pd.read_csv(fp, low_memory=False)
        df.columns = sanitize(df.columns)
        parts.append(df)
        print(f"doc {fp}: {len(df)} dong")
    df = pd.concat(parts, ignore_index=True)

    if "label" not in df.columns:
        raise SystemExit(f"Khong thay cot 'label'. Cot: {list(df.columns)}")
    feat_cols = [c for c in df.columns if c not in DROP]
    print(f"{len(feat_cols)} feature so (bo {sorted(DROP & set(df.columns))})")

    lab = pd.to_numeric(df["label"], errors="coerce")
    is_atk = lab == 1
    atk = df[is_atk].copy()
    ben = df[~is_atk].copy()
    print(f"attack={len(atk)} | benign={len(ben)}")

    # don Inf/NaN tren feature (UNSW: ct_ftp_cmd co the co ' ' -> coerce)
    def clean_feats(d):
        X = d[feat_cols].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        ok = X.notna().all(axis=1)
        d = d.loc[ok].copy()
        d[feat_cols] = X.loc[ok]
        return d
    atk = clean_feats(atk); ben = clean_feats(ben)
    print(f"sau don Inf/NaN: attack={len(atk)} | benign={len(ben)}")

    # scenario = attack_cat (neu co), cap moi lop tan cong
    if "attack_cat" in df.columns:
        atk["scn"] = atk["attack_cat"].map(norm_label)
    else:
        atk["scn"] = "ATTACK"
    capped = []
    for scn, g in atk.groupby("scn"):
        if len(g) > a.cap_per_attack:
            g = g.sample(a.cap_per_attack, random_state=a.seed)
        capped.append(g)
    atk = pd.concat(capped, ignore_index=True)
    n_atk = len(atk)

    n_ben = min(len(ben), int(a.benign_mult * n_atk))
    ben = ben.sample(n_ben, random_state=a.seed).copy()
    ben["scn"] = "BENIGN"
    print(f"sau cap: attack={n_atk} (phan bo: {atk['scn'].value_counts().to_dict()})")
    print(f"benign giu={n_ben}")

    both = pd.concat([atk, ben], ignore_index=True)
    out = pd.DataFrame()
    out["trace_id"] = [f"unsw_{i}" for i in range(len(both))]
    out["kind"] = "main"
    out["scenario"] = both["scn"].values
    out["is_attack"] = (both["scn"] != "BENIGN").astype(int).values
    out["step"] = 0
    for c in feat_cols:
        out[c] = both[c].astype(np.float32).values

    out.to_csv(a.out, index=False)
    with open(a.feats_out, "w") as f:
        f.write("\n".join(feat_cols) + "\n")
    print(f"\n-> {a.out} ({len(out)} trace, {len(feat_cols)} feature)")
    print(f"-> {a.feats_out}")
    print(f"is_attack: {out['is_attack'].value_counts().to_dict()}")
    print("Scenario (cho LOCO):", sorted(out['scenario'].unique()))


if __name__ == "__main__":
    main()
