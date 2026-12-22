#!/usr/bin/env python3
"""Viec B: CIC-IDS2017 (MachineLearningCVE, 78 flow features + Label) -> dinh dang traces cua ta.
PA2: moi flow = 1 trace 1-buoc (CIC khong co IP/timestamp de gom theo nguon).

Chay TREN VM. Vi du:
  python3 cic_to_traces.py --in ../data/CICIDS2017_all.csv \
    --out ../data/cic_traces.csv --feats-out cic_feats.txt \
    --cap-per-attack 20000 --benign-mult 1.0 --seed 0

Xu ly: strip ten cot, sanitize, dedupe cot trung ("Fwd Header Length" x2),
Inf->NaN->bo dong hong, subsample benign + cap moi lop tan cong, scenario=ten nhan.
Giu CA 78 feature (ke ca Destination Port) de so sanh voi van ban CIC; ghi chu port
co the la shortcut trong Limitations.
"""
import argparse, re
import numpy as np
import pandas as pd


def sanitize(names):
    out, seen = [], {}
    for n in names:
        s = re.sub(r"[^0-9a-zA-Z]+", "_", n.strip()).strip("_").lower() or "f"
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 1
        out.append(s)
    return out


def norm_label(lbl):
    # bo ky tu la (vd 'Web Attack \xef...'), gon ten lam scenario
    lbl = re.sub(r"[^0-9a-zA-Z ]+", " ", str(lbl)).strip()
    return re.sub(r"\s+", "_", lbl) or "UNK"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="../data/cic_traces.csv")
    ap.add_argument("--feats-out", default="cic_feats.txt")
    ap.add_argument("--cap-per-attack", type=int, default=20000)
    ap.add_argument("--benign-mult", type=float, default=1.0,
                    help="so benign = benign_mult * tong tan cong (sau cap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunksize", type=int, default=200000)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # doc header -> ten cot sach + ten feature
    hdr = pd.read_csv(a.inp, nrows=0)
    raw_cols = list(hdr.columns)
    clean = sanitize(raw_cols)
    # cot nhan: cot co ten sanitize == 'label'
    lab_pos = [i for i, c in enumerate(clean) if c == "label"]
    if not lab_pos:
        raise SystemExit(f"Khong tim thay cot Label. Cot: {clean}")
    lab_i = lab_pos[-1]
    feat_cols = [clean[i] for i in range(len(clean)) if i != lab_i]

    atk_parts, ben_parts = [], []   # gom attack (tat ca), benign (sample)
    # uoc luong ty le benign sau; tam giu tat ca attack + sample benign manh tay
    # (se cap/benign-mult sau). Sample benign prob de khong tran RAM.
    ben_keep_p = 0.30
    n_rows = 0
    for chunk in pd.read_csv(a.inp, chunksize=a.chunksize, low_memory=False):
        chunk.columns = clean
        n_rows += len(chunk)
        lab = chunk["label"].astype(str)
        is_ben = lab.str.upper().str.startswith("BENIGN")
        atk_parts.append(chunk[~is_ben])
        ben = chunk[is_ben]
        if len(ben):
            m = rng.random(len(ben)) < ben_keep_p
            ben_parts.append(ben[m])
    atk = pd.concat(atk_parts, ignore_index=True)
    ben = pd.concat(ben_parts, ignore_index=True)
    print(f"doc {n_rows} dong | attack={len(atk)} | benign(sampled {ben_keep_p})={len(ben)}")

    # don Inf/NaN tren feature
    def clean_feats(df):
        X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan)
        ok = X.notna().all(axis=1)
        df = df.loc[ok].copy()
        df[feat_cols] = X.loc[ok]
        return df
    atk = clean_feats(atk); ben = clean_feats(ben)
    print(f"sau don Inf/NaN: attack={len(atk)} | benign={len(ben)}")

    # cap moi lop tan cong
    atk["scn"] = atk["label"].map(norm_label)
    capped = []
    for scn, g in atk.groupby("scn"):
        if len(g) > a.cap_per_attack:
            g = g.sample(a.cap_per_attack, random_state=a.seed)
        capped.append(g)
    atk = pd.concat(capped, ignore_index=True)
    n_atk = len(atk)
    # benign = benign_mult * n_atk
    n_ben = min(len(ben), int(a.benign_mult * n_atk))
    ben = ben.sample(n_ben, random_state=a.seed).copy()
    ben["scn"] = "BENIGN"
    print(f"sau cap: attack={n_atk} (phan bo: {atk['scn'].value_counts().to_dict()})")
    print(f"benign giu={n_ben}")

    both = pd.concat([atk, ben], ignore_index=True)
    out = pd.DataFrame()
    out["trace_id"] = [f"cic_{i}" for i in range(len(both))]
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
