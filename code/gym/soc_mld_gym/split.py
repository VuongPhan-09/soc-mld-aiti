"""Chia vet thanh tap huan luyen va tap kiem tra, khong chong nhau.

- Chia theo trace_id: mot vet nam tron o MOT phia.
- Phan tang theo (kind, scenario) de moi phia deu co du loai vet.
- Tuy chon holdout_scenarios: cac kich ban nay CHI nam o tap kiem tra
  (kiem tra kha nang khai quat sang tan cong chua tung thay).
"""
import numpy as np
import pandas as pd


def split_traces(df: pd.DataFrame, test_frac=0.3, seed=0, holdout_scenarios=()):
    rng = np.random.default_rng(seed)
    holdout = set(holdout_scenarios)
    keys = df[["trace_id", "kind", "scenario"]].drop_duplicates("trace_id")
    test_ids = set()
    for (kind, scenario), g in keys.groupby(["kind", "scenario"]):
        ids = g["trace_id"].to_numpy()
        if scenario in holdout and kind == "main":
            test_ids.update(ids)
            continue
        ids = ids[rng.permutation(len(ids))]
        n_test = int(round(len(ids) * test_frac))
        if len(ids) >= 2:
            n_test = min(max(n_test, 1), len(ids) - 1)  # moi phia co it nhat 1 vet
        else:
            n_test = 0
        test_ids.update(ids[:n_test])
    is_test = df["trace_id"].isin(test_ids)
    train, test = df[~is_test].copy(), df[is_test].copy()
    assert not set(train["trace_id"]) & set(test["trace_id"])
    return train, test


def split_by_run(df: pd.DataFrame, test_runs, train_runs=None, holdout_scenarios=()):
    """Chia theo DOT THU (gop y cua thay 1.1): vet MAIN cua test_runs -> tap kiem tra,
    cua train_runs (mac dinh: moi dot MAIN con lai) -> tap huan luyen. Can cot run_id.
    holdout_scenarios: kich ban nay bi bo khoi tap huan luyen (chi con o tap kiem tra).

    Vet PHONG THU (honeypot/ratelimit) la kho noi vet dung chung ("measured defensive
    transitions") — chung dung de dung dong luc moi truong, KHONG phai mau danh gia, nen
    KHONG chia theo dot ma giu o CA HAI phia (neu khong, env phia test se thieu vet de noi
    Redirect/RateLimit). Chi split theo dot tren vet main; chi kiem ro ri tren vet main."""
    if "run_id" not in df.columns:
        raise ValueError("Traces khong co cot run_id (dung build_traces.py --run-id)")
    test_runs = set(test_runs)
    main = df[df["kind"] == "main"]
    defense = df[df["kind"] != "main"]
    runs = set(main["run_id"].astype(str))               # dot thu tinh theo vet main
    missing = test_runs - runs
    if missing:
        raise ValueError(f"Khong co dot thu (main): {sorted(missing)} (co: {sorted(runs)})")
    train_runs = set(train_runs) if train_runs else runs - test_runs
    if train_runs & test_runs:
        raise ValueError("Mot dot thu khong duoc nam ca o train lan test")
    rm = main["run_id"].astype(str)
    train_main, test_main = main[rm.isin(train_runs)].copy(), main[rm.isin(test_runs)].copy()
    held = set(holdout_scenarios)
    if held:
        train_main = train_main[~train_main["scenario"].isin(held)]
    # vet phong thu dung chung -> them vao ca hai phia
    train = pd.concat([train_main, defense], ignore_index=True)
    test = pd.concat([test_main, defense], ignore_index=True)
    # chi vet MAIN moi la mau; dam bao vet main khong ro ri giua train va test
    assert not set(train_main["trace_id"]) & set(test_main["trace_id"])
    return train, test
