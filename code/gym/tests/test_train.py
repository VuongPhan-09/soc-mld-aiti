#!/usr/bin/env python3
"""Kiem thu chia du lieu va quy trinh huan luyen (du lieu GIA, so buoc rat nho).

Dung (tu thu muc gym/):
  python3 tests/test_train.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from soc_mld_gym import TraceStore  # noqa: E402
from soc_mld_gym.split import split_traces  # noqa: E402
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


def main():
    df = mk.make(200, np.random.default_rng(2), main_only=False)

    # 1. Khong chong trace_id, moi phia du loai vet
    tr, te = split_traces(df, test_frac=0.3, seed=0)
    assert not set(tr.trace_id) & set(te.trace_id)
    assert len(tr) + len(te) == len(df)
    for kind in ("main", "honeypot", "ratelimit"):
        assert (tr.kind == kind).any() and (te.kind == kind).any(), kind
    ok("chia train/test khong chong vet, moi phia du 3 loai vet")

    # 2. Kich ban giu lai chi nam o tap kiem tra
    tr, te = split_traces(df, test_frac=0.3, seed=0, holdout_scenarios=["SCENARIO_C"])
    assert not ((tr.kind == "main") & (tr.scenario == "SCENARIO_C")).any()
    assert ((te.kind == "main") & (te.scenario == "SCENARIO_C")).any()
    ok("kich ban holdout khong xuat hien trong tap huan luyen")

    # 3. Chuan hoa tap kiem tra dung thong ke tap huan luyen
    s_tr = TraceStore(tr)
    s_te = TraceStore(te, norm=(s_tr.mean, s_tr.std))
    assert np.allclose(s_te.mean, s_tr.mean) and np.allclose(s_te.std, s_tr.std)
    assert not np.allclose(TraceStore(te).mean, s_tr.mean)
    ok("tap kiem tra chuan hoa bang thong ke tap huan luyen")

    # 4. Chay thu toan bo quy trinh huan luyen
    with tempfile.TemporaryDirectory() as d:
        traces = os.path.join(d, "DUMMY_traces.csv")
        df.to_csv(traces, index=False)
        out = os.path.join(d, "out")
        cmd = [sys.executable, os.path.join(ROOT, "train_agents.py"), "--traces", traces,
               "--algos", "dqn", "ppo", "--seeds", "0", "1", "--timesteps", "500",
               "--eval-episodes", "40", "--out", out]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        per = pd.read_csv(os.path.join(out, "results_per_run.csv"))
        assert len(per) == 4 + 2 * 2, len(per)  # 4 baseline + 2 thuat toan x 2 seed
        assert set(per.data_source) == {"DUMMY"}
        prov = json.load(open(os.path.join(out, "provenance.json"), encoding="utf-8"))
        from train_agents import sha256  # noqa: E402
        assert prov["traces_sha256"] == sha256(traces) and prov["data_source"] == "DUMMY"
        for f in ("dqn_seed0.zip", "dqn_seed1.zip", "ppo_seed0.zip", "ppo_seed1.zip",
                  "results_summary.csv"):
            assert os.path.exists(os.path.join(out, f)), f
    ok("quy trinh huan luyen chay het: 8 ket qua, model, provenance co ma bam du lieu")

    print(f"\nTat ca {passed} kiem thu huan luyen deu dat (du lieu GIA, chi kiem tra code).")


if __name__ == "__main__":
    main()
