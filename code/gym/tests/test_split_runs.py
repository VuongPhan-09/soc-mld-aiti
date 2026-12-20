#!/usr/bin/env python3
"""Kiem thu chia tap theo dot thu (split_by_run) va train_agents.py --test-runs (du lieu GIA).

Dung (tu thu muc gym/):
  python3 tests/test_split_runs.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from soc_mld_gym.split import split_by_run  # noqa: E402
import make_dummy_traces as mk  # noqa: E402

passed = 0


def ok(msg):
    global passed
    passed += 1
    print(f"  [OK] {msg}")


df = mk.make(60, np.random.default_rng(0), main_only=False)
# Vet MAIN chia theo dot (run2/run3/run4); vet PHONG THU dung chung -> run_id="defense"
main_ids = df[df["kind"] == "main"]["trace_id"].drop_duplicates().tolist()
run_of = {t: f"run{2 + i % 3}" for i, t in enumerate(main_ids)}
df.insert(0, "run_id", df.apply(
    lambda r: run_of[r["trace_id"]] if r["kind"] == "main" else "defense", axis=1))
defense_ids = set(df[df["kind"] != "main"]["trace_id"])


def main_ids_of(d):
    return set(d[d["kind"] == "main"]["trace_id"])


tr, te = split_by_run(df, ["run4"])
# vet main: chia dung theo dot, khong ro ri
assert set(tr[tr["kind"] == "main"]["run_id"]) == {"run2", "run3"}
assert set(te[te["kind"] == "main"]["run_id"]) == {"run4"}
assert not main_ids_of(tr) & main_ids_of(te)
# vet phong thu: co mat o CA HAI phia (kho noi dung chung)
assert defense_ids <= set(tr["trace_id"]) and defense_ids <= set(te["trace_id"])
ok("test=run4, train=run2+run3 (vet main); vet phong thu dung chung ca 2 phia")

tr, te = split_by_run(df, ["run4"], ["run2"])
assert set(tr[tr["kind"] == "main"]["run_id"]) == {"run2"}
assert defense_ids <= set(te["trace_id"])
ok("chi dinh train_runs = run2 (vet main); phong thu van co o test")

sc = df[(df["kind"] == "main") & (df["is_attack"] == 1)]["scenario"].iloc[0]
tr, te = split_by_run(df, ["run4"], holdout_scenarios=[sc])
assert not ((tr["kind"] == "main") & (tr["scenario"] == sc)).any()
assert ((te["kind"] == "main") & (te["scenario"] == sc)).any()
ok("holdout: kich ban bi go khoi train nhung van con trong test")

for bad, kw in [(["run9"], {}), (["run4"], {"train_runs": ["run4"]})]:
    try:
        split_by_run(df, bad, **kw)
        raise AssertionError("phai bao loi")
    except ValueError:
        pass
try:
    split_by_run(df.drop(columns="run_id"), ["run4"])
    raise AssertionError("phai bao loi")
except ValueError:
    pass
ok("bao loi: dot khong ton tai, dot o ca 2 phia, thieu cot run_id")

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "DUMMY_runs.csv")
    df.to_csv(path, index=False)
    out = os.path.join(d, "res")
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "train_agents.py"), "--traces", path,
                        "--algos", "ppo", "--seeds", "0", "--timesteps", "512", "--eval-episodes", "10",
                        "--reward-mode", "sparse", "--test-runs", "run4", "--out", out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    prov = json.load(open(os.path.join(out, "provenance.json"), encoding="utf-8"))
    assert prov["args"]["test_runs"] == ["run4"]
    # test_store = vet main cua run4 + toan bo vet phong thu dung chung
    n_test_main = len(set(df[(df["run_id"] == "run4") & (df["kind"] == "main")]["trace_id"]))
    n_defense = len(set(df[df["kind"] != "main"]["trace_id"]))
    assert prov["n_traces_test"] == n_test_main + n_defense, (prov["n_traces_test"], n_test_main, n_defense)
ok("train_agents.py --test-runs run4: test = vet main run4 + phong thu dung chung")

print(f"\n{passed} kiem thu dat")
