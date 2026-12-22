"""Doc va quan ly cac vet (trace) vien trac that dung cho mo phong.

Dinh dang file traces CSV: moi dong la mot cua so 10 giay.

  trace_id      : ma vet (mot nguon trong mot khoang thoi gian)
  kind          : "main"      - vet goc, dung khi agent Allow
                  "honeypot"  - vet ghi khi nguon bi Redirect sang honeypot
                  "ratelimit" - vet ghi khi bat RateLimit cho nguon
  scenario      : ten kich ban (vd SQLI_ATTEMPT, NORMAL)
  is_attack     : 1 neu cua so thuoc nguon tan cong, 0 neu hop le
  step          : thu tu cua so trong vet (0, 1, 2, ...)
  <41 dac trung>: theo soc_mld_gym.features.FEATURES
  hp_interaction   (tuy chon, vet honeypot): 1 neu honeypot ghi nhan tuong tac
  reached_web_ratio(tuy chon, vet ratelimit): ti le request van toi web that

Nguyen tac: cua so UNLABELED khong duoc dua vao file traces.
Hanh dong nao khong co vet tuong ung (honeypot / ratelimit) thi bi tat
trong moi truong, thay vi tu dat gia dinh ve hieu ung cua no.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from .features import FEATURES

REQUIRED = ["trace_id", "kind", "scenario", "is_attack", "step"] + FEATURES
KINDS = ("main", "honeypot", "ratelimit")


class Trace:
    __slots__ = ("trace_id", "kind", "scenario", "is_attack", "X", "hp", "leak")

    def __init__(self, df, feature_cols=FEATURES):
        df = df.sort_values("step")
        self.trace_id = df["trace_id"].iloc[0]
        self.kind = df["kind"].iloc[0]
        self.scenario = df["scenario"].iloc[0]
        self.is_attack = df["is_attack"].to_numpy(dtype=np.int8)
        self.X = df[feature_cols].to_numpy(dtype=np.float32)
        # Cot tuy chon chi bat buoc voi dung loai vet can no. Voi loai vet khac,
        # gia tri khong bao gio duoc doc nen dien mac dinh.
        self.hp = self._optional(df, "hp_interaction", "honeypot", 0, np.int8)
        self.leak = self._optional(df, "reached_web_ratio", "ratelimit", 1.0, np.float32)

    def _optional(self, df, col, required_kind, default, dtype):
        if self.kind == required_kind:
            if col not in df or df[col].isna().any():
                raise ValueError(f"Vet {self.trace_id} ({required_kind}) thieu gia tri cot '{col}'")
            return df[col].to_numpy(dtype=dtype)
        return np.full(len(df), default, dtype=dtype)

    def __len__(self):
        return len(self.X)


class TraceStore:
    def __init__(self, df: pd.DataFrame, norm=None, feature_cols=None):
        """norm: (mean, std) lay tu tap huan luyen. Bat buoc truyen vao khi tao
        store cho tap kiem tra, de khong ro ri thong ke cua tap kiem tra.
        feature_cols: danh sach cot dac trung (mac dinh = 41 cot FEATURES).
        Truyen list khac de dung dataset co bo dac trung rieng (vd CIC-IDS2017)."""
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(FEATURES)
        required = ["trace_id", "kind", "scenario", "is_attack", "step"] + self.feature_cols
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"File traces thieu cot: {missing}")
        bad = set(df["kind"]) - set(KINDS)
        if bad:
            raise ValueError(f"Gia tri kind khong hop le: {bad}")
        if df[self.feature_cols].isna().any().any():
            raise ValueError("Dac trung co gia tri NaN")

        self.by_kind = {k: [] for k in KINDS}
        self.by_kind_scenario = {k: defaultdict(list) for k in KINDS}
        for _, g in df.groupby(["kind", "trace_id"], sort=False):
            tr = Trace(g, self.feature_cols)
            self.by_kind[tr.kind].append(tr)
            self.by_kind_scenario[tr.kind][tr.scenario].append(tr)

        self.main_attack = [t for t in self.by_kind["main"] if t.is_attack[0] == 1]
        self.main_benign = [t for t in self.by_kind["main"] if t.is_attack[0] == 0]
        if not self.main_attack and not self.main_benign:
            raise ValueError("Khong co vet 'main' nao")

        if norm is not None:
            self.mean = np.asarray(norm[0], dtype=np.float32)
            self.std = np.asarray(norm[1], dtype=np.float32)
        else:
            X = np.concatenate([t.X for t in self.by_kind["main"]], axis=0)
            self.mean = X.mean(axis=0)
            self.std = X.std(axis=0)
            self.std[self.std < 1e-6] = 1.0
        self.trace_ids = {t.trace_id for k in KINDS for t in self.by_kind[k]}

    @classmethod
    def from_csv(cls, path):
        return cls(pd.read_csv(path))

    def has(self, kind):
        return len(self.by_kind[kind]) > 0

    def pick(self, kind, scenario, rng):
        """Lay mot vet cung kich ban; neu khong co thi lay ngau nhien cung loai.
        Tra ve (trace, dung_kich_ban: bool)."""
        same = self.by_kind_scenario[kind].get(scenario)
        if same:
            return same[rng.integers(len(same))], True
        pool = self.by_kind[kind]
        return pool[rng.integers(len(pool))], False

    def summary(self):
        lines = []
        for k in KINDS:
            trs = self.by_kind[k]
            n_win = sum(len(t) for t in trs)
            lines.append(f"  {k:<10} {len(trs):>5} vet, {n_win:>7} cua so")
        lines.append(f"  main tan cong: {len(self.main_attack)} vet | main hop le: {len(self.main_benign)} vet")
        return "\n".join(lines)
