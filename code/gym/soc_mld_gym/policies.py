"""Cac chinh sach so sanh (baseline) cho SOCMLDEnv.

Moi chinh sach chi duoc dung thong tin ma agent RL cung thay: dac trung
cua cua so hien tai (env.last_raw, chua chuan hoa) va trang thai phong thu.
Khong chinh sach nao duoc nhin nhan that (is_attack).
"""
import numpy as np

from .features import FEATURES, ALLOW, REDIRECT, BLOCK

IDX = {f: i for i, f in enumerate(FEATURES)}


def _f(x, name):
    return float(x[IDX[name]])


class Policy:
    name = "base"

    def reset(self, env):
        pass

    def act(self, env, obs):
        raise NotImplementedError

    @staticmethod
    def _idx(env, action):
        return env.actions.index(action)


class AlwaysAllow(Policy):
    name = "always_allow"

    def act(self, env, obs):
        return self._idx(env, ALLOW)


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, env, obs):
        return int(self.rng.integers(env.action_space.n))


class RuleAutoRedirect(Policy):
    """Xap xi luat cua SOC dashboard hien tai (AUTO_REDIRECT).

    Dashboard phat hien theo luat rồi Redirect sang honeypot va giu nguyen
    trang thai do. O day luat duoc ap tren dac trung cua cua so 10 giay, nen
    chi la XAP XI: luat brute force cua dashboard can duong dan (login/admin)
    ma bo 41 dac trung khong co, nen bi bo qua.
    """
    name = "rule_auto_redirect"

    @staticmethod
    def detect(x):
        uniq = _f(x, "f_unique_paths_10s")
        rate = _f(x, "f_req_rate_10s")
        return (_f(x, "f_has_sqli") > 0 or _f(x, "f_has_xss") > 0
                or _f(x, "f_has_traversal") > 0
                or uniq > 8
                or (rate > 10 and uniq <= 3)
                or (_f(x, "f_404_count_10s") > 0 and rate > 3)
                or _f(x, "f_suricata_alerts_60s") > 0)

    def act(self, env, obs):
        if env.status in (REDIRECT, BLOCK):
            return self._idx(env, env.status)
        if self.detect(env.last_raw):
            return self._idx(env, REDIRECT if REDIRECT in env.actions else BLOCK)
        return self._idx(env, ALLOW)


class AlertBlock(Policy):
    """Chan ngay khi co bat ky tin hieu de doa nao (payload hoac canh bao NIDS)."""
    name = "alert_block"
    SIGNALS = ["f_has_sqli", "f_has_xss", "f_has_lfi", "f_has_cmd", "f_has_ssrf",
               "f_has_traversal", "f_is_scanner_ua", "f_suricata_alerts_60s"]

    def act(self, env, obs):
        x = env.last_raw
        if any(_f(x, s) > 0 for s in self.SIGNALS):
            return self._idx(env, BLOCK)
        return self._idx(env, ALLOW)


class SB3Policy(Policy):
    """Boc agent Stable-Baselines3 de danh gia bang cung bo danh gia voi baseline.
    Agent chi nhan observation (dac trung da chuan hoa + trang thai), giong baseline."""

    def __init__(self, model, name):
        self.model = model
        self.name = name

    def act(self, env, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


BASELINES = {p.name: p for p in (AlwaysAllow, RandomPolicy, RuleAutoRedirect, AlertBlock)}
