"""SOCMLDEnv: moi truong mo phong phong thu da tang, dung tu vet vien trac that.

- Moi episode la vong doi mot nguon traffic (toi da max_steps cua so 10 giay).
- Observation = 41 dac trung (chuan hoa) + one-hot trang thai phong thu (4).
- Hanh dong: Allow / RateLimit (L7) / Redirect (L7) / Block (L3/L4).
  Hanh dong khong co vet du lieu tuong ung se bi tat (khong tu gia dinh hieu ung).
- Next-state lay tu vet that:
    Allow     -> cua so ke tiep cua vet goc
    RateLimit -> vet ghi khi bat RateLimit (cung kich ban neu co)
    Redirect  -> vet ghi trong honeypot (cung kich ban neu co)
    Block     -> khong con traffic, episode ket thuc
- Nguon HOP LE bi RateLimit/Redirect (benign_defence="own", mac dinh tu V4): tiep tuc phat lai
  chinh vet main cua nguon do (nguoi dung hop le khong doi hanh vi khi bi throttle). Voi RateLimit,
  so request vuot limit_req (2 r/s, burst 4, nhu cau hinh nginx cua range) duoc tinh la 429 va cong
  vao f_error_ratio_10s, f_session_error_count. benign_defence="fallback" = hanh vi cu (V3):
  dung vet phong thu cua mot kich ban tan cong.
"""
import gymnasium as gym
import numpy as np

from .features import (ALLOW, RATELIMIT, REDIRECT, BLOCK, ACTION_NAMES,
                       ACTION_LAYER, N_STATUS, FEATURES, LAYER_GROUPS)
from .traces import TraceStore

# Phan thuong day (phuong an A trong file MDP). Gia tri la DE XUAT, can chot.
DEFAULT_DENSE = {
    "attack_mitigated": 10.0,      # chuyen sang Block/Redirect dung nguon tan cong
    "honeypot_bonus": 5.0,         # Redirect va honeypot ghi nhan tuong tac
    "attack_allowed": -8.0,        # de tan cong vao web that trong mot buoc
    "benign_allowed": 1.0,         # cho nguon hop le di qua
    "benign_ratelimited": -2.0,    # RateLimit nguon hop le
    "false_mitigation": -10.0,     # Block/Redirect nham nguon hop le (buoc dau tien)
    "benign_still_mitigated": -2.0,  # nguon hop le van bi Redirect o cac buoc sau
}

# nginx cua range: limit_req_zone ... rate=2r/s; limit_req ... burst=4 nodelay (soc-phase1-rl)
RL_RATE, RL_BURST, STEP_SECONDS = 2.0, 4.0, 10.0
_I_CNT10 = FEATURES.index("f_req_count_10s")
_I_ERR10 = FEATURES.index("f_error_ratio_10s")
_I_SESS_ERR = FEATURES.index("f_session_error_count")


class SOCMLDEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, traces, reward_mode="dense", actions=None, max_steps=12,
                 benign_ratio=0.5, dense_rewards=None, seed=None,
                 soft_fp_penalty=0.0, dense_variant="default", pbrs_scale=1.0,
                 gamma=0.99, drop_groups=(), hard_fp_penalty=1.0, benign_defence="own"):
        """Tuy chon them (mac dinh = hanh vi cu):
        soft_fp_penalty (lambda): sparse — nguon hop le bi RateLimit nhan 1 - lambda thay vi 1.
        dense_variant: 'default' | 'once' (bonus honeypot chi 1 lan/episode) |
                       'pbrs' (sparse + potential-based shaping, Ng et al. 1999).
        drop_groups: ten nhom dac trung (LAYER_GROUPS) bi xoa khoi observation (ablation).
        hard_fp_penalty (h): sparse — nguon hop le bi Block/Redirect nhan -h thay vi -1
                         (gop y V2 muc 2.2: quet ti le phat cung/mem, giu h > lambda).
        """
        super().__init__()
        self.store = traces if isinstance(traces, TraceStore) else TraceStore.from_csv(traces)
        if reward_mode not in ("dense", "sparse"):
            raise ValueError("reward_mode phai la 'dense' hoac 'sparse'")
        if dense_variant not in ("default", "once", "pbrs"):
            raise ValueError("dense_variant phai la 'default', 'once' hoac 'pbrs'")
        # "own_noerr": nhu "own" nhung KHONG them 429 (kiem tra do nhay cua mo hinh limit_req)
        if benign_defence not in ("own", "own_noerr", "fallback"):
            raise ValueError("benign_defence phai la 'own', 'own_noerr' hoac 'fallback'")
        self.benign_defence = benign_defence
        self.reward_mode = reward_mode
        self.max_steps = int(max_steps)
        self.benign_ratio = float(benign_ratio)
        self.R = dict(DEFAULT_DENSE, **(dense_rewards or {}))
        self.soft_fp_penalty = float(soft_fp_penalty)
        self.hard_fp_penalty = float(hard_fp_penalty)
        self.dense_variant = dense_variant
        self.pbrs_scale = float(pbrs_scale)
        self.gamma = float(gamma)
        unknown = set(drop_groups) - set(LAYER_GROUPS)
        if unknown:
            raise ValueError(f"Nhom dac trung khong ton tai: {sorted(unknown)}")
        self.drop_groups = tuple(drop_groups)
        self._drop_idx = np.array([FEATURES.index(f) for g in self.drop_groups
                                   for f in LAYER_GROUPS[g]], dtype=int)

        available = {ALLOW: True, BLOCK: True,
                     REDIRECT: self.store.has("honeypot"),
                     RATELIMIT: self.store.has("ratelimit")}
        if actions is None:
            actions = [a for a in (ALLOW, RATELIMIT, REDIRECT, BLOCK) if available[a]]
        for a in actions:
            if not available[a]:
                raise ValueError(f"Hanh dong {ACTION_NAMES[a]} chua co vet du lieu tuong ung")
        self.actions = list(actions)

        self.action_space = gym.spaces.Discrete(len(self.actions))
        # Dac trung da chuan hoa va cat trong [-10, 10]; one-hot trong [0, 1]
        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0,
            shape=(len(self.store.feature_cols) + N_STATUS,), dtype=np.float32)
        self._init_seed = seed

    # ---------------------------------------------------------------- helpers
    def _obs(self, x):
        z = np.clip((x - self.store.mean) / self.store.std, -10.0, 10.0).astype(np.float32)
        z[self._drop_idx] = 0.0   # ablation: nhom bi bo = gia tri trung binh tap train
        onehot = np.zeros(N_STATUS, dtype=np.float32)
        onehot[self.status] = 1.0
        return np.concatenate([z, onehot])

    def _current_window(self):
        return self.stream.X[self.s_idx]

    def _current_is_attack(self):
        if self.stream_kind == "main":
            return int(self.stream.is_attack[self.s_idx])
        return self.episode_is_attack

    def _enter(self, kind):
        tr, same = self.store.pick(kind, self.main.scenario, self.np_random)
        self.stream, self.stream_kind, self.s_idx = tr, kind, 0
        self.fallback_used = self.fallback_used or (not same)

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        if seed is None and self._init_seed is not None:
            seed, self._init_seed = self._init_seed, None
        super().reset(seed=seed)
        s = self.store
        if options and options.get("trace") is not None:
            # danh gia theo vet: chi dinh dung vet main can chay (moi vet = 1 mau)
            self.main = options["trace"]
        else:
            use_benign = (s.main_benign and
                          (not s.main_attack or self.np_random.random() < self.benign_ratio))
            pool = s.main_benign if use_benign else s.main_attack
            self.main = pool[self.np_random.integers(len(pool))]
        self.episode_is_attack = int(self.main.is_attack[0])
        self.stream, self.stream_kind, self.s_idx = self.main, "main", 0
        self.main_idx = 0
        self.status = ALLOW
        self.t = 0
        self.fallback_used = False
        self.leaked_windows = 0
        self.ever_mitigated = False
        self.benign_harmed = False
        self.benign_ratelimited = False
        self.hp_bonus_given = False
        self.first_mitigation_step = None
        self.honeypot_interaction = False
        self.benign_req = 0.0          # request cua nguon hop le trong cac buoc bi RateLimit
        self.benign_throttled = 0.0    # trong do bi 429 (vuot limit_req)
        self.cum_throttled = 0.0       # 429 tich luy -> f_session_error_count
        self.action_counts = {ACTION_NAMES[a]: 0 for a in self.actions}
        self.last_raw = self._current_window().copy()
        return self._obs(self.last_raw), self._info(None, 0.0, False)

    def step(self, action_index):
        a = self.actions[int(action_index)]
        label = self._current_is_attack()
        prev_status = self.status
        newly = a in (REDIRECT, BLOCK) and prev_status not in (REDIRECT, BLOCK)
        phi_prev = self._phi()

        # -------- chuyen trang thai (next-state lay tu vet that)
        terminated = False
        hp, leak = 0, 0.0
        self.status = a
        own = (self.benign_defence in ("own", "own_noerr") and not self.episode_is_attack
               and a in (REDIRECT, RATELIMIT))
        if a == BLOCK:
            terminated = True
            next_x = np.zeros(len(self.store.feature_cols), dtype=np.float32)
        else:
            if a == ALLOW or own:
                self.main_idx += 1
                self.stream, self.stream_kind, self.s_idx = self.main, "main", self.main_idx
            elif a == REDIRECT:
                if self.stream_kind != "honeypot":
                    self._enter("honeypot")
                else:
                    self.s_idx += 1
            elif a == RATELIMIT:
                if self.stream_kind != "ratelimit":
                    self._enter("ratelimit")
                else:
                    self.s_idx += 1
            if self.s_idx >= len(self.stream):
                terminated = True  # het vet du lieu
                next_x = np.zeros(len(self.store.feature_cols), dtype=np.float32)
            else:
                next_x = self._current_window()
                if own:
                    next_x = self._own_benign_window(
                        next_x, throttled=(a == RATELIMIT and self.benign_defence == "own"))
                elif a == REDIRECT:
                    hp = int(self.stream.hp[self.s_idx])
                elif a == RATELIMIT:
                    leak = float(self.stream.leak[self.s_idx])
                if (not own and self.cum_throttled > 0 and self.stream_kind == "main"
                        and not self.episode_is_attack):
                    next_x = next_x.copy()
                    next_x[_I_SESS_ERR] += self.cum_throttled   # 429 da nhan van nam trong phien

        # -------- ghi nhan ket qua de tinh thuong va thong ke
        if label == 1:
            if a == ALLOW:
                self.leaked_windows += 1
            elif a == RATELIMIT:
                self.leaked_windows += leak
            else:
                self.ever_mitigated = True
                if self.first_mitigation_step is None:
                    self.first_mitigation_step = self.t
        elif a in (REDIRECT, BLOCK):
            self.benign_harmed = True
        elif a == RATELIMIT:
            self.benign_ratelimited = True   # soft false positive
        if hp:
            self.honeypot_interaction = True
        self.action_counts[ACTION_NAMES[a]] += 1
        self.last_raw = next_x.copy()

        self.t += 1
        truncated = (not terminated) and self.t >= self.max_steps
        done = terminated or truncated

        if self.reward_mode == "dense" and self.dense_variant == "pbrs":
            # sparse + F = gamma*Phi(s') - Phi(s), Phi(trang thai cuoi) = 0
            # -> tong F co chiet khau = -Phi(s0) = 0: giu nguyen chinh sach toi uu (Ng 1999)
            phi_next = 0.0 if done else self._phi()
            reward = ((self._sparse_reward() if done else 0.0)
                      + self.gamma * phi_next - phi_prev)
        elif self.reward_mode == "dense":
            reward = self._dense_reward(a, label, newly, hp, leak)
        else:
            reward = self._sparse_reward() if done else 0.0

        return self._obs(next_x), float(reward), terminated, truncated, self._info(a, reward, done)

    def _own_benign_window(self, x, throttled):
        """Cua so ke tiep cua chinh vet hop le; neu bi RateLimit thi them 429 theo limit_req."""
        x = x.copy()
        if throttled:
            n = float(x[_I_CNT10])
            thr = max(0.0, n - (RL_RATE * STEP_SECONDS + RL_BURST))
            if n > 0:
                x[_I_ERR10] = min(1.0, (float(x[_I_ERR10]) * n + thr) / n)
            self.benign_req += n
            self.benign_throttled += thr
            self.cum_throttled += thr
        x[_I_SESS_ERR] += self.cum_throttled
        return x

    # ---------------------------------------------------------------- rewards
    def _dense_reward(self, a, label, newly, hp, leak):
        R = self.R
        if label == 1:
            if a == ALLOW:
                return R["attack_allowed"]
            if a == RATELIMIT:
                return R["attack_allowed"] * leak
            r = R["attack_mitigated"] if newly else 0.0
            if a == REDIRECT and hp and not (self.dense_variant == "once" and self.hp_bonus_given):
                r += R["honeypot_bonus"]
                self.hp_bonus_given = True
            return r
        if a == ALLOW:
            return R["benign_allowed"]
        if a == RATELIMIT:
            return R["benign_ratelimited"]
        return R["false_mitigation"] if newly else R["benign_still_mitigated"]

    def _sparse_reward(self):
        if self.episode_is_attack:
            return 1.0 if (self.ever_mitigated and self.leaked_windows == 0) else -1.0
        if self.benign_harmed:
            return -self.hard_fp_penalty
        return 1.0 - self.soft_fp_penalty if self.benign_ratelimited else 1.0

    def _phi(self):
        """Ham the cho PBRS: am theo so cua so da lot + chan nham (cung + mem)."""
        return -self.pbrs_scale * (self.leaked_windows + float(self.benign_harmed)
                                   + self.soft_fp_penalty * float(self.benign_ratelimited))

    # ---------------------------------------------------------------- info
    def _info(self, a, reward, done):
        info = {
            "is_attack": self.episode_is_attack,
            "scenario": self.main.scenario,
            "status": ACTION_NAMES[self.status],
            "t": self.t,
        }
        if a is not None:
            info.update(action=ACTION_NAMES[a], layer=ACTION_LAYER[a])
        if done:
            info["episode_summary"] = {
                "is_attack": self.episode_is_attack,
                "scenario": self.main.scenario,
                "mitigated": self.ever_mitigated,
                "leaked_windows": self.leaked_windows,
                "benign_harmed": self.benign_harmed,
                "benign_ratelimited": self.benign_ratelimited,
                "used_other_scenario_trace": self.fallback_used,
                "benign_req_ratelimited": self.benign_req,
                "benign_req_throttled": self.benign_throttled,
                "steps": self.t,
                "first_mitigation_step": self.first_mitigation_step,
                "honeypot_interaction": self.honeypot_interaction,
                "action_counts": dict(self.action_counts),
            }
        return info

    def action_names(self):
        return [ACTION_NAMES[a] for a in self.actions]
