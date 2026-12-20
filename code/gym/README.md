# SOC-MLD-Gym

Môi trường mô phỏng phòng thủ đa tầng theo chuẩn Gymnasium, dựng từ vết viễn trắc thật thu trên SOC range.

## Cấu trúc

```
gym/
├── soc_mld_gym/
│   ├── features.py   # 41 đặc trưng chia theo tầng, mã hành động
│   ├── traces.py     # đọc file traces CSV
│   └── env.py        # SOCMLDEnv
│   ├── policies.py   # chính sách so sánh: always_allow, random, rule_auto_redirect, alert_block
│   └── evaluate.py   # bộ đánh giá chung + khoảng tin cậy Wilson 95%
├── run_baselines.py  # chạy các chính sách so sánh, ghi CSV
├── tools/
│   └── make_dummy_traces.py   # sinh dữ liệu GIẢ, chỉ để kiểm thử code
└── tests/
    ├── test_env.py            # 8 kiểm thử môi trường
    └── test_eval.py           # 6 kiểm thử bộ đánh giá
```

## Chính sách so sánh

| Tên | Mô tả |
|---|---|
| `always_allow` | luôn cho qua |
| `random` | chọn ngẫu nhiên |
| `rule_auto_redirect` | xấp xỉ luật của dashboard hiện tại: phát hiện thì Redirect và giữ nguyên (bỏ luật brute force vì thiếu đường dẫn) |
| `alert_block` | có bất kỳ tín hiệu payload hay cảnh báo NIDS thì Block |

Các chính sách chỉ dùng đặc trưng cửa sổ hiện tại và trạng thái phòng thủ, không nhìn nhãn thật.

## Thước đo (giống file MDP mục 9)

- `stopped_before_leak`: tỉ lệ episode tấn công bị chặn trước khi chạm web thật
- `eventually_mitigated`: tỉ lệ episode tấn công cuối cùng bị chặn
- `false_positive`: tỉ lệ nguồn hợp lệ bị chặn hoặc redirect nhầm
- `mean_time_to_mitigate`: số bước trung bình tới khi chặn
- `honeypot_capture`: tỉ lệ tấn công bị đưa vào honeypot và có tương tác
- `share_<hành động>`: tỉ lệ dùng mỗi hành động
- `fallback_trace_rate`: tỉ lệ episode phải mượn vết của kịch bản khác (càng thấp càng tốt)

Tất cả tỉ lệ có khoảng tin cậy 95% (cột `_lo`, `_hi`). Mọi chính sách chạy trên cùng một chuỗi episode.

## Chạy chính sách so sánh

```bash
python3 run_baselines.py --traces traces.csv --episodes 2000 --out results/baselines.csv
```

## Cài đặt và kiểm thử trên Ubuntu

```bash
python3 -m pip install gymnasium pandas numpy
cd ~/SOC-MLD_work/gym
python3 tests/test_env.py
```

```bash
python3 tests/test_eval.py
```

Kết quả mong đợi: `Tat ca 8 kiem thu deu dat` và `Tat ca 6 kiem thu danh gia deu dat`.

## Định dạng file traces (đầu vào)

Mỗi dòng là một cửa sổ 10 giây.

| Cột | Ý nghĩa |
|---|---|
| `trace_id` | mã vết (một nguồn trong một khoảng thời gian) |
| `kind` | `main` (dùng khi Allow), `honeypot` (khi Redirect), `ratelimit` (khi RateLimit) |
| `scenario` | tên kịch bản, ví dụ `SQLI_ATTEMPT`, `NORMAL` |
| `is_attack` | 1 = nguồn tấn công, 0 = hợp lệ |
| `step` | thứ tự cửa sổ trong vết |
| 41 cột đặc trưng | đúng tên trong `features.py` |
| `hp_interaction` | (vết honeypot) 1 nếu honeypot ghi nhận tương tác |
| `reached_web_ratio` | (vết ratelimit) tỉ lệ request vẫn tới web thật |

Cửa sổ UNLABELED không được đưa vào file traces.

## Sử dụng

```python
from soc_mld_gym import SOCMLDEnv
env = SOCMLDEnv("traces.csv", reward_mode="dense")   # hoặc "sparse"
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(env.action_names())
```

Hành động nào chưa có vết dữ liệu (không có `honeypot` hoặc `ratelimit`) sẽ tự bị tắt.

## Huấn luyện agent RL (DQN, PPO)

Cần venv có PyTorch CPU và Stable-Baselines3 (`source ~/rl-venv/bin/activate`).

```bash
python train_agents.py --traces traces.csv --algos dqn ppo --seeds 0 1 2 --timesteps 100000 --out results/run1
```

Quy trình bên trong:
1. Chia vết thành tập huấn luyện và tập kiểm tra theo `trace_id`, không chồng nhau (`--test-frac`, mặc định 0,3).
2. Chuẩn hóa đặc trưng bằng thống kê **tập huấn luyện**.
3. Đánh giá 4 chính sách so sánh trên tập kiểm tra.
4. Huấn luyện mỗi thuật toán với mỗi seed, đánh giá trên tập kiểm tra, cùng chuỗi episode với chính sách so sánh.
5. Ghi kết quả.

Tùy chọn `--holdout-scenarios TEN1 TEN2`: các kịch bản này chỉ nằm ở tập kiểm tra, để đo khả năng khái quát sang tấn công chưa từng thấy.

Kết quả trong thư mục `--out`:

| File | Nội dung |
|---|---|
| `results_per_run.csv` | từng chính sách, từng seed |
| `results_summary.csv` | trung bình, độ lệch chuẩn qua các seed |
| `provenance.json` | mã băm SHA-256 file dữ liệu, phiên bản thư viện, tham số, thời gian chạy |
| `dqn_seedX.zip`, `ppo_seedX.zip` | model đã huấn luyện |

Siêu tham số đang dùng mặc định của Stable-Baselines3, chưa tinh chỉnh. Nếu tinh chỉnh, phải dùng một tập kiểm định riêng, không dùng tập kiểm tra.

## Lưu ý

- Dữ liệu từ `make_dummy_traces.py` là số ngẫu nhiên. **Không dùng cho kết quả nào trong bài.**
- Các giá trị phần thưởng trong `DEFAULT_DENSE` là đề xuất, cần chốt trước khi chạy thí nghiệm chính thức.
