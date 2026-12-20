# socfeat: 41 đặc trưng theo IP, mỗi 10 giây, không nhìn trước

Một module dùng chung cho **offline** (log đã thu → traces → huấn luyện) và **online** (dashboard gọi mỗi 10 s → agent). Chỉ dùng thư viện chuẩn của Python. Định nghĩa chi tiết và so sánh với extractor V1: [DINH_NGHIA.md](DINH_NGHIA.md).

## Offline

```bash
python3 socfeat.py --access-log /var/log/nginx/access.log --eve /var/log/suricata/eve.json --out steps.csv
```

| Tham số | Ý nghĩa |
|---|---|
| `--start`, `--end` | Khoảng thời gian (epoch); mặc định từ sự kiện đầu đến sự kiện cuối |
| `--ips` | Chỉ tính cho các IP này (cách nhau dấu phẩy) |

Kết quả: mỗi dòng là một cặp (IP, bước), gồm cột `t` (epoch, cuối bước), `ip` và 41 đặc trưng.

## Online (dùng trong dashboard, bước 4.1)

```python
from socfeat import StepFeaturizer
fz = StepFeaturizer()
fz.add_nginx_line(line)        # mỗi dòng mới của access.log
fz.add_eve_line(line)          # mỗi dòng mới của eve.json
feats = fz.snapshot(t)         # t = số giây chẵn, mỗi 10 s -> {ip: 41 đặc trưng}
```

## Kiểm thử (không cần range)

```bash
python3 tests/test_socfeat.py
```

10 kiểm thử. Hai kiểm thử quan trọng nhất:
- **Nhân quả:** bỏ mọi sự kiện từ t trở đi, đặc trưng tại các bước ≤ t không đổi.
- **Online = offline:** nạp dần xen kẽ `snapshot` (như dashboard) cho kết quả giống hệt khi đọc lại toàn bộ log.

Nếu có thư mục `../gym` thì kiểm thử còn đối chiếu tên và thứ tự 41 cột với SOC-MLD-Gym.
