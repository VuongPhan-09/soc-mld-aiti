# socfeat: Định nghĩa 41 đặc trưng theo bước 10 giây (nhân quả)

> Anonymized artifact for double-blind review.

## 1. Vì sao không dùng thẳng extractor V1

Extractor 41 đặc trưng V1 (`Dataset/V1/code/extract_features.py`, md5 `7544bb41...`) được viết để **tạo dataset** (mỗi dòng một request hoặc một cảnh báo). Khi đọc code, có ba nhóm đặc trưng dùng thông tin **sau** thời điểm của dòng. Đây là các dữ kiện đọc từ code:

| Nhóm | V1 tính thế nào (dòng code) | Hệ quả khi agent chạy thật |
|---|---|---|
| NIDS (8) | cửa sổ `[ts−60, ts+60]`: `bisect_right(ts + w)` (dòng 260–272) | dùng cảnh báo/flow tới **60 s sau** |
| Session (5) | tổng của cả cửa sổ cố định 30 s chứa dòng (dòng 822–834) | dùng request tới **30 s sau** |
| L3/L4 flow (7) | flow **gần nhất** theo cả hai chiều thời gian (dòng 755–762); chỉ có ở dòng từ cảnh báo Suricata | nhìn trước; dòng nginx luôn **= 0** |
| L7 thời gian (10) | các request **trước** request hiện tại | đúng, không nhìn trước |
| L7 payload (11) | từng request | đúng |

Điều này **không phải lỗi** đối với mục đích tạo dataset của V1. Nhưng agent chạy thật trên range, tại thời điểm t, **không thể có** thông tin sau t. Nếu train bằng đặc trưng nhìn trước rồi triển khai với đặc trưng nhân quả, khoảng cách sim-to-real sẽ bị lẫn với sai khác do phần mềm.

## 2. Nguyên tắc của socfeat

1. **Một module duy nhất** cho cả offline (tạo traces) và online (dashboard). Kiểm thử 4 chứng minh: nạp dần như dashboard và đọc lại toàn bộ log cho kết quả **giống hệt**.
2. **Nhân quả:** đặc trưng tại t chỉ dùng sự kiện có thời điểm **< t**. Bảo đảm bằng cấu trúc: sự kiện ≥ t chưa được nạp vào bộ nhớ tính toán. Kiểm thử 3 cắt bỏ mọi sự kiện từ t trở đi, đặc trưng không đổi. Đã thử cài lỗi nạp sự kiện tương lai thì kiểm thử 3 báo sai.
3. **Giữ định nghĩa V1:** cùng tên và thứ tự 41 cột (trùng SOC-MLD-Gym), **cùng regex payload** (chép nguyên từ V1).
4. **Bước 10 giây, ranh giới là số giây chẵn.** nginx ghi thời điểm đến giây, nên request ghi `15:18:45` xảy ra trong `[45, 46)`. Với t là số giây nguyên, điều kiện `< t` đúng với thời điểm thật.

## 3. Định nghĩa từng nhóm tại thời điểm t (một IP)

Ký hiệu: `[a, b)` là khoảng thời gian, gồm a, không gồm b.

### L3/L4 flow (7): flow của IP **kết thúc** trong `[t−10, t)`

Suricata chỉ ghi bản ghi flow khi kết nối kết thúc, nên dùng thời điểm `flow.end`, không dùng thời điểm bắt đầu.

| Đặc trưng | socfeat | V1 |
|---|---|---|
| `f_flow_duration` | thời lượng lớn nhất | thời lượng của flow gần nhất |
| `f_flow_pkts_total` | tổng gói (hai chiều) | của flow gần nhất |
| `f_flow_bytes_total` | tổng byte (hai chiều) | của flow gần nhất |
| `f_tcp_syn/ack/fin/rst` | **số flow** có cờ đó | 0/1 của flow gần nhất |

### L7 payload (11): request trong `[t−10, t)`

Các cờ 0/1 (`f_has_*`, `f_is_scanner_ua`): **có ít nhất một** request mang dấu hiệu. `f_query_len`, `f_path_depth`: **lớn nhất**. V1 tính trên từng request; ở đây gộp theo bước.

### L7 thời gian (10)

Giống V1, nhưng cửa sổ **kết thúc tại t**: số request trong `[t−1, t)`, `[t−10, t)`, `[t−60, t)`; tốc độ = số request / độ dài cửa sổ; tỉ lệ lỗi (mã ≥ 400), số đường dẫn khác nhau và số 404 trong 10 s; số 404 trong 60 s.

### NIDS (8): cảnh báo và flow kết thúc trong `[t−60, t)`

Giống V1 nhưng **chỉ nhìn về quá khứ**. `f_flow_syn_ratio` = tỉ lệ flow không có gói trả về.

**Hiệu năng với flood (2026-10-22):** dữ liệu thật có 7,14 triệu cảnh báo. socfeat đếm `f_suricata_alerts_60s` bằng chỉ số bisect nên **luôn là số thật** (đã kiểm: 3 triệu cảnh báo → đếm đúng, 0,22 ms/bước). `f_suricata_high_sev_60s` và `f_suricata_unique_sigs` tính trên mẫu 4000 cảnh báo **gần nhất** (`CAP_DETAIL`) để chặn thời gian — giống V1 (V1 dùng 2000 đầu cửa sổ). Với flood, mọi cảnh báo cùng severity/signature nên mẫu vẫn đại diện.

### Session (5): phiên **tính đến t**

Phiên là chuỗi request liên tiếp của một IP; nghỉ ≥ 30 s thì bắt đầu phiên mới. Nếu request cuối cách t ≥ 30 s thì không có phiên, cả 5 đặc trưng = 0.

| Đặc trưng | Định nghĩa |
|---|---|
| `f_session_req_count` | số request từ đầu phiên đến trước t |
| `f_session_duration` | request cuối − request đầu |
| `f_session_unique_paths` | số đường dẫn khác nhau |
| `f_session_error_count` | số request mã ≥ 400 |
| `f_session_req_rate` | số request / thời lượng (= số request nếu thời lượng = 0, như V1) |

V1 dùng cửa sổ cố định 30 s. socfeat dùng **khoảng nghỉ 30 s**, vì cửa sổ cố định tính đến t sẽ tự đặt về 0 mỗi 30 s một cách giả tạo.

## 4. Giới hạn đã biết

- **`f_is_scanner_ua` luôn bằng 0 trên range hiện tại.** Định dạng log nginx máy chủ (`log_format soc`) **không ghi User-Agent**, nên không có dữ liệu để phát hiện công cụ quét. Muốn dùng đặc trưng này phải thêm `"$http_referer" "$http_user_agent"` vào cuối `log_format soc` (regex của V1, bản 35 cột và socfeat đều đã đọc được phần này). **Đã quyết định thêm (2026-10-22)**, xem `soc-phase1-rl/THAY_DOI.md` mục 4.7. Dữ liệu thu trước thay đổi này vẫn có `f_is_scanner_ua = 0`.
- **Sự kiện đến muộn** khi chạy online (log ghi chậm hơn thời điểm sự kiện) vẫn được nạp và được đếm trong `StepFeaturizer.late`. Khi đọc lại offline thì không có sự kiện muộn. Số sự kiện muộn trong thí nghiệm bước 4 phải được báo cáo.
- Chạy offline với `--start`: chỉ nạp sự kiện từ `start − 600 s`. Một phiên bắt đầu trước mốc đó sẽ bị đếm thiếu ở các bước đầu. Nên chọn `--start` sớm hơn đợt thu ít nhất vài phút.
- Hiệu năng (đo trên Windows): 400.000 sự kiện trong 1 giờ → 5,2 s.
- Ranh giới nhãn chính xác ±1 s (log nginx chính xác đến giây). Xử lý bằng cách nghỉ 10 s giữa các đợt tấn công (`label-log/README.md`).
