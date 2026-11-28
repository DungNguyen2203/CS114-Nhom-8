# 🏘️ Định giá bất động sản Việt Nam

**CS114 · Máy học · Nhóm 8**

Từ diện tích, vị trí và nội dung một tin đăng, có thể ước lượng giá rao bán sát đến đâu? Nhóm triển khai **hai phương pháp** và thử cả hai trong hai tình huống thực tế: định giá tin đăng ở tháng tiếp theo và định giá tại quận/huyện chưa gặp khi huấn luyện. Mỗi phương pháp trả về giá ước lượng bằng VND cùng khoảng dự đoán có độ phủ mục tiêu 90%. [Đề cương đồ án](docs/De_cuong_do_an_dinh_gia_bat_dong_san_Viet_Nam.docx)

[🧩 Định giá đa phương thức](methods/multimodal/) · [🌿 VietPrice](methods/vietprice/) · [📊 Bảng kết quả](#benchmark) · [🏠 Ví dụ dự đoán](#example) · [🚀 Cách chạy](#setup)

![Tỷ lệ dự đoán trong ±20% giá rao trên hai tập test. M4 và Stack đạt 53,3% và 59,9% ở A. M0 và Ensemble đạt 32,5% và 35,7% ở B.](docs/figures/benchmark-ab.png)

## 🧭 Hai hướng phát triển của nhóm

| | 🧩 Định giá đa phương thức | 🌿 VietPrice |
|---|---|---|
| **Ý tưởng** | Kết hợp thông tin có cấu trúc với nội dung tin đăng. So sánh các cách biểu diễn văn bản bằng TF-IDF/SVD và PhoBERT, sau đó chọn mô hình theo validation. | Học đơn giá/m² hoặc phần dư so với mức giá tham chiếu. Phối hợp mô hình bảng và văn bản để khai thác đặc trưng địa bàn, loại nhà và diện tích. |
| **Mô hình** | Họ M0–M5 gồm trung vị theo nhóm, Ridge và CatBoost với các tập đặc trưng khác nhau. M6 fine-tune là tùy chọn. | Ba biến thể **Ensemble**, **Stack** và **Hybrid**. Stack dùng dự đoán ngoài fold của Ridge để CatBoost học phần dư. Hybrid chọn một bộ trọng số chung trên validation A và B. |
| **Đầu ra** | Giá, khoảng conformal, các tin tương tự và cờ kiểm tra khi giá rao nằm ngoài khoảng. Có demo Streamlit. | Giá và hai cận dự đoán bằng VND. Có lệnh suy luận từ JSON cho từng biến thể và từng kịch bản. |
| **Mã và hướng dẫn** | [Mở phương pháp đa phương thức →](methods/multimodal/) | [Mở phương pháp VietPrice →](methods/vietprice/) |

Hai thư mục dưới `methods/` chứa phần triển khai của từng hướng. VietPrice dùng chung bộ chuẩn hóa dữ liệu và các hàm đánh giá với phương pháp đa phương thức. Cấu hình, ví dụ đầu vào và kết quả benchmark nằm ở cấp dự án để có thể đối chiếu trực tiếp.

<a id="benchmark"></a>

## 📊 Benchmark trên cùng tin đăng

Bộ dữ liệu gồm **3.500.744 tin** từ 06/2025 đến 03/2026. Lượt benchmark lấy mẫu 20% từ mỗi shard, thu được 700.144 tin thô và 593.601 tin sạch. Trong mỗi kịch bản, hai phương pháp dùng cùng manifest và đối chiếu dự đoán theo cùng ID và nhãn giá rao. [Dữ liệu nguồn](https://huggingface.co/datasets/tinixai/vietnam-real-estates) · [Cấu hình chia tập](configs/base.yaml) · [Định danh lượt chạy](benchmarks/provenance.json)

| Kịch bản | Train · 100.000 tin | Validation · 25.000 tin | Calibration · 25.000 tin | Test · 25.000 tin |
|---|---|---|---|---|
| 📅 **A · Theo thời gian** | 06–10/2025 | 11–12/2025 | 01–02/2026 | 03/2026 |
| 📍 **B · Theo địa bàn** | Nhóm quận/huyện train | Nhóm địa bàn riêng | Nhóm địa bàn riêng | Quận/huyện chưa gặp |

Với phương pháp đa phương thức, **M4** (TF-IDF/SVD + CatBoost) có MAE_log validation thấp nhất ở A. **M0** (trung vị theo nhóm) đạt thấp nhất ở B. M4 cung cấp khoảng dự đoán ở cả hai kịch bản. Với VietPrice-Stack, 5 fold trên tập train được chia theo thứ tự thời gian ở A và theo nhóm quận/huyện ở B. [Xếp hạng validation](benchmarks/repo_validation.csv)

| Kịch bản | Phương pháp · mô hình | MAE_log ↓ | MdAPE ↓ | Trong ±10% ↑ | Trong ±20% ↑ |
|---|---|---:|---:|---:|---:|
| A | Đa phương thức · M4 | 0,257104 | 18,52% | 28,604% | 53,332% |
| A | VietPrice · Ensemble | 0,267267 | 19,03% | 27,384% | 52,144% |
| A | VietPrice · Stack | **0,225855** | **15,98%** | 32,576% | **59,904%** |
| A | VietPrice · Hybrid | 0,226052 | 16,07% | **32,680%** | 59,664% |
| B | Đa phương thức · M0 | 0,508461 | 33,02% | 15,924% | 32,464% |
| B | Đa phương thức · M4 (mô hình tạo khoảng) | 0,682368 | 49,76% | 9,156% | 19,208% |
| B | VietPrice · Ensemble | **0,386031** | **28,41%** | **17,432%** | **35,652%** |
| B | VietPrice · Stack | 0,407381 | 29,80% | 16,228% | 32,980% |
| B | VietPrice · Hybrid | 0,423616 | 31,38% | 14,960% | 30,744% |

**Cách đọc.** MAE_log là sai số tuyệt đối trung bình trên log tự nhiên của giá. MdAPE là trung vị sai số phần trăm tuyệt đối. Cột ±20% đếm tỷ lệ tin được định giá lệch tối đa 20% so với giá rao. Ở A, Stack có MAE_log thấp hơn M4 **12,15%** và đưa thêm **6,572 điểm phần trăm** số tin vào ngưỡng ±20%. Ở B, MAE_log của Stack thấp hơn M0 **19,88%**, còn Ensemble có kết quả tốt nhất trong bảng. [Chỉ số đầy đủ và khoảng tin cậy bootstrap theo quận/huyện](benchmarks/benchmark.csv)

**Độ phủ.** Khoảng dự đoán của M4 chứa giá rao thực tế của **89,49%** số tin test ở A và **85,39%** ở B. Độ phủ của Stack tương ứng là **90,22%** và **87,10%**. Ở B, Ensemble đạt **90,72%** với khoảng rộng hơn Stack. [Độ rộng, độ phủ và interval score](benchmarks/interval_benchmark.csv) · [Thí nghiệm đặc trưng và mục tiêu học](benchmarks/earlier_variants.csv)

<a id="example"></a>

## 🏠 Một tin đăng, hai kết quả

Cùng một tin minh họa ở **Cầu Giấy, Hà Nội** với diện tích **50 m²**, **4 tầng**, **3 phòng ngủ**. Bảng dưới là kết quả chạy trực tiếp qua hai checkpoint của kịch bản A, làm tròn theo tỷ đồng. [Xem JSON đầu vào](examples/listing.json)

| Phương pháp · mô hình | Giá rao ước lượng | Khoảng dự đoán |
|---|---:|---:|
| Đa phương thức · M4 | **9,52 tỷ** | 5,02–16,80 tỷ |
| VietPrice · Stack | **10,01 tỷ** | 6,11–15,36 tỷ |

<a id="setup"></a>

## 🚀 Chạy trên ổ dự án

Từ thư mục gốc của repo, kích hoạt môi trường dùng chung. Ví dụ dưới dùng cấu trúc `CS114/env/`, `CS114/runs/` và `CS114/CS114-Nhom-8/`. Trên server, các đường dẫn này trỏ tới ổ dự án được gắn vào máy chạy. [Các phiên bản thư viện đã kiểm thử](requirements-tested.txt)

```bash
export PROJECT="$(cd .. && pwd)"
export VIETPRICE_RUNS="$PROJECT/runs"
export XDG_CACHE_HOME="$PROJECT/.cache" HF_HOME="$PROJECT/.cache/huggingface"
export TMPDIR="$PROJECT/runs/tmp" PYTHONNOUSERSITE=1
export HOME="$PROJECT/runs/home" CUDA_CACHE_PATH="$PROJECT/.cache/cuda"
mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$CUDA_CACHE_PATH"

# Chỉ chạy khi tạo môi trường lần đầu
# python3.12 -m venv "$PROJECT/env"
# "$PROJECT/env/bin/python" -m pip install -e '.[dev]'

source "$PROJECT/env/bin/activate"
python -m pytest -q
```

| Muốn chạy | Bắt đầu ở đây |
|---|---|
| Chuẩn bị dữ liệu, huấn luyện M0–M5 và mở demo | [Hướng dẫn đa phương thức](methods/multimodal/README.md) |
| Huấn luyện Ensemble, Stack, Hybrid hoặc dự đoán từ JSON | [Hướng dẫn VietPrice](methods/vietprice/README.md) |
| Chạy lại benchmark của hai phương pháp trên cùng manifest | [Quy trình đối chiếu](methods/vietprice/README.md#replay) |
