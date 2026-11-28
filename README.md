<div align="center">

# Định giá bất động sản Việt Nam

**Ước lượng giá rao bán từ đặc điểm bất động sản và nội dung tin đăng**

Đồ án Máy học CS114 · Nhóm 8

[![Dataset: vietnam-real-estates](docs/badges/dataset.svg)](https://huggingface.co/datasets/tinixai/vietnam-real-estates)
[![NLP: TF-IDF và PhoBERT](docs/badges/nlp.svg)](methods/multimodal/src/features/)
[![Stacking: Ridge và CatBoost](docs/badges/stacking.svg)](methods/vietprice/stack/train.py)
[![Prediction intervals: conformal](docs/badges/intervals.svg)](methods/multimodal/src/eval/conformal.py)

**[Mở web demo định giá bất động sản](https://ff96-42-116-6-46.ngrok-free.app/)**

[Đề cương](docs/De_cuong_do_an_dinh_gia_bat_dong_san_Viet_Nam.docx) · [Đa phương thức](methods/multimodal/) · [VietPrice](methods/vietprice/) · [Kết quả](#benchmark) · [Ví dụ dự đoán](#example) · [Chạy lại](#setup)

</div>

## Bài toán

Một căn nhà 50 m² ở Cầu Giấy có thể được rao với giá bao nhiêu? Nhóm dùng diện tích, vị trí, loại bất động sản và phần mô tả để ước lượng **giá rao bán** cùng khoảng dự đoán có độ phủ mục tiêu 90%. Các số tiền trong văn bản được che trước khi huấn luyện để mô hình phải suy ra giá từ những thông tin còn lại.

Nhóm đánh giá hai tình huống: dự đoán cho tin đăng ở tháng tiếp theo (**A**) và dự đoán tại quận/huyện chưa xuất hiện trong tập huấn luyện (**B**). Ở ngưỡng sai số ±20%, VietPrice-Stack đạt kết quả cao nhất trong các mô hình thử ở A. Tại các địa bàn mới của B, VietPrice-Ensemble đạt tỷ lệ cao nhất.

![Tỷ lệ tin có sai số tối đa 20%. Ở A, Stack đạt 59,9%. Ở B, Ensemble đạt 35,7%.](docs/figures/benchmark-ab.png)

## Phương pháp

| Hướng phát triển | Cách ước lượng giá |
|---|---|
| **Định giá đa phương thức** | So sánh trung vị theo nhóm, mô hình bảng và mô hình kết hợp văn bản với dữ liệu bảng. Văn bản được biểu diễn bằng TF-IDF/SVD hoặc PhoBERT. Trong họ M0–M5, mô hình dự đoán điểm được chọn theo sai số validation của từng kịch bản. [Mã nguồn và demo Streamlit](methods/multimodal/) |
| **VietPrice** | Ensemble thử học tổng giá, đơn giá/m² và phần dư so với giá tham chiếu. Stack dùng Ridge dự đoán ngoài fold rồi cho CatBoost học phần sai số còn lại. Hybrid bổ sung mô hình văn bản và chọn một bộ trọng số chung trên validation A và B. [Mã nguồn và lệnh dự đoán JSON](methods/vietprice/) |

Hai hướng dùng chung bước chuẩn hóa dữ liệu và các hàm đánh giá. Streamlit của phương pháp đa phương thức còn hiển thị tin tương tự và đánh dấu giá rao nằm ngoài khoảng dự đoán.

## Dữ liệu và cách chia tập

Từ **3.500.744 tin đăng** trong giai đoạn 06/2025–03/2026, nhóm lấy ngẫu nhiên 20% số dòng của mỗi shard, thu được 700.144 tin thô và 593.601 tin sạch. Trong mỗi kịch bản, hai phương pháp được chấm trên cùng ID tin đăng và cùng nhãn. [Dữ liệu nguồn](https://huggingface.co/datasets/tinixai/vietnam-real-estates) · [Cấu hình chia tập](configs/base.yaml) · [Định danh lượt chạy](benchmarks/provenance.json)

| Kịch bản | Huấn luyện · 100.000 tin | Chọn mô hình · 25.000 tin | Hiệu chỉnh khoảng · 25.000 tin | Kiểm tra · 25.000 tin |
|---|---|---|---|---|
| A · Theo thời gian | 06–10/2025 | 11–12/2025 | 01–02/2026 | 03/2026 |
| B · Theo địa bàn | Nhóm quận/huyện huấn luyện | Nhóm địa bàn riêng | Nhóm địa bàn riêng | Quận/huyện chưa gặp |

Bên trong tập huấn luyện, VietPrice-Stack tạo 5 fold theo thời gian ở A và 5 fold theo nhóm quận/huyện ở B. Với phương pháp đa phương thức, **M4** (TF-IDF/SVD + CatBoost) có MAE_log validation thấp nhất ở A và **M0** (trung vị theo nhóm) có sai số thấp nhất ở B. **M4** được chọn để tạo khoảng dự đoán ở cả hai kịch bản. [Xếp hạng trên validation](benchmarks/repo_validation.csv)

<a id="benchmark"></a>

## Kết quả

**MAE_log** là sai số tuyệt đối trung bình trên log tự nhiên của giá. **MdAPE** là trung vị sai số phần trăm tuyệt đối. Hai cột cuối cho biết tỷ lệ tin có dự đoán nằm trong ngưỡng sai số tương ứng so với giá rao.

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

Trên tập test tháng 03/2026, Stack giảm **12,15% MAE_log** so với M4 và tăng tỷ lệ dự đoán trong ±20% thêm **6,572 điểm phần trăm**. Trên tập quận/huyện mới, Stack giảm **19,88% MAE_log** so với M0, nhưng mức tăng trong ngưỡng ±20% chỉ là **0,516 điểm phần trăm**. Ensemble cho MAE_log thấp nhất ở kịch bản này. [Toàn bộ chỉ số và khoảng tin cậy bootstrap theo quận/huyện](benchmarks/benchmark.csv) · [Thí nghiệm đặc trưng và mục tiêu học](benchmarks/earlier_variants.csv)

### Độ phủ của khoảng dự đoán

Với mục tiêu 90%, khoảng của M4 chứa giá rao của **89,49%** số tin test ở A và **85,39%** ở B. Độ phủ của Stack tương ứng là **90,22%** và **87,10%**. Tại các địa bàn mới, Ensemble đạt **90,72%** với khoảng rộng hơn Stack. [Độ phủ, độ rộng và interval score](benchmarks/interval_benchmark.csv)

<a id="example"></a>

## Dự đoán trên cùng một tin đăng

Căn nhà minh họa ở Cầu Giấy, Hà Nội có diện tích **50 m²**, **4 tầng** và **3 phòng ngủ**. Bảng dưới ghi kết quả khi đưa cùng tệp JSON qua hai checkpoint của kịch bản A. [Tin đăng minh họa](examples/listing.json)

| Phương pháp · mô hình | Giá rao ước lượng | Khoảng dự đoán |
|---|---:|---:|
| Đa phương thức · M4 | 9,52 tỷ đồng | 5,02–16,80 tỷ đồng |
| VietPrice · Stack | 10,01 tỷ đồng | 6,11–15,36 tỷ đồng |

<a id="setup"></a>

## Chạy lại

Chạy từ thư mục gốc của repo với cấu trúc `CS114/env/`, `CS114/runs/` và `CS114/CS114-Nhom-8/`. Khi dùng server, các đường dẫn này trỏ tới ổ dự án được gắn vào máy chạy. [Phiên bản thư viện đã kiểm thử](requirements-tested.txt)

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
