# VietPrice · Định giá bất động sản Việt Nam

Đồ án Máy học CS114 của Nhóm 8 dự đoán **giá rao bán** từ thông tin căn nhà, vị trí và nội dung tin đăng. Với mỗi tin, hệ thống ước lượng giá bằng VND và khoảng dự đoán có độ phủ mục tiêu 90%. Demo Streamlit đối chiếu giá người đăng đưa ra với khoảng này để đánh dấu các tin cần xem xét. Nhãn huấn luyện là giá rao bán tại thời điểm đăng tin. [Đề cương đồ án](docs/De_cuong_do_an_dinh_gia_bat_dong_san_Viet_Nam.docx)

**VietPrice-Stack** giảm sai số MAE_log so với mô hình thắng của pipeline gốc ở cả hai phép thử. Với tin đăng ở tháng tiếp theo, sai số giảm **12,15%**. Với quận/huyện chưa gặp, sai số giảm **19,88%**. Ensemble trung gian đạt kết quả tốt nhất trên riêng phép thử quận/huyện.

[Benchmark](#benchmark) · [Chạy pipeline gốc](#chạy-pipeline-gốc) · [Dự đoán thử](#dự-đoán-thử) · [Tái lập thí nghiệm](extensions/vietprice/README.md)

## Phương pháp

| Hệ thống | Cách dự đoán |
|---|---|
| [Pipeline gốc](src/pipelines/) | So sánh trung vị giá theo nhóm (M0), CatBoost trên dữ liệu bảng, TF-IDF và PhoBERT. M4 ghép đặc trưng bảng với TF-IDF giảm chiều bằng SVD rồi học CatBoost. Pipeline chọn mô hình theo MAE_log trên validation cho từng kịch bản. |
| [Ensemble trung gian](extensions/vietprice/ensemble/) | Thử dự đoán tổng giá, đơn giá/m² và phần dư so với M0. Thêm mật độ phòng, tỷ lệ mặt tiền/chiều sâu, tương tác vị trí × loại nhà và tín hiệu nội thất trong văn bản. Kết hợp dự đoán từ nhiều seed với Ridge theo trọng số chọn trên validation. |
| [**VietPrice-Stack**](extensions/vietprice/stack/) | Ridge dự đoán log đơn giá từ n-gram, tiêu đề và đặc trưng vị trí. Dự đoán ngoài fold của Ridge giúp CatBoost học phần sai số còn lại với hai hàm mất mát MAE và RMSE. Hệ thống phối hợp các dự đoán này với ensemble trung gian. |
| [VietPrice-Hybrid](extensions/vietprice/hybrid/) | Bổ sung mô hình văn bản theo từ và ký tự, điều chỉnh dự đoán theo số mẫu huấn luyện của quận/huyện. Một bộ trọng số được chọn chung trên hai tập validation A và B. |

```mermaid
flowchart LR
    D["Tin đăng"] --> P["Lọc tin bán, che giá trong văn bản, khử trùng"]
    P --> S["Chia train / validation / calibration / test"]
    S --> G["Pipeline gốc · M0–M5"]
    S --> E["Ensemble trung gian"]
    E --> V["VietPrice-Stack"]
    V --> H["VietPrice-Hybrid"]
    G --> T["Đánh giá trên cùng ID tin đăng"]
    E --> T
    V --> T
    H --> T
```

## Benchmark

Nguồn dữ liệu gồm 3.500.744 tin đăng từ tháng 06/2025 đến 03/2026. Lượt benchmark lấy mẫu ngẫu nhiên 20% từ mỗi shard, thu được 700.144 tin thô và 593.601 tin sạch. Mỗi kịch bản dùng **100.000 tin train, 25.000 validation, 25.000 calibration và 25.000 test**. Các kết quả trong cùng kịch bản được đối chiếu theo cùng `row_id` và nhãn. [Dữ liệu nguồn](https://huggingface.co/datasets/tinixai/vietnam-real-estates) · [Cấu hình chia tập](configs/base.yaml) · [Định danh lượt chạy](benchmarks/provenance.json)

- **A — dự đoán theo thời gian.** Train từ 06–10/2025, validation 11–12/2025, calibration 01–02/2026, test 03/2026. VietPrice-Stack tạo 5 fold theo thời gian, mỗi fold chỉ học từ các ngày trước đó.
- **B — dự đoán ở địa bàn mới.** Tách các tập theo quận/huyện. Các quận/huyện trong test chưa xuất hiện trong train. VietPrice-Stack dùng GroupKFold 5 fold theo cùng khóa địa bàn ngay trong tập train.

| Kịch bản | Mô hình | MAE_log ↓ | MdAPE ↓ | Trong ±10% ↑ | Trong ±20% ↑ |
|---|---|---:|---:|---:|---:|
| A | Pipeline gốc · M4 | 0,257104 | 18,52% | 28,604% | 53,332% |
| A | Ensemble trung gian | 0,267267 | 19,03% | 27,384% | 52,144% |
| A | VietPrice-Stack | **0,225855** | **15,98%** | 32,576% | **59,904%** |
| A | VietPrice-Hybrid | 0,226052 | 16,07% | **32,680%** | 59,664% |
| B | Pipeline gốc · M0 | 0,508461 | 33,02% | 15,924% | 32,464% |
| B | M4 gốc · nguồn khoảng dự đoán | 0,682368 | 49,76% | 9,156% | 19,208% |
| B | Ensemble trung gian | **0,386031** | **28,41%** | **17,432%** | **35,652%** |
| B | VietPrice-Stack | 0,407381 | 29,80% | 16,228% | 32,980% |
| B | VietPrice-Hybrid | 0,423616 | 31,38% | 14,960% | 30,744% |

**Cách đọc.** MAE_log là sai số tuyệt đối trung bình giữa log tự nhiên của giá dự đoán và giá rao. MdAPE là trung vị sai số phần trăm tuyệt đối. Cột ±20% là tỷ lệ tin có giá dự đoán lệch tối đa 20% so với giá rao. Ở A, VietPrice-Stack đưa thêm **6,572 điểm phần trăm** số tin vào ngưỡng này so với M4. Ở B, mức tăng so với M0 là **0,516 điểm phần trăm**. [Toàn bộ chỉ số và khoảng tin cậy bootstrap theo quận/huyện](benchmarks/benchmark.csv) · [Xếp hạng validation của pipeline gốc](benchmarks/repo_validation.csv)

**Khoảng dự đoán.** Pipeline gốc chọn riêng mô hình có khả năng hồi quy phân vị để tạo khoảng. M4 đảm nhận vai trò này ở cả A và B. Với mục tiêu 90%, độ phủ test của M4 là **89,49% ở A / 85,39% ở B**, của Stack là **90,22% / 87,10%**. Ensemble trung gian đạt **90,72%** ở B với khoảng rộng hơn Stack. [Độ phủ, độ rộng và interval score](benchmarks/interval_benchmark.csv) · [Kết quả các biến thể M4](benchmarks/earlier_variants.csv)

## Chạy pipeline gốc

Chạy từ thư mục gốc của checkout. Trên máy chủ dùng ổ dự án chung, đặt `PROJECT` tới thư mục trên ổ đó. Ví dụ dưới dùng cấu trúc `CS114/env/` và `CS114/CS114-Nhom-8/`. Khai báo các biến sau trong mỗi phiên shell. [Phiên bản thư viện đã kiểm thử](requirements-tested.txt)

```bash
export PROJECT="$(cd .. && pwd)"
export VIETPRICE_RUNS="$PROJECT/runs"
export XDG_CACHE_HOME="$PROJECT/.cache" HF_HOME="$PROJECT/.cache/huggingface"
export TMPDIR="$PROJECT/runs/tmp" PYTHONNOUSERSITE=1
# HOME dành cho shell chạy mô hình trên server
export HOME="$PROJECT/runs/home" CUDA_CACHE_PATH="$PROJECT/.cache/cuda"
mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$CUDA_CACHE_PATH"

# Chỉ chạy hai dòng này khi tạo môi trường mới
# python3.12 -m venv "$PROJECT/env"
# "$PROJECT/env/bin/python" -m pip install -e '.[dev]'

source "$PROJECT/env/bin/activate"
python -m pytest -q
```

Chạy bốn bước dưới đây với cấu hình smoke rồi mở demo. Pipeline ghi bundle tại `models/bundle_a/`, chỉ số và biểu đồ tại `outputs/`, báo cáo tại `reports/`. [Các cấu hình local và Kaggle](configs/)

```bash
set -e
export VN_RE_PROJECT_ROOT="$PWD"
for stage in prepare_data extract_embeddings train_eval build_reports; do
    python -m "src.pipelines.$stage" --config configs/local_smoke.yaml
done
python -m streamlit run app/streamlit_app.py
```

Trên Kaggle, bật Internet và GPU, rồi chạy notebook với `configs/kaggle_full.yaml`. Notebook mặc định clone nhánh `feat/full-pipeline`. Có thể đặt `VN_RE_BRANCH` để chọn nhánh và `VN_RE_COMMIT` để cố định commit. [Kaggle runner](notebooks/kaggle_runner.ipynb)

## Dự đoán thử

Với checkpoint Ensemble và Stack của kịch bản A trong `$VIETPRICE_RUNS`, chạy ví dụ nhà 50 m² tại Cầu Giấy, 4 tầng, 3 phòng ngủ. Tệp JSON gồm thông tin căn nhà, tiêu đề và mô tả. [Xem tin đăng minh họa](examples/listing.json) · [Huấn luyện để tạo checkpoint](extensions/vietprice/README.md)

```bash
python -m extensions.vietprice.stack.estimate A examples/listing.json
```

| Dự đoán cho tin minh họa | Kết quả làm tròn |
|---|---:|
| Giá rao ước lượng | **10,01 tỷ đồng** |
| Khoảng dự đoán | **6,11–15,36 tỷ đồng** |

CLI trả `price_vnd`, `lower_vnd` và `upper_vnd` bằng đồng. Khoảng này được hiệu chỉnh bằng tập calibration. Độ phủ trong bảng benchmark được đo trên nhiều tin test.

## Cấu trúc và phân công

| Thành phần | Phạm vi |
|---|---|
| [Dữ liệu](src/data/) · TV1 | Tải và kiểm tra SHA-256, tách giá và diện tích, lọc tin, chuẩn hóa địa giới, khử trùng và chia tập. |
| [Đặc trưng](src/features/) và [mô hình](src/models/) · TV2 | M0, M1, M2, M4, đặc trưng bảng, TF-IDF/SVD, phân tích tầm quan trọng. |
| [PhoBERT](src/features/phobert_embedder.py) · TV3 | Che số tiền, tách từ, cache embedding theo ID, M3/M5, đối chứng rò rỉ và M6 fine-tune tùy chọn. |
| [Đánh giá](src/eval/) và [demo](app/) · TV4 | Kiểm tra rò rỉ, dự đoán điểm và khoảng conformal, kiểm tra tin lệch giá, báo cáo và Streamlit. |
| [Mở rộng VietPrice](extensions/vietprice/) | Mã huấn luyện, suy luận, kiểm tra checkpoint và tính lại benchmark cho ba phương pháp cải tiến. |

Khi sửa luật che giá hoặc tách giá, cập nhật `rules_version` và `text_version` rồi chạy lại từ bước chuẩn bị dữ liệu. Split manifest liên kết dữ liệu với cache và cấu hình. Run summary ghi mã lượt chạy cùng hàm băm các artifact để kiểm tra khi tạo báo cáo. [Mã kiểm tra nguồn gốc kết quả](src/pipelines/provenance.py)
