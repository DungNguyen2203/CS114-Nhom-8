# Tái lập benchmark VietPrice

Chạy các lệnh Bash từ **thư mục gốc của repo**, dùng Python trong `$PROJECT/env` và các biến lưu trữ đã khai báo ở README chính. `VIETPRICE_RUNS` xác định nơi đọc và ghi tất cả các lượt thử nghiệm bên dưới. Khi bỏ trống biến này, mã dùng thư mục `runs/` ngay trong checkout. Chọn một thư mục mới trên ổ dự án khi muốn giữ nguyên kết quả của lượt trước. [Thiết lập môi trường](../../README.md#chạy-pipeline-gốc)

## 1. Chuẩn bị mẫu benchmark

```bash
python -m extensions.vietprice.ensemble.prepare
```

Bước này tải 10 shard theo revision đã khóa vào `$VIETPRICE_RUNS/source/raw/`, kiểm tra SHA-256, rồi chọn ngẫu nhiên không hoàn lại `floor(n/5)` dòng của từng shard với seed `42 + chỉ số shard`. Các chỉ số dòng nguồn được lưu cạnh mẫu Parquet. Pipeline chuẩn bị dữ liệu của repo tạo hai manifest A/B tại `improved-01/data/processed/splits/`. [Khóa dữ liệu](../../src/data/dataset_lock.json) · [Mã lấy mẫu](ensemble/prepare.py)

## 2. Huấn luyện theo phương pháp

Các lệnh dưới dùng hai manifest từ bước 1. Mỗi phương pháp ghi checkpoint ở thư mục riêng cho A và B.

### Ensemble trung gian

Chạy thí nghiệm trên các biến thể M4, sau đó chọn trọng số phối hợp trên validation và hiệu chỉnh khoảng dự đoán. Khi chỉ cần Ensemble, có thể chuyển thẳng sang bước suy luận. [Mã Ensemble](ensemble/)

```bash
set -e
for scenario in A B; do
    python -m extensions.vietprice.ensemble.experiment "$scenario"
    python -m extensions.vietprice.ensemble.finalize "$scenario"
done
```

### VietPrice-Stack

Sau khi có checkpoint Ensemble, huấn luyện tầng Ridge và CatBoost bằng dự đoán ngoài fold của từng kịch bản. [Mã Stack](stack/)

```bash
set -e
for scenario in A B; do
    python -m extensions.vietprice.stack.train "$scenario"
done
```

### VietPrice-Hybrid

Dùng checkpoint và kết quả ngoài fold của Stack. Hoàn thành bước `fit` ở cả A và B trước khi chọn một bộ trọng số chung rồi đánh giá trên từng tập test. [Mã Hybrid](hybrid/)

```bash
set -e
for scenario in A B; do
    python -m extensions.vietprice.hybrid.run fit "$scenario"
done
python -m extensions.vietprice.hybrid.run select
for scenario in A B; do
    python -m extensions.vietprice.hybrid.run eval "$scenario"
done
```

Các bước CatBoost/Ridge của ba phương pháp chạy bằng CPU. Bước trích xuất PhoBERT của pipeline gốc có thể dùng GPU.

| Thư mục dưới `VIETPRICE_RUNS` | Nội dung |
|---|---|
| `improved-01/` | Cấu hình, alias địa danh, mẫu thô, manifest, bộ biến đổi đặc trưng, mô hình và trọng số ensemble |
| `vietprice-stack/{A,B}/` | Ridge, CatBoost, phân fold, trọng số phối hợp, hiệu chỉnh khoảng và dự đoán |
| `vietprice-hybrid/` | Bộ trọng số chung, mô hình văn bản và kết quả theo kịch bản |
| `repo-pipeline-01/` | Kết quả đối chứng từ các entry point gốc của repo |

## 3. Suy luận và kiểm tra checkpoint

```bash
python -m extensions.vietprice.ensemble.predict A examples/listing.json
python -m extensions.vietprice.stack.estimate A examples/listing.json
python -m extensions.vietprice.hybrid.hybrid B examples/listing.json

for method in ensemble stack hybrid; do
    python -m "extensions.vietprice.$method.verify"
done
```

Các lệnh kiểm tra ghép ID với manifest test, tính lại độ đo từ dự đoán và chạy lại tin đăng thô qua checkpoint. Tệp ví dụ là dữ liệu minh họa. Checkpoint, dữ liệu nguồn, môi trường Python và dự đoán từng tin được lưu trên ổ dự án. [Ví dụ JSON](../../examples/listing.json)

## 4. Chạy đối chứng trên chính hai manifest

Sau bước chuẩn bị, tạo thư mục riêng cho các bước gốc. Ví dụ sau dùng Bash và GNU `cp` trên Linux. Sao chép các đầu vào của lượt chuẩn bị cho phép đối chứng tạo cache PhoBERT và ghi các báo cáo riêng.

```bash
set -e
prepared="$VIETPRICE_RUNS/improved-01"
baseline="$VIETPRICE_RUNS/repo-pipeline-01"
mkdir -p "$baseline/data" "$baseline/outputs"
cp -a --reflink=auto "$prepared/data/processed" "$baseline/data/"
cp -a "$prepared/configs" "$prepared/reports" "$baseline/"
cp -a "$prepared/outputs/audits" "$baseline/outputs/"
for stage in extract_embeddings train_eval build_reports; do
    VN_RE_PROJECT_ROOT="$baseline" python -m "src.pipelines.$stage" \
        --config "$baseline/configs/run.yaml"
done
python -m extensions.vietprice.ensemble.compare_variants
python -m extensions.vietprice.benchmark
```

Benchmark kiểm tra mô hình thắng trên validation, mã lượt chạy của bundle, tập ID và nhãn test trước khi tính các chỉ số. Khoảng tin cậy 95% cho chênh lệch MAE_log dùng 2.000 mẫu bootstrap ghép cặp theo quận/huyện. Kết quả được ghi vào `repo-pipeline-01/comparison/`. Có thể dùng `--output-dir` để ghi sang thư mục khác. [Kết quả đã công bố](../../benchmarks/) · [Mã đối chiếu](benchmark.py)
