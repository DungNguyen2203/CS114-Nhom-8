# 🧩 Định giá đa phương thức

Hướng phát triển của Nhóm 8 kết hợp dữ liệu bảng và văn bản tiếng Việt để ước lượng giá rao, xây dựng khoảng dự đoán conformal và tìm các tin cần xem xét. Giá trong văn bản được che trước khi trích xuất đặc trưng. [Tổng quan và benchmark của hai phương pháp](../../README.md#benchmark)

| Thành phần | Vai trò trong phương pháp |
|---|---|
| [Dữ liệu](src/data/) · TV1 | Kiểm tra SHA-256, tách giá và diện tích, lọc tin, chuẩn hóa địa giới, khử trùng và chia tập. |
| [Đặc trưng](src/features/) và [mô hình](src/models/) · TV2 | M0 lấy trung vị theo nhóm, M1 dùng CatBoost trên bảng, M2 dùng TF-IDF/Ridge, M4 ghép TF-IDF/SVD với bảng rồi học CatBoost. |
| [PhoBERT](src/features/phobert_embedder.py) · TV3 | Che số tiền, tách từ, cache embedding theo ID, M3/M5, đối chứng rò rỉ và M6 fine-tune tùy chọn. |
| [Đánh giá](src/eval/) và [demo](app/) · TV4 | Kiểm tra rò rỉ, đánh giá điểm và khoảng dự đoán, kiểm tra tin lệch giá, xuất báo cáo và demo Streamlit. |

## Chạy thử và mở demo

Chạy từ **thư mục gốc của repo** sau khi kích hoạt môi trường chung. Cấu hình smoke ghi bundle vào `models/bundle_a/`, chỉ số và biểu đồ vào `outputs/`, báo cáo vào `reports/` dưới `VN_RE_PROJECT_ROOT`. [Thiết lập môi trường](../../README.md#setup) · [Cấu hình](../../configs/)

```bash
set -e
export VN_RE_PROJECT_ROOT="$PWD"
for stage in prepare_data extract_embeddings train_eval build_reports; do
    python -m "methods.multimodal.src.pipelines.$stage" --config configs/local_smoke.yaml
done
python -m streamlit run methods/multimodal/app/streamlit_app.py
```

Nếu đã có checkpoint của lượt benchmark, có thể mở trực tiếp demo trên lượt chạy đó.

```bash
VN_RE_PROJECT_ROOT="$VIETPRICE_RUNS/repo-pipeline-01" \
    python -m streamlit run methods/multimodal/app/streamlit_app.py
```

Trên Kaggle, bật Internet và GPU rồi chạy notebook với cấu hình `configs/kaggle_full.yaml`. Notebook mặc định clone `main`. Có thể đặt `VN_RE_BRANCH` để chọn nhánh hoặc `VN_RE_COMMIT` để khóa commit. [Kaggle runner](../../notebooks/kaggle_runner.ipynb)

## Tái lập kết quả

Khi sửa luật che giá hoặc tách giá, cập nhật `rules_version` và `text_version`, sau đó chạy lại từ bước chuẩn bị. Split manifest liên kết dữ liệu với cache và cấu hình. Run summary ghi mã lượt chạy cùng hàm băm để kiểm tra khi tạo báo cáo. [Mã kiểm tra nguồn gốc kết quả](src/pipelines/provenance.py) · [So sánh trên cùng manifest với VietPrice](../vietprice/README.md#replay)
