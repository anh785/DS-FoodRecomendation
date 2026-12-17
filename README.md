# Hệ Khuyến Nghị Món Ăn Việt Nam Cá Nhân Hóa Kết Hợp Sở Thích Người Dùng và Mục Tiêu Dinh Dưỡng

Đồ án môn học **DS300 – Hệ khuyến nghị (Recommender Systems)**.

## 1. Mục tiêu nghiên cứu

Đề tài xây dựng và đánh giá hệ khuyến nghị món ăn Việt Nam cá nhân hóa trên bộ dữ liệu **ViFoodRec**, kết hợp hai thành phần:

1. **Sở thích người dùng (Preference Score, $P$):** Khảo sát và so sánh có hệ thống 5 phương pháp khuyến nghị cùng 6 Baseline đối chứng:
   - User-based Collaborative Filtering (User-CF)
   - Item-based Collaborative Filtering (Item-CF)
   - Memory-based Content-based Filtering (TF-IDF + Cosine)
   - Model-based Content-based Filtering (Per-user Ridge Regression)
   - Matrix Factorization (Biased SVD)
2. **Mức độ phù hợp mục tiêu dinh dưỡng (Nutrition Score, $N$):** Chuẩn hóa và tổng hợp 5 thuộc tính dinh dưỡng trong catalog (`calories`, `fat`, `fiber`, `sugar`, `protein`) theo 5 mục tiêu (`low_calories`, `high_protein`, `high_fiber`, `low_sugar`, `balanced_mix`), độc lập với lịch sử rating.
3. **Khuyến nghị lai (Weighted Hybrid, $H$):** Kết hợp tuyến tính $H_g(u, i) = \alpha P(u, i) + (1 - \alpha) N_g(i)$ với $\alpha \in [0, 1]$ và phân tích sự đánh đổi giữa chất lượng xếp hạng theo sở thích và mức độ phù hợp dinh dưỡng.

Ngoài ra, đồ án thực hiện thí nghiệm **Positive Control** trên dữ liệu tổng hợp nhằm kiểm chứng khả năng học tín hiệu của các thuật toán CF/SVD và xây dựng ứng dụng minh họa tương tác bằng **Streamlit**.

## 2. Tổng quan dữ liệu

- **Nguồn dữ liệu:** ViFoodRec (`data/raw/foods.csv` và `data/raw/ratings.csv`).
- **Quy mô sau làm sạch:** `101` người dùng, `4.000` món ăn Việt Nam, `182.631` tương tác hợp lệ (đã loại 47 bản ghi mồ côi `foodId = 4000`, giữ nguyên `16.503` tương tác `rating = 0.0`), mật độ ma trận rating `45,21%`.
- **Chia tập (70/15/15 theo từng user, `seed = 42`, bảo toàn nhóm công thức trùng lặp):**
  - `Train`: `127.840` tương tác (`69,999%`)
  - `Validation`: `27.392` tương tác (`14,999%`)
  - `Test`: `27.399` tương tác (`15,002%`)

## 3. Cấu trúc dự án

```text
NEW_CODE/
├── .streamlit/
│   └── config.toml           # Tắt lời nhắc nhập email và telemetry khi chạy Demo
├── data/
│   ├── raw/                  # Dữ liệu gốc (foods.csv, ratings.csv)
│   ├── processed/            # Dữ liệu sạch và tập Train / Validation / Test
│   └── synthetic/            # Dữ liệu tổng hợp cho thí nghiệm Positive Control
├── notebooks/                # 12 notebook nghiên cứu chạy tuần tự từ 01 đến 12
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_evaluation_baseline.ipynb
│   ├── 04_user_cf.ipynb
│   ├── 05_item_cf.ipynb
│   ├── 06_content_based.ipynb
│   ├── 07_svd.ipynb
│   ├── 08_model_selection.ipynb
│   ├── 09_nutrition_scoring.ipynb
│   ├── 10_hybrid.ipynb
│   ├── 11_final_evaluation.ipynb
│   └── 12_positive_control.ipynb
├── src/                      # Các module dùng chung
│   ├── utils.py
│   ├── metrics.py
│   ├── collaborative_filtering.py
│   ├── content_based.py
│   ├── matrix_factorization.py
│   ├── nutrition.py
│   ├── hybrid.py
│   └── positive_control.py
├── models/                   # Cấu hình chính thức của các mô hình đã chọn
├── results/
│   ├── tables/               # Bảng kết quả thực nghiệm (.csv)
│   └── figures/              # Biểu đồ phân tích (.png)
├── report/                   # Hồ sơ báo cáo chi tiết
├── app.py                    # Ứng dụng Demo tương tác Streamlit (3 tab)
├── config.json               # Cấu hình chung và tham số đã chọn
├── requirements.txt          # Thư viện Python cần thiết
├── .gitignore
└── README.md
```

## 4. Hướng dẫn cài đặt và chạy

### Yêu cầu môi trường
- Python **3.11+** (đã kiểm chứng đầy đủ trên **Python 3.14.4**, Windows).

### Cài đặt thư viện
Từ thư mục `NEW_CODE/`:

```bash
python -m pip install -r requirements.txt
# Trên Windows với py launcher:
# py -3.14 -m pip install -r requirements.txt
```

### Tái lập toàn bộ thực nghiệm (12 notebooks)
Mở Jupyter và chạy tuần tự các notebook trong `notebooks/` từ `01_eda.ipynb` đến `12_positive_control.ipynb`. Toàn bộ đường dẫn đều là đường dẫn tương đối và cố định `random_seed` trong `config.json`.

### Khởi chạy ứng dụng Demo Streamlit
Từ thư mục `NEW_CODE/`:

```bash
python -m streamlit run app.py
# Trên Windows với py launcher:
# py -3.14 -m streamlit run app.py
```

Ứng dụng đã được cấu hình sẵn `.streamlit/config.toml` nên không yêu cầu nhập email khi khởi chạy, gồm 3 tab chính:
1. **Gợi ý món ăn:** Chọn User ID, mục tiêu dinh dưỡng, điều chỉnh hệ số $\alpha$ (mặc định `0,20`), chọn Top-K (`5/10/20`), xem danh sách đề xuất `full_unseen` cùng giải thích điểm $P$, $N$, $H$.
2. **Kết quả thực nghiệm:** Xem so sánh Preference (Validation/Test), Hybrid và Positive Control.
3. **Dữ liệu & Phương pháp:** Tổng quan ViFoodRec, pipeline, công thức và giới hạn nghiên cứu.

## 5. Tóm tắt kết quả chính

- **Preference Model chính thức:** **Item-CF** (`pearson`, `weighted_avg`, `positive_only=True`, `k=120`, `min_overlap=5`, `shrinkage=0`, `fallback=global_mean`), đạt `Validation NDCG@10 = 0,30702` (`RMSE = 1,58086`) và `Test NDCG@10 = 0,28586` (`RMSE = 1,58927`) — đứng đầu trong 5 mô hình Preference. Tuy nhiên, trên Test, khoảng tin cậy 95% của chênh lệch so với `Global Mean` (`0,26411`) và `Random seed=42` (`0,28752`) đều chứa `0`; `Global Mean` đạt `Test RMSE` thấp nhất (`1,58305`).
- **Nutrition Scoring:** **Percentile Rank Normalization** (empirical midrank) trên 5 mục tiêu dinh dưỡng, hoàn toàn độc lập với rating.
- **Weighted Hybrid (`α = 0,2` chốt trên Validation):** Trên Test, tăng `Mean Nutrition Score@10` từ `0,49850` lên `0,92902` (`CI 95%: [+0,4221; +0,4389]`), nhưng do độ phân tán của $N$ lớn hơn $P$, Hybrid tại `α = 0,2` hành xử sát `Nutrition-only` (`0,92928`) và đạt `Mean NDCG@10 = 0,27988` (so với `Preference-only = 0,28586`, `Nutrition-only = 0,28388`).
- **Positive Control:** Trên dữ liệu tổng hợp 4×4 nhóm ẩn bảo toàn phân phối biên rating Train, `Item-CF` (`NDCG@10 = 1,000`, `RMSE = 0,424`), `Biased SVD` (`1,000`, `0,448`) và `User-CF` (`0,997`, `0,675`) đều vượt xa `Global Mean` (`0,265`, `1,579`), hỗ trợ giả thuyết tín hiệu sở thích trong ViFoodRec là rất yếu.

## 6. Hạn chế nghiên cứu

- Dữ liệu tương tác ViFoodRec có phân phối rating gần đều và tín hiệu sở thích bậc thấp rất yếu, gây khó khăn cho các mô hình cá nhân hóa khi khái quát hóa sang tập Test.
- Thông tin dinh dưỡng trong catalog chưa xác định rõ đơn vị khẩu phần và có `50,80%` món ăn mang cờ bất nhất năng lượng ($4P + 9F + 4S > \text{calories}$). Do đó, `Nutrition Score` chỉ phản ánh mức độ khớp thuộc tính tương đối trong catalog, không phải công cụ tư vấn y khoa.
