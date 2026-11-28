# recommender-project

Project thực hành cài đặt 4 mô hình Recommender System trên bộ dữ liệu **MovieLens (ml-latest-small, ~100k ratings)**: Simple, Content-based, Collaborative Filtering (User-User), và Hybrid.

## 1. Cấu trúc thư mục

```
recommender-project/
├── .venv/                       # môi trường ảo (tạo ở bước 2, không commit lên git)
├── data/
│   └── movielens-100k/
│       ├── ratings.csv
│       ├── movies.csv
│       └── tags.csv            # (tùy chọn)
├── utils.py                     # hàm dùng chung: load data, split, metrics, ghi kết quả
├── simple.py                    # Chương 3 — Simple Recommenders
├── content_based.py             # Chương 4 — Content-based Recommenders
├── cf_user_user.py              # Chương 5-6 — Collaborative Filtering User-User
├── hybrid.py                    # Hybrid (kết hợp CF + Content-based)
├── results/
│   └── metrics_comparison.csv   # tự động được tạo/ghi thêm mỗi lần chạy 1 file
└── requirements.txt
```

## 2. Cài đặt môi trường

```bash
cd recommender-project
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install pandas numpy scikit-learn scipy
```

## 3. Tải dữ liệu MovieLens

Tải bộ **ml-latest-small** tại: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Giải nén, copy 3 file `ratings.csv` , `movies.csv` , `tags.csv` vào `data/movielens-100k/`.

## 4. Chạy từng mô hình

Mỗi file chạy độc lập, tự in kết quả ra màn hình VÀ ghi thêm 1 dòng vào `results/metrics_comparison.csv`:

```bash
python simple.py
python content_based.py
python cf_user_user.py
python hybrid.py
```

Chạy đủ cả 4 file rồi mở `results/metrics_comparison.csv` để có bảng so sánh Precision/Recall/F1@10 — dùng trực tiếp cho Chương 7 (Kết luận).

## 5. Ghi chú khi viết báo cáo

- **Simple**: dùng công thức Weighted Rating (IMDB formula) trên `ratings.csv`, không cá nhân hóa — mọi user nhận cùng danh sách Top-N.
- **Content-based**: vector hóa cột `genres` bằng TF-IDF, tính Cosine Similarity giữa các phim, gợi ý dựa trên các phim user từng đánh giá ≥ 4 sao.
- **CF User-User**: xây ma trận User-Item từ `ratings.csv`, tính Cosine Similarity giữa các user, dự đoán rating bằng trung bình có trọng số của k=20 user láng giềng gần nhất.
- **Hybrid**: kết hợp điểm CF và điểm Content-based (đã chuẩn hóa 0-1) theo trọng số `alpha`; file chạy thử với alpha = 0.3 / 0.5 / 0.7 để so sánh ảnh hưởng của trọng số.
- **Đánh giá**: train/test split theo từng user (80/20), coi rating ≥ 4 là "item liên quan" khi tính Precision/Recall/F1@10.

## 6. Lưu ý hiệu năng

- `cf_user_user.py` và `hybrid.py` tính similarity/prediction có độ phức tạp tăng theo số user × số item — với `ml-latest-small` (~600 user, ~9000 phim) chạy được trên máy cá nhân trong vài phút. Nếu chuyển sang bộ `ml-1m` hoặc `ml-25m`, cân nhắc giảm `candidate_limit` trong `hybrid.py` hoặc tối ưu bằng ma trận thưa (`scipy.sparse`).

## 7. Giao diện tương tác (Streamlit)

Đã bổ sung một giao diện web nhỏ dùng Streamlit để dễ khám phá kết quả các mô hình.

Chạy:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tính năng chính:

- Chọn một trong các model: WeightedRating, ContentBased, UserCF, Hybrid.
- Chọn user (từ tập TEST), số lượng Top-K, và tham số (alpha / n_neighbors).
- Xem Top-K recommendation kèm chi tiết (title, genres, score), dữ liệu TRAIN/TEST của user, và các chỉ số Precision/Recall/F1 cho user đó.
- Tính và lưu metrics trung bình trên toàn bộ TEST set (ghi vào `results/metrics_comparison.csv`).

Ghi chú: Streamlit phù hợp để demo và khám phá. Với tập dữ liệu lớn hoặc khi cần đánh giá nhanh nhiều model, dùng dòng lệnh hoặc tối ưu thêm để tránh tính lặp lại không cần thiết.
