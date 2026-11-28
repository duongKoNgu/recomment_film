"""
utils.py
--------
Các hàm dùng chung cho toàn bộ project:
- Load dữ liệu MovieLens
- Chia train/test theo từng user
- Các hàm đánh giá: RMSE, MAE, Precision@K, Recall@K, F1@K
- Hàm lưu kết quả để so sánh giữa các thuật toán (results/metrics_comparison.csv)
"""

import os
from datetime import datetime

import numpy as np
import pandas as pd

# ----- Đường dẫn mặc định -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "movielens-100k")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "metrics_comparison.csv")


# =========================================================
# 1. LOAD DATA
# =========================================================
def load_data(data_dir: str = DATA_DIR):
    """
    Đọc ratings.csv, movies.csv, tags.csv.
    ratings.csv: userId, movieId, rating, timestamp
    movies.csv : movieId, title, genres (phân cách bằng "|")
    tags.csv   : userId, movieId, tag, timestamp
    """
    ratings = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))
    tags = pd.read_csv(os.path.join(data_dir, "tags.csv"))

    return ratings, movies, tags


# =========================================================
# 2. TRAIN / TEST SPLIT
# =========================================================
def train_test_split_by_user(ratings: pd.DataFrame, test_size: float = 0.2,
                              min_ratings: int = 5, random_state: int = 42):
    """
    Với mỗi user, lấy `test_size` tỷ lệ rating GẦN NHẤT (theo timestamp) làm test,
    phần còn lại làm train. User có quá ít rating (< min_ratings) sẽ được đưa
    toàn bộ vào train (để tránh cold-start ngay từ đầu).
    """
    np.random.RandomState(random_state)  # giữ lại để tái lập nếu mở rộng sau này
    train_list, test_list = [], []

    for _, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        n = len(group)
        if n < min_ratings:
            train_list.append(group)
            continue
        n_test = max(1, int(round(n * test_size)))
        test_list.append(group.iloc[-n_test:])
        train_list.append(group.iloc[:-n_test])

    train_df = pd.concat(train_list).reset_index(drop=True)
    test_df = (
        pd.concat(test_list).reset_index(drop=True)
        if test_list else pd.DataFrame(columns=ratings.columns)
    )
    return train_df, test_df

# =========================================================
# 4. ĐÁNH GIÁ TOP-N (Precision@K, Recall@K, F1@K)
# =========================================================
def precision_recall_f1_at_k(recommended_items, relevant_items, k: int = 10):
    recommended_k = list(recommended_items)[:k]
    if not recommended_k:
        return 0.0, 0.0, 0.0

    relevant_set = set(relevant_items)
    hits = sum(1 for item in recommended_k if item in relevant_set)

    precision = hits / len(recommended_k)
    recall = hits / len(relevant_set) if relevant_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_topn(model_predict_fn, test_df: pd.DataFrame, train_df: pd.DataFrame,
                   k: int = 10, rating_threshold: float = 4.0):
    """
    model_predict_fn(user_id) -> list các movieId được đề xuất, đã sắp xếp giảm dần theo điểm.
    "Relevant" = phim trong test set mà user đã rating >= rating_threshold.
    Trả về Precision@K, Recall@K, F1@K trung bình trên tất cả user có mặt trong test_df.
    """
    precisions, recalls, f1s = [], [], []

    for uid, group in test_df.groupby("userId"):
        relevant = group[group["rating"] >= rating_threshold]["movieId"].tolist()
        if not relevant:
            continue
        recommended = model_predict_fn(uid)
        p, r, f = precision_recall_f1_at_k(recommended, relevant, k=k)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    return {
        f"Precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"F1@{k}": float(np.mean(f1s)) if f1s else 0.0,
    }


# =========================================================
# 5. LƯU KẾT QUẢ ĐỂ SO SÁNH GIỮA CÁC MODEL
# =========================================================
def save_metrics(model_name: str, metrics: dict):
    """
    Ghi thêm một dòng kết quả vào results/metrics_comparison.tsv (hoặc .csv phân cách bằng Tab).
    Các giá trị số thực được làm tròn 4 chữ số thập phân và bỏ timestamp.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Khởi tạo dòng dữ liệu chỉ chứa model name
    row = {"model": model_name}

    # 2. Làm tròn 4 chữ số thập phân cho các thông số
    for key, val in metrics.items():
        if isinstance(val, (float, np.floating)):
            row[key] = round(val, 4)
        else:
            row[key] = val

    df_new = pd.DataFrame([row])

    # 3. Đọc dữ liệu cũ nếu đã tồn tại file (dùng sep="\t")
    if os.path.exists(RESULTS_FILE):
        df_old = pd.read_csv(RESULTS_FILE, sep="\t")
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    # 4. Lưu ra file phân cách bằng dấu Tab (\t)
    df_all.to_csv(RESULTS_FILE, sep="\t", index=False, float_format="%.4f")
    print(f"[utils] Đã lưu kết quả cho '{model_name}' -> {RESULTS_FILE}")
