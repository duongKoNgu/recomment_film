"""
simple.py
---------
Simple Recommendation sử dụng Weighted Rating.
- Loại bỏ những phim user đã xem trong TRAIN.
- Hiển thị dữ liệu TRAIN & TEST của user ví dụ.
- Hiển thị Top-10 phim được đề xuất cho user ví dụ.
- Hiển thị các phim được đề xuất mà user thực sự thích (rating >= 4.0).
- Tính Precision@10, Recall@10, F1@10 cho user ví dụ
- Đồng thời đánh giá trung bình trên toàn bộ test set.
"""

"""
simple.py
---------
Simple Recommendation sử dụng Weighted Rating.

Bổ sung:
- Hiển thị dữ liệu TRAIN & TEST của user ví dụ.
- Hiển thị các phim thực tế user thích trong TEST (rating >= 4).
- So sánh Top-10 phim được đề xuất với phim thực tế user thích.
- Tính Precision@10, Recall@10, F1@10 cho user ví dụ.
- Đồng thời đánh giá trung bình trên toàn bộ test set.

Tối ưu hiệu năng so với bản gốc:
- recommend() không còn lọc lại toàn bộ movie_stats bằng `isin()` mỗi lần gọi
  (O(n_phim) cho mỗi user). Thay vào đó, danh sách phim đã được sắp xếp sẵn
  theo weighted_rating chỉ cần duyệt tuần tự và dừng sớm ngay khi đủ k phim
  chưa xem (O(k) trong hầu hết trường hợp thực tế).
- user_seen dùng set() để tra cứu "đã xem chưa" với độ phức tạp O(1).
- Thông tin chi tiết phim (title, genres...) được merge một lần duy nhất
  trong __init__ và đánh index theo movieId, thay vì merge lại mỗi lần gọi
  recommend_with_details().
- Có cache (lru_cache) cho recommend() theo (user_id, k) để tránh tính lại
  khi cùng một user được truy vấn nhiều lần (ví dụ trong quá trình đánh giá).
"""

import argparse
from functools import lru_cache

import pandas as pd

from utils import (
    load_data,
    train_test_split_by_user,
    evaluate_topn,
    precision_recall_f1_at_k,
    save_metrics
)


# =========================================================
# 1. WEIGHTED RATING RECOMMENDER
# =========================================================
class WeightedRatingRecommender:

    def __init__(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        min_votes: int = 50
    ):

        self.ratings = ratings.copy()
        self.movies = movies.copy()
        self.min_votes = min_votes

        # -------------------------------------------------
        # Tính thống kê cho từng movie
        # -------------------------------------------------
        self.movie_stats = (
            self.ratings
            .groupby("movieId")
            .agg(
                rating_mean=("rating", "mean"),
                rating_count=("rating", "count")
            )
            .reset_index()
        )

        # Rating trung bình toàn bộ TRAIN
        self.global_mean = self.ratings["rating"].mean()

        # Chỉ giữ phim có >= min_votes lượt rating
        self.movie_stats = self.movie_stats[
            self.movie_stats["rating_count"] >= self.min_votes
        ].copy()

        # -------------------------------------------------
        # Weighted Rating (công thức IMDB)
        # -------------------------------------------------
        v = self.movie_stats["rating_count"]
        R = self.movie_stats["rating_mean"]
        m = self.min_votes
        C = self.global_mean

        self.movie_stats["weighted_rating"] = (
            (v / (v + m)) * R + (m / (v + m)) * C
        )

        # Sắp xếp giảm dần theo weighted_rating
        self.movie_stats = self.movie_stats.sort_values(
            by="weighted_rating",
            ascending=False
        ).reset_index(drop=True)

        # -------------------------------------------------
        # Danh sách phim đủ điều kiện, đã sắp xếp sẵn.
        # Dùng list[int] (thay vì lặp lại trên DataFrame) để việc
        # duyệt + kiểm tra "đã xem chưa" trong recommend() nhanh nhất
        # có thể (tra cứu set là O(1), dừng sớm khi đủ k phim).
        # -------------------------------------------------
        self._ranked_movie_ids = self.movie_stats["movieId"].tolist()

        # -------------------------------------------------
        # Thông tin chi tiết phim (title, genres, thống kê...),
        # merge MỘT LẦN DUY NHẤT và đánh index theo movieId để
        # tra cứu O(1) trong recommend_with_details(), thay vì
        # merge lại toàn bộ mỗi lần gọi.
        # -------------------------------------------------
        self._movie_details = (
            self.movie_stats
            .merge(self.movies, on="movieId", how="left")
            .set_index("movieId")
        )

        # -------------------------------------------------
        # Danh sách phim user đã xem trong TRAIN
        # -------------------------------------------------
        self.user_seen = (
            self.ratings
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

    # =====================================================
    # Gợi ý phim (tối ưu: duyệt tuần tự + dừng sớm)
    # =====================================================
    def recommend(self, user_id: int, k: int = 10):
        return self._recommend_cached(user_id, k)

    @lru_cache(maxsize=None)
    def _recommend_cached(self, user_id: int, k: int = 10):
        seen_movies = self.user_seen.get(user_id, frozenset())

        recommendations = []
        for movie_id in self._ranked_movie_ids:
            if movie_id in seen_movies:
                continue
            recommendations.append(movie_id)
            if len(recommendations) >= k:
                break

        return recommendations

    # =====================================================
    # Gợi ý + thông tin chi tiết (tận dụng cache của recommend())
    # =====================================================
    def recommend_with_details(self, user_id: int, k: int = 10):

        recommendations = self.recommend(user_id=user_id, k=k)

        # Tra cứu O(1) theo index thay vì merge lại DataFrame
        result = self._movie_details.loc[recommendations].reset_index()

        columns = [
            "movieId",
            "title",
            "genres",
            "rating_mean",
            "rating_count",
            "weighted_rating"
        ]

        return result[columns]


# =========================================================
# 2. HIỂN THỊ TRAIN / TEST CỦA USER
# =========================================================
def show_user_split_data(
    user_id,
    train_df,
    test_df,
    movies,
    recommendations,
    k=10,
    rating_threshold=4.0
):
    """
    Lấy và xử lý dữ liệu TRAIN & TEST của User ví dụ.
    """
    # -----------------------------------------------------
    # Lấy dữ liệu Train của User
    # -----------------------------------------------------
    user_train = train_df[train_df["userId"] == user_id].merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    ).sort_values(by="rating", ascending=False)

    # -----------------------------------------------------
    # Lấy dữ liệu Test của User
    # -----------------------------------------------------
    user_test = test_df[test_df["userId"] == user_id].merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    ).sort_values(by="rating", ascending=False)

    relevant_test = user_test[user_test["rating"] >= rating_threshold]
    relevant_items = relevant_test["movieId"].tolist()

    recommended_set = set(recommendations)
    relevant_set = set(relevant_items)
    hits = recommended_set.intersection(relevant_set)

    precision, recall, f1 = precision_recall_f1_at_k(
        recommended_items=recommendations,
        relevant_items=relevant_items,
        k=k
    )

    return {
        "user_train": user_train,
        "user_test": user_test,
        "relevant_items": relevant_items,
        "hits": hits,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def main():

    parser = argparse.ArgumentParser(description="Simple Recommendation - Weighted Rating")
    parser.add_argument("--user", type=int, default=None, help="ID của User cần tra cứu")
    args = parser.parse_args()

    print("-" * 70)
    print("SIMPLE RECOMMENDER - WEIGHTED RATING")
    print("-" * 70)

    print("\n[1] Đang load dữ liệu...")
    ratings, movies, tags = load_data()
    print(f"Ratings : {len(ratings)}")
    print(f"Movies  : {len(movies)}")
    print(f"Tags    : {len(tags)}")

    print("\n[2] Chia train/test...")
    train_df, test_df = train_test_split_by_user(
        ratings,
        test_size=0.2,
        min_ratings=5,
        random_state=42
    )
    print(f"Train ratings: {len(train_df)}")
    print(f"Test ratings : {len(test_df)}")

    print("\n[3] Xây dựng WeightedRatingRecommender...")
    recommender = WeightedRatingRecommender(
        ratings=train_df,
        movies=movies,
        min_votes=50
    )

    print(
        f"Global mean rating: "
        f"{recommender.global_mean:.4f}"
    )

    print(
        f"Số phim đủ điều kiện: "
        f"{len(recommender.movie_stats)}"
    )

    valid_users = set(test_df["userId"].unique())
    default_user = test_df["userId"].iloc[0]

    if args.user is not None:
        example_user = args.user
    else:
        user_input = input(f"\n[4] Nhập userId cần tra cứu (Enter để chọn mặc định {default_user}): ").strip()
        example_user = int(user_input) if user_input.isdigit() else default_user

    if example_user not in valid_users:
        print(f"\nCảnh báo: User {example_user} không tồn tại trong tập TEST! Chuyển về User {default_user}.")
        example_user = default_user

    print(f"\n---> ĐANG HỂN THỊ KẾT QUẢ CHO USER: {example_user}")

    recommendations = recommender.recommend(
        user_id=example_user,
        k=10
    )

    eval_data = show_user_split_data(
        user_id=example_user,
        train_df=train_df,
        test_df=test_df,
        movies=movies,
        recommendations=recommendations,
        k=10,
        rating_threshold=4.0
    )

    user_train = eval_data["user_train"]
    user_test = eval_data["user_test"]
    relevant_items = eval_data["relevant_items"]
    hits = eval_data["hits"]
    precision = eval_data["precision"]
    recall = eval_data["recall"]

    print(f"Train {example_user}: {len(user_train)}")

    count_relevant = (user_test["rating"] >= 4.0).sum()
    print(f"Test {example_user}: {count_relevant} / {len(user_test)}")

    print("\n[5] So sánh Recommendation với TEST...")
    print("\n" + "-" * 70)
    print("TOP-10 PHIM MODEL ĐỀ XUẤT:")
    print("-" * 70)
    print(recommender.recommend_with_details(example_user, k=10).to_string(index=False))

    print("\n" + "-" * 70)
    print("PHIM ĐƯỢC ĐỀ XUẤT VÀ USER THỰC SỰ THÍCH")
    print("-" * 70)

    if not hits:
        print("Không có phim nào trùng.")
    else:
        hit_df = movies[
            movies["movieId"].isin(hits)
        ].copy()

        hit_df = hit_df.merge(
            user_test[
                ["movieId", "rating"]
            ],
            on="movieId",
            how="left"
        )

        print(
            hit_df[
                ["movieId", "title", "rating"]
            ].to_string(index=False)
        )

    print("\n" + "-" * 70)
    print(f"ĐÁNH GIÁ CHO USER {example_user}")
    print("-" * 70)

    print(f"Relevant items : {len(relevant_items)}")
    print(f"Recommended    : {len(recommendations)}")
    print(f"Hits           : {len(hits)}")

    print(
        f"Precision@10 = "
        f"{len(hits)} / {len(recommendations)} "
        f"= {precision:.4f}"
    )

    if len(relevant_items) > 0:
        print(
            f"Recall@10 = "
            f"{len(hits)} / {len(relevant_items)} "
            f"= {recall:.4f}"
        )

    metrics = evaluate_topn(
        model_predict_fn=lambda uid: recommender.recommend(user_id=uid, k=10),
        test_df=test_df,
        train_df=train_df,
        k=10,
        rating_threshold=4.0
    )

    print("\n" + "-" * 70)
    print("KẾT QUẢ TRUNG BÌNH TOÀN BỘ TEST SET")
    print("-" * 70)

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    print("\n[7] Lưu kết quả...")

    save_metrics(
        model_name="WeightedRatingRecommender",
        metrics=metrics
    )

    print("\nHoàn thành!")


if __name__ == "__main__":
    main()