"""
hybrid.py
---------
Hybrid Recommendation System.

Kết hợp:

1. Content-Based Filtering
   - TF-IDF
   - Cosine Similarity

2. User-Based Collaborative Filtering
   - User-Item Matrix
   - Cosine Similarity giữa các user

Phương pháp kết hợp:
    Weighted Hybrid

Công thức:

    Hybrid Score =
        alpha * Content Score
        + (1 - alpha) * CF Score

Các score được chuẩn hóa về [0, 1]
trước khi kết hợp.

- Loại bỏ những phim user đã xem trong TRAIN.
- Hiển thị dữ liệu TRAIN & TEST của user ví dụ.
- Hiển thị Top-10 phim được đề xuất cho user ví dụ.
- Hiển thị các phim được đề xuất mà user thực sự thích (rating >= 4.0).
- Tính Precision@10, Recall@10, F1@10 cho user ví dụ
- Đồng thời đánh giá trung bình trên toàn bộ test set.
- Lưu kết quả vào results/metrics_comparison.csv.

Đã bổ sung so với bản gốc:
- Hiển thị TRAIN/TEST của user ví dụ (giống 3 file model kia).
- Hiển thị các phim được đề xuất mà user thực sự thích trong TEST.
- Tính Precision@10 / Recall@10 / F1@10 riêng cho user ví dụ.

Tối ưu hiệu năng so với bản gốc:

1. `get_cf_scores()` bản gốc lặp qua TỪNG phim ứng viên và gọi
   `cf_model.predict_rating()` riêng cho từng phim — với các model
   `content_based.py` / `cf_user_user.py` đã tối ưu ở các bước trước,
   bản thân predict_rating() không còn phải tính lại similarity mỗi
   lần, nhưng gọi hàng trăm lần vẫn có overhead. Giờ dùng thẳng
   `cf_model.get_predicted_ratings()` — tính predicted rating cho
   TOÀN BỘ phim cùng lúc bằng đại số ma trận thưa, chỉ 1 lần gọi.

2. `get_content_scores()` bản gốc tự import `cosine_similarity` và
   tính lại similarity giữa user profile và tfidf_matrix — trong khi
   `content_model` đã tính và cache sẵn giá trị này. Giờ dùng thẳng
   `content_model.get_score_vector()` để tái sử dụng cache.

3. **Tránh tính trùng lặp giữa recommend() và recommend_with_details()**:
   bản gốc, mỗi khi gọi `recommend_with_details()`, tính lại toàn bộ
   content score + cf score + hybrid score từ đầu (dù `recommend()`
   có thể vừa mới tính xong cho cùng user). Giờ toàn bộ bộ ba
   (content_scores, cf_scores, hybrid_scores) được cache theo user_id
   — chỉ tính một lần, tái sử dụng cho mọi lệnh gọi sau.

4. Lấy Top-K bằng `np.argpartition` (numpy) thay vì
   `sorted(dict.items(), ...)` (Python) — nhanh hơn đáng kể khi số
   phim ứng viên lớn (content score luôn phủ toàn bộ catalog phim).

5. `normalize_scores()` vector hóa hoàn toàn bằng numpy thay vì dict
   comprehension tính từng phần tử.
"""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from content_based import ContentBasedRecommender
from cf_user_user import UserBasedCF

from utils import (
    load_data,
    train_test_split_by_user,
    evaluate_topn,
    precision_recall_f1_at_k,
    save_metrics
)


# =========================================================
# 1. HYBRID RECOMMENDER
# =========================================================
class HybridRecommender:

    def __init__(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        alpha: float = 0.5,
        n_neighbors: int = 20,
        rating_threshold: float = 4.0
    ):
        """
        Parameters
        ----------
        ratings:
            Dữ liệu TRAIN.

        movies:
            Thông tin phim.

        alpha:
            Trọng số của Content-Based.

            alpha = 1.0
                -> chỉ Content-Based

            alpha = 0.0
                -> chỉ Collaborative Filtering

            alpha = 0.5
                -> kết hợp 50% Content + 50% CF

        n_neighbors:
            Số user tương đồng sử dụng trong User-Based CF.

        rating_threshold:
            Ngưỡng rating để xác định phim user thích.
        """

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                "alpha phải nằm trong khoảng [0, 1]"
            )

        self.ratings = ratings.copy()
        self.movies = movies.copy()
        self.alpha = alpha

        # -------------------------------------------------
        # Content-Based
        # -------------------------------------------------
        print("\n[Hybrid] Khởi tạo Content-Based...")

        self.content_model = ContentBasedRecommender(
            ratings=ratings,
            movies=movies,
            rating_threshold=rating_threshold
        )

        # -------------------------------------------------
        # User-Based CF
        # -------------------------------------------------
        print("\n[Hybrid] Khởi tạo User-Based CF...")

        self.cf_model = UserBasedCF(
            ratings=ratings,
            movies=movies,
            n_neighbors=n_neighbors
        )

        # -------------------------------------------------
        # Danh sách phim user đã xem
        # -------------------------------------------------
        self.user_seen = (
            ratings
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

    # =====================================================
    # 2. CONTENT-BASED SCORES
    # =====================================================
    def get_content_scores(self, user_id: int) -> dict:
        """
        Content-Based score cho toàn bộ phim, tái sử dụng vector
        similarity đã được content_model tính và cache sẵn.

        Returns
        -------
        dict: {movieId: score}
        """

        scores = self.content_model.get_score_vector(user_id)

        if scores is None:
            return {}

        movie_ids = self.content_model.movies["movieId"].to_numpy()

        return dict(zip(movie_ids.tolist(), scores.tolist()))

    # =====================================================
    # 3. CF SCORES
    # =====================================================
    def get_cf_scores(self, user_id: int) -> dict:
        """
        Predicted rating từ User-Based CF cho các phim mà ít nhất
        một user tương đồng đã rate, loại phim user đã xem — tính
        vector hóa 1 lần cho toàn bộ phim (xem get_predicted_ratings
        trong cf_user_user.py) thay vì lặp predict_rating() cho từng
        phim ứng viên như bản gốc.

        Returns
        -------
        dict: {movieId: predicted_rating}
        """

        predicted = self.cf_model.get_predicted_ratings(user_id)

        if not predicted:
            return {}

        seen_movies = self.user_seen.get(user_id, set())

        if seen_movies:
            predicted = {
                movie_id: score
                for movie_id, score in predicted.items()
                if movie_id not in seen_movies
            }

        return predicted

    # =====================================================
    # 4. NORMALIZE SCORE
    # =====================================================
    @staticmethod
    def normalize_scores(scores: dict) -> dict:
        """
        Min-Max normalization:

            normalized = (x - min) / (max - min)

        Đưa score về khoảng [0, 1]. Vector hóa bằng numpy thay vì
        tính từng phần tử bằng dict comprehension.
        """

        if not scores:
            return {}

        movie_ids = list(scores.keys())
        values = np.fromiter(
            scores.values(), dtype=float, count=len(movie_ids)
        )

        min_value = values.min()
        max_value = values.max()

        if max_value == min_value:
            normalized = np.ones_like(values)
        else:
            normalized = (values - min_value) / (max_value - min_value)

        return dict(zip(movie_ids, normalized.tolist()))

    # =====================================================
    # 5. HYBRID SCORE (tính content + cf + hybrid một lần, có cache)
    # =====================================================
    def _get_all_scores(self, user_id: int):
        return self._get_all_scores_cached(user_id)

    @lru_cache(maxsize=None)
    def _get_all_scores_cached(self, user_id: int):
        """
        Tính content_scores, cf_scores và hybrid_scores (đã chuẩn hóa
        + kết hợp) một lần duy nhất cho mỗi user, cache lại để
        recommend() và recommend_with_details() không phải tính lại.
        """

        content_scores = self.normalize_scores(
            self.get_content_scores(user_id)
        )

        cf_scores = self.normalize_scores(
            self.get_cf_scores(user_id)
        )

        seen_movies = self.user_seen.get(user_id, set())

        candidate_movies = (
            set(content_scores.keys())
            | set(cf_scores.keys())
        ) - seen_movies

        hybrid_scores = {
            movie_id: (
                self.alpha * content_scores.get(movie_id, 0.0)
                + (1 - self.alpha) * cf_scores.get(movie_id, 0.0)
            )
            for movie_id in candidate_movies
        }

        return content_scores, cf_scores, hybrid_scores

    def get_hybrid_scores(self, user_id: int) -> dict:
        """
        Kết hợp Content-Based và User-Based CF.

        Hybrid Score = alpha * Content Score + (1 - alpha) * CF Score
        """
        _, _, hybrid_scores = self._get_all_scores(user_id)
        return hybrid_scores

    # =====================================================
    # Lấy Top-K từ dict {movieId: score} bằng argpartition
    # (O(n) thay vì sort toàn bộ O(n log n))
    # =====================================================
    @staticmethod
    def _top_k_from_dict(scores: dict, k: int):
        if not scores:
            return np.array([], dtype=np.int64), np.array([], dtype=float)

        movie_ids = np.fromiter(
            scores.keys(), dtype=np.int64, count=len(scores)
        )
        values = np.fromiter(
            scores.values(), dtype=float, count=len(scores)
        )

        n = len(values)
        k_eff = min(k, n)

        if k_eff <= 0:
            return np.array([], dtype=np.int64), np.array([], dtype=float)

        if k_eff >= n:
            order = np.argsort(values)[::-1]
        else:
            part = np.argpartition(values, -k_eff)[-k_eff:]
            order = part[np.argsort(values[part])[::-1]]

        return movie_ids[order], values[order]

    # =====================================================
    # 6. RECOMMEND
    # =====================================================
    def recommend(self, user_id: int, k: int = 10):
        """
        Đưa ra Top-K recommendation.
        """

        hybrid_scores = self.get_hybrid_scores(user_id)

        top_movie_ids, _ = self._top_k_from_dict(hybrid_scores, k)

        return top_movie_ids.tolist()

    # =====================================================
    # 7. RECOMMEND WITH DETAILS
    # =====================================================
    def recommend_with_details(self, user_id: int, k: int = 10):
        """
        Trả về thông tin chi tiết:

        movieId
        title
        genres
        content_score
        cf_score
        hybrid_score
        """

        content_scores, cf_scores, hybrid_scores = (
            self._get_all_scores(user_id)
        )

        if not hybrid_scores:
            return pd.DataFrame(
                columns=[
                    "movieId", "title", "genres",
                    "content_score", "cf_score", "hybrid_score"
                ]
            )

        top_movie_ids, top_hybrid = self._top_k_from_dict(
            hybrid_scores, k
        )

        result = pd.DataFrame({
            "movieId": top_movie_ids,
            "hybrid_score": top_hybrid,
            "content_score": [
                content_scores.get(mid, 0.0) for mid in top_movie_ids
            ],
            "cf_score": [
                cf_scores.get(mid, 0.0) for mid in top_movie_ids
            ],
        })

        result = result.merge(
            self.movies[["movieId", "title", "genres"]],
            on="movieId",
            how="left"
        )

        return result[
            [
                "movieId",
                "title",
                "genres",
                "content_score",
                "cf_score",
                "hybrid_score"
            ]
        ]


# =========================================================
# 8. HIỂN THỊ TRAIN / TEST CỦA USER (bổ sung, giống 3 file kia)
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
    Lấy và xử lý dữ liệu TRAIN & TEST của User ví dụ, đồng thời
    tính Precision/Recall/F1@k cho user đó.
    """
    user_train = train_df[train_df["userId"] == user_id].merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    ).sort_values(by="rating", ascending=False)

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


# =========================================================
# 9. MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser(description="Simple Recommendation - Weighted Rating")
    parser.add_argument("--user", type=int, default=None, help="ID của User cần tra cứu")
    args = parser.parse_args()
    
    print("=" * 60)
    print("HYBRID RECOMMENDATION SYSTEM")
    print("CONTENT-BASED + USER-BASED CF")
    print("=" * 60)

    # -----------------------------------------------------
    # Bước 1: Load dữ liệu
    # -----------------------------------------------------
    print("\n[1] Đang load dữ liệu...")

    ratings, movies, tags = load_data()

    print(f"Ratings : {len(ratings)}")
    print(f"Movies  : {len(movies)}")
    print(f"Tags    : {len(tags)}")

    # -----------------------------------------------------
    # Bước 2: Train/Test Split
    # -----------------------------------------------------
    print("\n[2] Chia train/test...")

    train_df, test_df = train_test_split_by_user(
        ratings,
        test_size=0.2,
        min_ratings=5,
        random_state=42
    )

    print(f"Train ratings: {len(train_df)}")
    print(f"Test ratings : {len(test_df)}")

    # -----------------------------------------------------
    # Bước 3: Xây dựng Hybrid
    # -----------------------------------------------------
    print("\n[3] Xây dựng Hybrid Recommender...")

    recommender = HybridRecommender(
        ratings=train_df,
        movies=movies,
        alpha=0.5,
        n_neighbors=20,
        rating_threshold=4.0
    )

    print("\nAlpha =", recommender.alpha)
    print("Content-Based weight =", recommender.alpha)
    print("Collaborative Filtering weight =", 1 - recommender.alpha)

    # -----------------------------------------------------
    # Bước 4: Chọn user test
    # -----------------------------------------------------
    example_user = test_df["userId"].iloc[0]

    print(f"\n[4] User đang test: {example_user}")

    # -----------------------------------------------------
    # Bước 5: Recommendation + dữ liệu TRAIN/TEST
    # -----------------------------------------------------
    print("\n[5] Đưa ra recommendation...")

    recommendations = recommender.recommend(
        user_id=example_user,
        k=10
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

    print(f"\nTrain {example_user}: {len(user_train)}")

    count_relevant = (user_test["rating"] >= 4.0).sum()
    print(f"Test {example_user}: {count_relevant} / {len(user_test)}")

    # -----------------------------------------------------
    # Bước 6: Chi tiết recommendation
    # -----------------------------------------------------
    print("\nChi tiết recommendation:")

    details = recommender.recommend_with_details(
        user_id=example_user,
        k=10
    )

    if details.empty:
        print("Không tìm được recommendation.")
    else:
        print(details.to_string(index=False))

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
            user_test[["movieId", "rating"]],
            on="movieId",
            how="left"
        )

        print(
            hit_df[["movieId", "title", "rating"]].to_string(index=False)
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

    # -----------------------------------------------------
    # Bước 7: Evaluation
    # -----------------------------------------------------
    print("\n[6] Đánh giá Hybrid Model...")

    metrics = evaluate_topn(
        model_predict_fn=lambda uid:
            recommender.recommend(
                user_id=uid,
                k=10
            ),
        test_df=test_df,
        train_df=train_df,
        k=10,
        rating_threshold=4.0
    )

    print("\n===== KẾT QUẢ TRUNG BÌNH TOÀN BỘ TEST SET =====")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    # -----------------------------------------------------
    # Bước 8: Save
    # -----------------------------------------------------
    print("\n[7] Lưu kết quả...")

    save_metrics(
        model_name="Hybrid_Content_CF",
        metrics=metrics
    )

    print("\nHoàn thành!")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()