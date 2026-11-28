"""
cf_user_user.py
---------------
User-Based Collaborative Filtering.

Các bước:
1. Load dữ liệu MovieLens.
2. Chia dữ liệu thành TRAIN / TEST.
3. Xây dựng User-Item Matrix (dạng sparse).
4. Tính Cosine Similarity giữa các user (tính theo yêu cầu, có cache).
5. Tìm những user tương đồng.
6. Dự đoán điểm cho các phim chưa xem.
7. Loại bỏ những phim user đã xem trong TRAIN.
- Hiển thị dữ liệu TRAIN & TEST của user ví dụ.
- Hiển thị Top-10 phim được đề xuất cho user ví dụ.
- Hiển thị các phim được đề xuất mà user thực sự thích (rating >= 4.0).
- Tính Precision@10, Recall@10, F1@10 cho user ví dụ
- Đồng thời đánh giá trung bình trên toàn bộ test set.
9. Lưu kết quả vào results/metrics_comparison.csv.

Đã bổ sung so với bản gốc:
- Hiển thị TRAIN/TEST của user ví dụ (giống simple.py / content_based.py).
- Hiển thị các phim được đề xuất mà user thực sự thích trong TEST.
- Tính Precision@10 / Recall@10 / F1@10 riêng cho user ví dụ.

Tối ưu hiệu năng so với bản gốc (đây là file có nhiều vấn đề hiệu năng
nhất trong 3 file, đặc biệt là mục 2 dưới đây):

1. User-Item Matrix dạng SPARSE (scipy.sparse) thay vì pivot_table dày đặc
   (dense, fill_value=0). Với dữ liệu MovieLens đầy đủ (hàng trăm nghìn user
   x hàng chục nghìn phim), ma trận dense sẽ không đủ RAM; ma trận sparse
   chỉ lưu các giá trị khác 0.

2. **LỖI HIỆU NĂNG NGHIÊM TRỌNG NHẤT của bản gốc**: `recommend()` gọi
   `predict_rating()` cho TỪNG phim ứng viên, và bên trong `predict_rating()`
   lại gọi `get_similar_users()` — tức là tính lại toàn bộ cosine similarity
   + sort + lọc user tương đồng **một lần cho mỗi phim ứng viên**, dù kết
   quả luôn giống nhau cho cùng một user! Với hàng trăm phim ứng viên, đây
   là hàng trăm lần lặp lại một phép tính đáng lẽ chỉ cần làm 1 lần.
   Bản tối ưu chỉ tính user tương đồng **một lần duy nhất** cho mỗi user
   (có cache), rồi tái sử dụng cho toàn bộ các phim ứng viên.

3. Không precompute toàn bộ ma trận similarity n_user x n_user (bản gốc
   `self.user_similarity` / `self.user_similarity_df`) — với dữ liệu lớn
   đây cũng là một vấn đề bộ nhớ O(n_user^2) tương tự vấn đề của
   content_based.py. Thay vào đó, similarity của 1 user với tất cả user
   khác được tính theo yêu cầu (1 hàng, O(n_user) bộ nhớ) và cache lại.

4. `predict_rating()` bản gốc lặp bằng `iterrows()` + tra cứu `.loc` từng
   ô một trong DataFrame — rất chậm. Bản tối ưu tính điểm dự đoán cho
   **toàn bộ phim cùng lúc** bằng đại số ma trận thưa (nhân ma trận
   sparse với vector trọng số similarity), tận dụng đúng độ thưa của dữ
   liệu (chỉ tính trên các ô có rating thực sự).

5. Top-K láng giềng / Top-K phim gợi ý đều dùng `np.argpartition`
   (O(n) thay vì sort toàn bộ O(n log n)).
"""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    load_data,
    train_test_split_by_user,
    evaluate_topn,
    precision_recall_f1_at_k,
    save_metrics
)


# =========================================================
# 1. USER-BASED COLLABORATIVE FILTERING
# =========================================================
class UserBasedCF:

    def __init__(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        n_neighbors: int = 20
    ):
        """
        Parameters
        ----------
        ratings:
            Dữ liệu TRAIN.

        movies:
            Thông tin phim.

        n_neighbors:
            Số lượng user tương đồng được sử dụng
            để tạo recommendation.
        """

        self.ratings = ratings.copy()
        self.movies = movies.copy()
        self.n_neighbors = n_neighbors

        # -------------------------------------------------
        # 1. Tạo User-Item Matrix dạng SPARSE
        # (thay vì pivot_table dense — tránh tốn RAM O(n_user * n_movie)
        # khi dữ liệu lớn, trong khi thực tế ma trận rating rất thưa)
        # -------------------------------------------------
        print("\n[UserCF] Đang tạo User-Item Matrix (sparse)...")

        self.user_ids = np.sort(self.ratings["userId"].unique())
        self.movie_ids = np.sort(self.ratings["movieId"].unique())

        self._user_id_to_row = {
            uid: i for i, uid in enumerate(self.user_ids)
        }
        self._movie_id_to_col = {
            mid: i for i, mid in enumerate(self.movie_ids)
        }

        rows = self.ratings["userId"].map(self._user_id_to_row).to_numpy()
        cols = self.ratings["movieId"].map(self._movie_id_to_col).to_numpy()
        vals = self.ratings["rating"].to_numpy(dtype=float)

        self.user_item_sparse = csr_matrix(
            (vals, (rows, cols)),
            shape=(len(self.user_ids), len(self.movie_ids))
        )

        print(
            "[UserCF] User-Item Matrix:",
            self.user_item_sparse.shape,
            f"(density={self.user_item_sparse.nnz / (self.user_item_sparse.shape[0] * self.user_item_sparse.shape[1]):.4%})"
        )

        # -------------------------------------------------
        # 2. Similarity giữa các user: KHÔNG precompute toàn bộ ma trận
        # n_user x n_user (rất tốn RAM với dữ liệu lớn). Similarity của
        # một user với tất cả user khác chỉ được tính khi cần và cache
        # lại (xem _get_all_similarities()).
        # -------------------------------------------------

        # -------------------------------------------------
        # 3. Danh sách phim user đã xem (và vị trí cột tương ứng,
        # để loại bỏ nhanh khi recommend mà không cần isin()/lặp)
        # -------------------------------------------------
        self.user_seen = (
            self.ratings
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

        self.user_seen_indices = {
            uid: np.fromiter(
                (
                    self._movie_id_to_col[m]
                    for m in movie_ids
                    if m in self._movie_id_to_col
                ),
                dtype=np.int64
            )
            for uid, movie_ids in self.user_seen.items()
        }

    # =====================================================
    # Lấy Top-K theo điểm số bằng argpartition (O(n) thay vì
    # sort toàn bộ mảng O(n log n)). Tự động loại các mục -inf
    # (đánh dấu "không hợp lệ" / đã bị loại) khỏi kết quả.
    # =====================================================
    def _top_k_indices(self, scores: np.ndarray, k: int) -> np.ndarray:
        n = len(scores)
        k_eff = min(k, n)

        if k_eff <= 0:
            return np.array([], dtype=np.int64)

        if k_eff >= n:
            candidate = np.arange(n)
        else:
            candidate = np.argpartition(scores, -k_eff)[-k_eff:]

        order = np.argsort(scores[candidate])[::-1]
        top_indices = candidate[order]

        if top_indices.size and not np.isfinite(scores[top_indices[-1]]):
            top_indices = top_indices[np.isfinite(scores[top_indices])]

        return top_indices

    # =====================================================
    # Similarity của 1 user với toàn bộ user khác (có cache)
    # =====================================================
    def _get_all_similarities(self, user_id: int):
        return self._get_all_similarities_cached(user_id)

    @lru_cache(maxsize=None)
    def _get_all_similarities_cached(self, user_id: int):
        row_idx = self._user_id_to_row.get(user_id)

        if row_idx is None:
            return None

        user_vector = self.user_item_sparse[row_idx]

        sims = cosine_similarity(
            user_vector,
            self.user_item_sparse
        ).flatten()

        sims[row_idx] = -np.inf  # loại chính user này

        return sims

    # =====================================================
    # Top-N láng giềng (vị trí hàng + trọng số similarity), dùng nội bộ
    # bởi recommend()/recommend_with_details()/predict_rating() để
    # tránh phải build DataFrame mỗi lần.
    # =====================================================
    def _top_neighbors(self, user_id: int, n_neighbors: int):
        sims = self._get_all_similarities(user_id)

        if sims is None:
            return np.array([], dtype=np.int64), np.array([], dtype=float)

        top_idx = self._top_k_indices(sims, n_neighbors)

        # Chỉ giữ similarity dương, giống điều kiện lọc của bản gốc
        top_idx = top_idx[sims[top_idx] > 0]

        return top_idx, sims[top_idx]

    # =====================================================
    # 2. TÌM USER TƯƠNG ĐỒNG (API công khai, trả về DataFrame)
    # =====================================================
    def get_similar_users(
        self,
        user_id: int,
        n_neighbors: int = None
    ):
        """
        Tìm những user có sở thích tương đồng với user_id.

        Trả về DataFrame gồm:
        userId
        similarity
        """

        if n_neighbors is None:
            n_neighbors = self.n_neighbors

        top_idx, sims = self._top_neighbors(user_id, n_neighbors)

        if top_idx.size == 0:
            return pd.DataFrame(columns=["userId", "similarity"])

        return pd.DataFrame({
            "userId": self.user_ids[top_idx],
            "similarity": sims
        })

    # =====================================================
    # Dự đoán rating cho TOÀN BỘ phim cùng lúc (vector hóa).
    #
    # numerator[m]   = Σ similarity(u,v) * rating(v,m)
    # denominator[m] = Σ |similarity(u,v)|   (chỉ tính những v đã rate m)
    #
    # Cả 2 được tính bằng nhân ma trận thưa, tận dụng đúng độ thưa của
    # dữ liệu — thay vì lặp Python qua từng (user tương đồng, phim).
    # =====================================================
    def _predict_all(
        self,
        neighbor_rows: np.ndarray,
        weights: np.ndarray
    ) -> np.ndarray:

        neighbor_matrix = self.user_item_sparse[neighbor_rows]

        numerator = neighbor_matrix.T.dot(weights)

        # Mặt nạ "đã rate" (mọi giá trị khác 0 -> 1), để tính đúng
        # denominator chỉ trên những user tương đồng đã rate từng phim.
        rated_mask = neighbor_matrix.copy()
        rated_mask.data = np.ones_like(rated_mask.data)

        denominator = rated_mask.T.dot(np.abs(weights))

        predicted = np.zeros_like(numerator)
        valid = denominator > 0
        predicted[valid] = numerator[valid] / denominator[valid]

        return predicted

    # =====================================================
    # 3. DỰ ĐOÁN RATING (giữ API cũ, dùng lại cache + vector hóa)
    # =====================================================
    def predict_rating(
        self,
        user_id: int,
        movie_id: int
    ):
        """
        Dự đoán rating của user cho một movie.

        Công thức:

        predicted_rating =
            Σ(similarity(u,v) * rating(v,m))
            /
            Σ|similarity(u,v)|

        Chỉ sử dụng những user tương đồng
        đã rating movie đó.
        """

        col_idx = self._movie_id_to_col.get(movie_id)
        if col_idx is None:
            return 0.0

        neighbor_rows, weights = self._top_neighbors(
            user_id, self.n_neighbors
        )

        if neighbor_rows.size == 0:
            return 0.0

        neighbor_ratings = self.user_item_sparse[
            neighbor_rows, col_idx
        ].toarray().flatten()

        rated = neighbor_ratings > 0
        if not rated.any():
            return 0.0

        denominator = np.abs(weights[rated]).sum()
        if denominator == 0:
            return 0.0

        numerator = (weights[rated] * neighbor_ratings[rated]).sum()

        return float(numerator / denominator)

    # =====================================================
    # API công khai: predicted rating cho TOÀN BỘ phim mà ít nhất
    # một user tương đồng đã rate (predicted_rating > 0), tính vector
    # hóa một lần duy nhất. Dùng bởi các model khác (vd.
    # HybridRecommender) để tránh phải gọi predict_rating() lặp lại
    # cho từng phim ứng viên — đây chính là điểm chậm nhất của cách
    # tiếp cận cũ.
    # =====================================================
    def get_predicted_ratings(self, user_id: int) -> dict:
        neighbor_rows, weights = self._top_neighbors(
            user_id, self.n_neighbors
        )

        if neighbor_rows.size == 0:
            return {}

        predicted = self._predict_all(neighbor_rows, weights)
        mask = predicted > 0

        if not mask.any():
            return {}

        return dict(
            zip(
                self.movie_ids[mask].tolist(),
                predicted[mask].tolist()
            )
        )

    # =====================================================
    # 4. RECOMMEND
    # =====================================================
    def recommend(
        self,
        user_id: int,
        k: int = 10
    ):
        """
        Đưa ra Top-K phim cho user.

        Các phim user đã xem trong TRAIN
        sẽ được loại bỏ.
        """

        neighbor_rows, weights = self._top_neighbors(
            user_id, self.n_neighbors
        )

        if neighbor_rows.size == 0:
            return []

        predicted = self._predict_all(neighbor_rows, weights)

        seen_idx = self.user_seen_indices.get(user_id)
        if seen_idx is not None and seen_idx.size:
            predicted[seen_idx] = -np.inf

        top_indices = self._top_k_indices(predicted, k)
        # Giống bản gốc: chỉ giữ những phim có predicted rating > 0
        top_indices = top_indices[predicted[top_indices] > 0]

        return self.movie_ids[top_indices].tolist()

    # =====================================================
    # 5. RECOMMEND WITH DETAILS
    # =====================================================
    def recommend_with_details(
        self,
        user_id: int,
        k: int = 10
    ):
        """
        Trả về thông tin chi tiết:

        movieId
        title
        genres
        predicted_rating
        """

        neighbor_rows, weights = self._top_neighbors(
            user_id, self.n_neighbors
        )

        if neighbor_rows.size == 0:
            return pd.DataFrame(
                columns=["movieId", "title", "genres", "predicted_rating"]
            )

        predicted = self._predict_all(neighbor_rows, weights)

        seen_idx = self.user_seen_indices.get(user_id)
        if seen_idx is not None and seen_idx.size:
            predicted[seen_idx] = -np.inf

        top_indices = self._top_k_indices(predicted, k)
        top_indices = top_indices[predicted[top_indices] > 0]

        if top_indices.size == 0:
            return pd.DataFrame(
                columns=["movieId", "title", "genres", "predicted_rating"]
            )

        result = pd.DataFrame({
            "movieId": self.movie_ids[top_indices],
            "predicted_rating": predicted[top_indices]
        })

        result = result.merge(
            self.movies,
            on="movieId",
            how="left"
        )

        return result[
            [
                "movieId",
                "title",
                "genres",
                "predicted_rating"
            ]
        ]


# =========================================================
# 6. HIỂN THỊ TRAIN / TEST CỦA USER (bổ sung, giống simple.py)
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
# 7. MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser(description="Simple Recommendation - Weighted Rating")
    parser.add_argument("--user", type=int, default=None, help="ID của User cần tra cứu")
    args = parser.parse_args()

    print("=" * 60)
    print("USER-BASED COLLABORATIVE FILTERING")
    print("COSINE SIMILARITY")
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
    # Bước 3: Xây dựng User-Based CF
    # -----------------------------------------------------
    print("\n[3] Xây dựng User-Based CF...")

    recommender = UserBasedCF(
        ratings=train_df,
        movies=movies,
        n_neighbors=20
    )

    # -----------------------------------------------------
    # Bước 4: Chọn user để test
    # -----------------------------------------------------
    example_user = test_df["userId"].iloc[0]

    print(f"\n[4] User đang test: {example_user}")

    # -----------------------------------------------------
    # Bước 5: Tìm user tương đồng
    # -----------------------------------------------------
    print("\n[5] Những user tương đồng:")

    similar_users = recommender.get_similar_users(
        example_user,
        n_neighbors=10
    )

    print(similar_users.to_string(index=False))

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

    print("\nMovie IDs được gợi ý:")
    print(recommendations)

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
    # Bước 7: Recommendation details
    # -----------------------------------------------------
    print("\nChi tiết gợi ý:")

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
    # Bước 8: Evaluation
    # -----------------------------------------------------
    print("\n[7] Đánh giá model...")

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
    # Bước 9: Save metrics
    # -----------------------------------------------------
    print("\n[8] Lưu kết quả...")

    save_metrics(
        model_name="UserBasedCF",
        metrics=metrics
    )

    print("\nHoàn thành!")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()