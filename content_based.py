"""
content_based.py
----------------
Content-Based Recommendation sử dụng:

1. TF-IDF để biểu diễn đặc trưng thể loại phim.
2. Cosine Similarity để tính độ tương đồng giữa các phim.
3. Xây dựng user profile dựa trên những phim user đã đánh giá cao.
4. Tính điểm tương đồng giữa user profile và các phim.
5. Loại bỏ những phim user đã xem trong TRAIN.
- Hiển thị dữ liệu TRAIN & TEST của user ví dụ.
- Hiển thị Top-10 phim được đề xuất cho user ví dụ.
- Hiển thị các phim được đề xuất mà user thực sự thích (rating >= 4.0).
- Tính Precision@10, Recall@10, F1@10 cho user ví dụ
- Đồng thời đánh giá trung bình trên toàn bộ test set.

Đã bổ sung so với bản gốc:
- Hiển thị TRAIN/TEST của user ví dụ (giống simple.py) để dễ đối chiếu.
- Hiển thị các phim được đề xuất mà user thực sự thích trong TEST.
- Tính Precision@10 / Recall@10 / F1@10 riêng cho user ví dụ (không chỉ
  trung bình toàn bộ test set như bản gốc).

Tối ưu hiệu năng so với bản gốc:
- build_user_profile(): không còn lặp bằng iterrows() (rất chậm trên
  DataFrame lớn). Toàn bộ phép nhân TF-IDF vector với rating và cộng dồn
  được vector hóa bằng đại số ma trận thưa (sparse) một lần duy nhất.
- Không precompute toàn bộ ma trận similarity n_phim x n_phim nữa (bản gốc
  tốn O(n^2) bộ nhớ — với vài chục nghìn phim sẽ không đủ RAM). Thay vào đó,
  similar_movies() chỉ tính 1 hàng similarity theo yêu cầu (O(n) thời gian,
  O(n) bộ nhớ).
- Lấy Top-K bằng np.argpartition thay vì sort toàn bộ mảng điểm số
  (O(n) thay vì O(n log n)), chỉ sort k phần tử cuối cùng.
- Cache điểm số theo user_id (lru_cache) để recommend() và
  recommend_with_details() không phải tính lại cosine similarity 2 lần
  cho cùng một user, và evaluate_topn không tính lại nếu gọi trùng user.
- Tiền tính sẵn vị trí (index trong ma trận) các phim mỗi user đã xem,
  thay vì gọi isin()/lặp Python mỗi lần recommend().
"""

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    load_data,
    train_test_split_by_user,
    evaluate_topn,
    precision_recall_f1_at_k,
    save_metrics
)


# =========================================================
# 1. CONTENT-BASED RECOMMENDER
# =========================================================
class ContentBasedRecommender:

    def __init__(
        self,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        rating_threshold: float = 4.0
    ):
        """
        Parameters
        ----------
        ratings:
            Dữ liệu TRAIN.

        movies:
            Thông tin phim gồm movieId, title, genres.

        rating_threshold:
            Chỉ những phim user đánh giá >= ngưỡng này
            mới được xem là phim user thích.
        """

        self.ratings = ratings.copy()
        self.movies = movies.copy().reset_index(drop=True)
        self.rating_threshold = rating_threshold

        # -------------------------------------------------
        # Chuẩn hóa dữ liệu genres
        # -------------------------------------------------
        self.movies["genres"] = (
            self.movies["genres"]
            .fillna("")
            .str.replace("|", " ", regex=False)
        )

        # -------------------------------------------------
        # 2. TF-IDF
        # -------------------------------------------------
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b"
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.movies["genres"]
        )

        print(
            f"[ContentBased] TF-IDF matrix: "
            f"{self.tfidf_matrix.shape}"
        )

        # -------------------------------------------------
        # 3. Mapping movieId -> vị trí (index) trong tfidf_matrix
        # (Không precompute ma trận similarity n x n đầy đủ nữa —
        # với dữ liệu lớn sẽ tốn quá nhiều RAM. Similarity được
        # tính theo yêu cầu, xem similar_movies() / recommend().)
        # -------------------------------------------------
        self.movie_id_to_index = pd.Series(
            self.movies.index,
            index=self.movies["movieId"]
        ).drop_duplicates()

        self._movie_ids_array = self.movies["movieId"].to_numpy()
        self._n_movies = len(self.movies)

        # -------------------------------------------------
        # 4. Danh sách phim user đã xem (trong TRAIN)
        # -------------------------------------------------
        self.user_seen = (
            self.ratings
            .groupby("userId")["movieId"]
            .apply(set)
            .to_dict()
        )

        # Tiền tính vị trí (index trong ma trận) các phim đã xem của
        # từng user, để việc loại phim đã xem trong recommend() chỉ
        # cần indexing numpy thay vì isin()/lặp Python mỗi lần gọi.
        movie_id_to_idx_map = self.movie_id_to_index.to_dict()
        self.user_seen_indices = {
            uid: np.fromiter(
                (
                    movie_id_to_idx_map[m]
                    for m in movie_ids
                    if m in movie_id_to_idx_map
                ),
                dtype=np.int64
            )
            for uid, movie_ids in self.user_seen.items()
        }

    # =====================================================
    # 5. TÌM PHIM TƯƠNG TỰ (tính similarity theo yêu cầu)
    # =====================================================
    @lru_cache(maxsize=None)
    def similar_movies(self, movie_id: int, k: int = 10):
        """
        Tìm k phim có nội dung/thể loại tương tự movie_id.
        """

        if movie_id not in self.movie_id_to_index:
            return pd.DataFrame()

        movie_index = self.movie_id_to_index[movie_id]

        # Chỉ tính similarity của 1 phim với toàn bộ phim còn lại
        # (O(n) thời gian/bộ nhớ, không cần ma trận n x n đầy đủ).
        sim_scores = cosine_similarity(
            self.tfidf_matrix[movie_index],
            self.tfidf_matrix
        ).flatten()

        # Loại chính phim đang xét
        sim_scores = sim_scores.copy()
        sim_scores[movie_index] = -np.inf

        top_indices = self._top_k_indices(sim_scores, k)

        result = self.movies.iloc[top_indices].copy()
        result["similarity"] = sim_scores[top_indices]

        return result[
            ["movieId", "title", "genres", "similarity"]
        ]

    # =====================================================
    # 6. TẠO USER PROFILE (vector hóa, không lặp Python)
    # =====================================================
    def build_user_profile(self, user_id: int):
        """
        Tạo profile sở thích của user.

        Profile được xây dựng từ những phim mà user
        đánh giá >= rating_threshold.

        Mỗi phim được biểu diễn bằng vector TF-IDF.
        Vector phim được nhân với rating của user, sau đó lấy
        trung bình có trọng số để tạo user profile.
        """

        user_ratings = self.ratings[
            self.ratings["userId"] == user_id
        ]

        # Chỉ lấy những phim user thích, và phải có trong tập movies
        liked_movies = user_ratings[
            (user_ratings["rating"] >= self.rating_threshold)
            & (user_ratings["movieId"].isin(self.movie_id_to_index.index))
        ]

        if liked_movies.empty:
            return None

        indices = self.movie_id_to_index.loc[
            liked_movies["movieId"]
        ].to_numpy()
        weights = liked_movies["rating"].to_numpy(dtype=float)

        total_weight = weights.sum()
        if total_weight == 0:
            return None

        # Nhân từng vector TF-IDF với rating tương ứng rồi cộng dồn —
        # thực hiện bằng đại số ma trận thưa một lần, thay vì vòng lặp
        # Python + cộng dồn sparse matrix từng dòng như bản gốc.
        weighted_vectors = self.tfidf_matrix[indices].multiply(
            weights.reshape(-1, 1)
        )
        profile = np.asarray(weighted_vectors.sum(axis=0))
        profile = profile / total_weight

        return profile

    # =====================================================
    # 7. TÍNH ĐIỂM TƯƠNG ĐỒNG CHO USER (có cache)
    # =====================================================
    def _get_scores(self, user_id: int):
        return self._get_scores_cached(user_id)

    @lru_cache(maxsize=None)
    def _get_scores_cached(self, user_id: int):
        """
        Trả về mảng similarity giữa user profile và toàn bộ phim,
        hoặc None nếu user không có profile (chưa thích phim nào).

        Được cache theo user_id để recommend() và
        recommend_with_details() (hoặc evaluate_topn gọi lặp lại
        cùng user) không phải tính lại cosine similarity.
        """
        profile = self.build_user_profile(user_id)

        if profile is None:
            return None

        scores = cosine_similarity(
            profile,
            self.tfidf_matrix
        ).flatten()

        return scores

    # =====================================================
    # API công khai: lấy vector điểm số (đã cache) giữa user profile
    # và toàn bộ phim trong self.movies (cùng thứ tự). Dùng bởi các
    # model khác (vd. HybridRecommender) để tái sử dụng cache thay vì
    # tự tính lại cosine similarity.
    # =====================================================
    def get_score_vector(self, user_id: int):
        """
        Trả về mảng similarity giữa user profile và toàn bộ phim
        (thứ tự khớp với self.movies), hoặc None nếu user chưa có
        profile (chưa đánh giá cao phim nào).
        """
        return self._get_scores(user_id)

    # =====================================================
    # Lấy Top-K theo điểm số bằng argpartition (O(n) thay vì
    # sort toàn bộ mảng O(n log n))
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

        # Chỉ sort k phần tử được chọn, không sort toàn bộ mảng
        order = np.argsort(scores[candidate])[::-1]
        top_indices = candidate[order]

        # Những phim đã bị loại (đã xem / chính nó) được đánh dấu -inf.
        # Nếu k lớn hơn số phim còn hợp lệ, argpartition vẫn có thể chọn
        # nhầm các mục -inf này vào top-k — loại chúng ra ở đây để không
        # bao giờ trả về phim đã bị loại.
        if top_indices.size and not np.isfinite(scores[top_indices[-1]]):
            top_indices = top_indices[np.isfinite(scores[top_indices])]

        return top_indices

    # =====================================================
    # 8. GỢI Ý PHIM CHO USER
    # =====================================================
    def recommend(self, user_id: int, k: int = 10):
        """
        Đưa ra Top-K phim gợi ý cho user.
        """

        scores = self._get_scores(user_id)

        if scores is None:
            return []

        seen_idx = self.user_seen_indices.get(user_id)
        if seen_idx is not None and len(seen_idx):
            scores = scores.copy()
            scores[seen_idx] = -np.inf

        top_indices = self._top_k_indices(scores, k)

        return self._movie_ids_array[top_indices].tolist()

    # =====================================================
    # 9. GỢI Ý KÈM THÔNG TIN
    # =====================================================
    def recommend_with_details(
        self,
        user_id: int,
        k: int = 10
    ):
        """
        Trả về DataFrame chứa:
        movieId
        title
        genres
        similarity_score
        """

        scores = self._get_scores(user_id)

        if scores is None:
            return pd.DataFrame(
                columns=["movieId", "title", "genres", "similarity_score"]
            )

        seen_idx = self.user_seen_indices.get(user_id)
        if seen_idx is not None and len(seen_idx):
            scores = scores.copy()
            scores[seen_idx] = -np.inf

        top_indices = self._top_k_indices(scores, k)

        result = self.movies.iloc[top_indices].copy()
        result["similarity_score"] = scores[top_indices]

        return result[
            [
                "movieId",
                "title",
                "genres",
                "similarity_score"
            ]
        ]


# =========================================================
# 10. HIỂN THỊ TRAIN / TEST CỦA USER (bổ sung, giống simple.py)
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
# 11. MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser(description="Simple Recommendation - Weighted Rating")
    parser.add_argument("--user", type=int, default=None, help="ID của User cần tra cứu")
    args = parser.parse_args()

    print("=" * 60)
    print("CONTENT-BASED RECOMMENDER")
    print("TF-IDF + COSINE SIMILARITY")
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
    # Bước 3: Xây dựng Content-Based Model
    # -----------------------------------------------------
    print("\n[3] Xây dựng Content-Based Recommender...")

    recommender = ContentBasedRecommender(
        ratings=train_df,
        movies=movies,
        rating_threshold=4.0
    )

    # -----------------------------------------------------
    # Bước 4: Tìm phim tương tự
    # -----------------------------------------------------
    print("\n[4] Thử tìm phim tương tự...")

    example_movie = movies["movieId"].iloc[0]

    movie_title = movies.loc[
        movies["movieId"] == example_movie,
        "title"
    ].iloc[0]

    print(f"Movie: {movie_title}")

    similar = recommender.similar_movies(
        movie_id=example_movie,
        k=5
    )

    print("\nCác phim tương tự:")
    print(similar.to_string(index=False))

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

    print("\nMovie IDs:")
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
    # Bước 6: Hiển thị chi tiết Top-10
    # -----------------------------------------------------
    print("\nChi tiết gợi ý:")

    details = recommender.recommend_with_details(
        user_id=example_user,
        k=10
    )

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
    # Bước 7: Đánh giá trung bình toàn bộ test set
    # -----------------------------------------------------
    print("\n[6] Đánh giá model...")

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
        print(
            f"{metric_name}: {value:.4f}"
        )

    # -----------------------------------------------------
    # Bước 8: Lưu kết quả
    # -----------------------------------------------------
    print("\n[7] Lưu kết quả...")

    save_metrics(
        model_name="ContentBased_TFIDF",
        metrics=metrics
    )

    print("\nHoàn thành!")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()