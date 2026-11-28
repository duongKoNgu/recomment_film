"""
Streamlit UI for the recommender_project

Run (example):
    pip install -r requirements.txt
    streamlit run app.py

Provides:
- choose model (Simple / Content-based / User-CF / Hybrid)
- pick user from TEST set
- view Top-K recommendations with details
- view user's TRAIN/TEST items and hits
- compute & show per-user and global metrics
- save metrics to results/metrics_comparison.csv
"""

import streamlit as st
import pandas as pd

from utils import load_data, train_test_split_by_user, evaluate_topn, precision_recall_f1_at_k, save_metrics, RESULTS_FILE

from simple import WeightedRatingRecommender
from content_based import ContentBasedRecommender
from cf_user_user import UserBasedCF
from hybrid import HybridRecommender

st.set_page_config(page_title="Recommender System UI", layout="wide")

@st.cache_data
def load_and_split():
    ratings, movies, tags = load_data()
    train_df, test_df = train_test_split_by_user(ratings, test_size=0.2, min_ratings=5, random_state=42)
    return ratings, movies, tags, train_df, test_df

@st.cache_resource
def build_weighted(train_df, movies, min_votes=50):
    return WeightedRatingRecommender(ratings=train_df, movies=movies, min_votes=min_votes)

@st.cache_resource
def build_content(train_df, movies, rating_threshold=4.0):
    return ContentBasedRecommender(ratings=train_df, movies=movies, rating_threshold=rating_threshold)

@st.cache_resource
def build_cf(train_df, movies, n_neighbors=20):
    return UserBasedCF(ratings=train_df, movies=movies, n_neighbors=n_neighbors)

@st.cache_resource
def build_hybrid(train_df, movies, alpha=0.5, n_neighbors=20, rating_threshold=4.0):
    return HybridRecommender(ratings=train_df, movies=movies, alpha=alpha, n_neighbors=n_neighbors, rating_threshold=rating_threshold)


def show_user_split_data(user_id, train_df, test_df, movies, recommendations, k=10, rating_threshold=4.0):
    user_train = train_df[train_df["userId"] == user_id].merge(movies[["movieId", "title", "genres"]], on="movieId", how="left").sort_values(by="rating", ascending=False)
    user_test = test_df[test_df["userId"] == user_id].merge(movies[["movieId", "title", "genres"]], on="movieId", how="left").sort_values(by="rating", ascending=False)
    relevant_test = user_test[user_test["rating"] >= rating_threshold]
    relevant_items = relevant_test["movieId"].tolist()
    recommended_set = set(recommendations)
    relevant_set = set(relevant_items)
    hits = recommended_set.intersection(relevant_set)
    precision, recall, f1 = precision_recall_f1_at_k(recommended_items=recommendations, relevant_items=relevant_items, k=k)
    return {"user_train": user_train, "user_test": user_test, "relevant_items": relevant_items, "hits": hits, "precision": precision, "recall": recall, "f1": f1}


def main():
    st.title("Recommender System - Interactive Explorer")

    ratings, movies, tags, train_df, test_df = load_and_split()

    col1, col2 = st.columns([1, 3])

    with col1:
        st.header("Controls")
        model = st.selectbox("Model", ["WeightedRating", "ContentBased", "UserCF", "Hybrid"])
        k = st.slider("Top-K", min_value=1, max_value=50, value=10)

        if model == "Hybrid":
            alpha = st.slider("alpha (content weight)", 0.0, 1.0, 0.5, 0.05)
            n_neighbors = st.number_input("n_neighbors (CF)", min_value=1, max_value=100, value=20)
        elif model == "UserCF":
            n_neighbors = st.number_input("n_neighbors (CF)", min_value=1, max_value=100, value=20)
        else:
            alpha = None
            n_neighbors = 20

        user_list = sorted(test_df["userId"].unique())
        user = st.selectbox("User (from TEST set)", user_list)

        run = st.button("Show recommendations")
        eval_all = st.button("Compute global metrics (may be slow)")
        save_btn = st.button("Save global metrics to results file")

        st.markdown("---")
        st.write("Data summary:")
        st.write(f"Ratings: {len(ratings)}")
        st.write(f"Train ratings: {len(train_df)}")
        st.write(f"Test ratings: {len(test_df)}")

        if save_btn:
            st.info("Saving last computed global metrics... (press Compute global metrics first)")

    with col2:
        st.header("Results")

        if run:
            with st.spinner("Building model and computing recommendations..."):
                if model == "WeightedRating":
                    rec_model = build_weighted(train_df, movies, min_votes=50)
                elif model == "ContentBased":
                    rec_model = build_content(train_df, movies, rating_threshold=4.0)
                elif model == "UserCF":
                    rec_model = build_cf(train_df, movies, n_neighbors=n_neighbors)
                else:
                    rec_model = build_hybrid(train_df, movies, alpha=alpha, n_neighbors=n_neighbors, rating_threshold=4.0)

                recommendations = rec_model.recommend(user_id=user, k=k)
                details = rec_model.recommend_with_details(user_id=user, k=k)

                eval_data = show_user_split_data(user, train_df, test_df, movies, recommendations, k=k, rating_threshold=4.0)

            st.subheader(f"Top-{k} recommendations for user {user} ({model})")
            if details.empty:
                st.write("No recommendations found.")
            else:
                st.dataframe(details)

            st.subheader("User TRAIN / TEST (top rows)")
            st.write("TRAIN")
            st.dataframe(eval_data["user_train"].head(10))
            st.write("TEST")
            st.dataframe(eval_data["user_test"].head(10))

            st.subheader("Per-user metrics")
            st.write(f"Precision@{k}: {eval_data['precision']:.4f}")
            st.write(f"Recall@{k}:    {eval_data['recall']:.4f}")
            st.write(f"F1@{k}:        {eval_data['f1']:.4f}")

        if eval_all:
            with st.spinner("Evaluating on all users in TEST set..."):
                if model == "WeightedRating":
                    rec_model = build_weighted(train_df, movies, min_votes=50)
                    predict_fn = lambda uid: rec_model.recommend(user_id=uid, k=k)
                    model_label = "WeightedRatingRecommender"
                elif model == "ContentBased":
                    rec_model = build_content(train_df, movies, rating_threshold=4.0)
                    predict_fn = lambda uid: rec_model.recommend(user_id=uid, k=k)
                    model_label = "ContentBased_TFIDF"
                elif model == "UserCF":
                    rec_model = build_cf(train_df, movies, n_neighbors=n_neighbors)
                    predict_fn = lambda uid: rec_model.recommend(user_id=uid, k=k)
                    model_label = "UserBasedCF"
                else:
                    rec_model = build_hybrid(train_df, movies, alpha=alpha, n_neighbors=n_neighbors, rating_threshold=4.0)
                    predict_fn = lambda uid: rec_model.recommend(user_id=uid, k=k)
                    model_label = f"Hybrid_alpha={alpha}"

                metrics = evaluate_topn(model_predict_fn=predict_fn, test_df=test_df, train_df=train_df, k=k, rating_threshold=4.0)

            st.subheader("Global metrics (average over TEST users)")
            st.json(metrics)

            st.session_state['last_metrics'] = (model_label, metrics)

        if save_btn:
            if 'last_metrics' not in st.session_state:
                st.warning("No metrics computed yet. Press 'Compute global metrics' first then save.")
            else:
                model_label, metrics = st.session_state['last_metrics']
                save_metrics(model_name=model_label, metrics=metrics)
                st.success(f"Saved metrics for {model_label}")

        st.markdown("---")
        st.subheader("Saved results file")
        try:
            df_results = pd.read_csv(RESULTS_FILE, sep="\t")
            st.dataframe(df_results)
        except Exception:
            st.write("No results file found yet.")


if __name__ == '__main__':
    main()
