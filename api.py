"""
Simple Flask API for recommender_project

Endpoints:
- GET /models -> list available models
- GET /users -> list user IDs from TEST set
- GET /recommend -> run a model and return recommendations and details

Run:
    python api.py

This serves a minimal API and a static HTML frontend at '/'.
"""
from flask import Flask, request, jsonify, send_from_directory
import threading

import pandas as pd

from utils import load_data, train_test_split_by_user
from simple import WeightedRatingRecommender
from content_based import ContentBasedRecommender
from cf_user_user import UserBasedCF
from hybrid import HybridRecommender

app = Flask(__name__, static_folder='static', static_url_path='')

# Load data once
ratings, movies, tags = load_data()
train_df, test_df = train_test_split_by_user(ratings, test_size=0.2, min_ratings=5, random_state=42)

# Cache built models to avoid rebuilding on every request
_model_lock = threading.Lock()
_models = {}

AVAILABLE = ["WeightedRating", "ContentBased", "UserCF", "Hybrid"]


def get_or_build(model_name, alpha=0.5, n_neighbors=20, min_votes=50):
    key = f"{model_name}|alpha={alpha}|k={n_neighbors}|min_votes={min_votes}"
    with _model_lock:
        if key in _models:
            return _models[key]

        if model_name == 'WeightedRating':
            m = WeightedRatingRecommender(ratings=train_df, movies=movies, min_votes=min_votes)
        elif model_name == 'ContentBased':
            m = ContentBasedRecommender(ratings=train_df, movies=movies, rating_threshold=4.0)
        elif model_name == 'UserCF':
            m = UserBasedCF(ratings=train_df, movies=movies, n_neighbors=n_neighbors)
        elif model_name == 'Hybrid':
            m = HybridRecommender(ratings=train_df, movies=movies, alpha=alpha, n_neighbors=n_neighbors, rating_threshold=4.0)
        else:
            return None

        _models[key] = m
        return m


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/models')
def models():
    return jsonify({'models': AVAILABLE})


@app.route('/users')
def users():
    user_list = sorted(test_df['userId'].unique().tolist())
    return jsonify({'users': user_list})


@app.route('/recommend')
def recommend():
    model_name = request.args.get('model', 'WeightedRating')
    try:
        user_id = int(request.args.get('user'))
    except Exception:
        return jsonify({'error': 'user parameter required and must be int'}), 400

    k = int(request.args.get('k', 10))
    alpha = float(request.args.get('alpha', 0.5))
    n_neighbors = int(request.args.get('n_neighbors', 20))
    min_votes = int(request.args.get('min_votes', 50))

    if model_name not in AVAILABLE:
        return jsonify({'error': 'unknown model'}), 400

    model = get_or_build(model_name, alpha=alpha, n_neighbors=n_neighbors, min_votes=min_votes)
    if model is None:
        return jsonify({'error': 'failed to build model'}), 500

    # Get recommendations and details
    try:
        rec_ids = model.recommend(user_id=user_id, k=k)
        details_df = model.recommend_with_details(user_id=user_id, k=k)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    details = []
    if hasattr(details_df, 'to_dict'):
        details = details_df.to_dict(orient='records')

    # user train/test and per-user metrics
    user_train = train_df[train_df['userId'] == user_id].merge(movies[['movieId', 'title', 'genres']], on='movieId', how='left')
    user_test = test_df[test_df['userId'] == user_id].merge(movies[['movieId', 'title', 'genres']], on='movieId', how='left')
    relevant_items = user_test[user_test['rating'] >= 4.0]['movieId'].tolist()

    hits = set(rec_ids).intersection(set(relevant_items))

    # simple per-user metrics
    from utils import precision_recall_f1_at_k
    precision, recall, f1 = precision_recall_f1_at_k(rec_ids, relevant_items, k=k)

    result = {
        'model': model_name,
        'user': user_id,
        'k': k,
        'recommendations': rec_ids,
        'details': details,
        'user_train': user_train.head(50).to_dict(orient='records'),
        'user_test': user_test.head(50).to_dict(orient='records'),
        'relevant_items': relevant_items,
        'hits': list(hits),
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

    return jsonify(result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
