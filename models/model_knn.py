# # models/model_knn.py
# import os
# import joblib
# import numpy as np
# from sklearn.neighbors import KNeighborsRegressor
# from sklearn.model_selection import GridSearchCV
# from utils.evaluate import evaluate_model

# def train_knn(X, y, save_dir='models'):
#     os.makedirs(save_dir, exist_ok=True)
#     knn = KNeighborsRegressor()
#     params = {'n_neighbors':[3,5], 'weights':['uniform','distance'], 'p':[1,2]}
#     grid = GridSearchCV(knn, params, cv=3, n_jobs=-1)
#     grid.fit(X, y)
#     best = grid.best_estimator_
#     joblib.dump(best, f'{save_dir}/knn_model.pkl')
#     print(f"KNN best params: {grid.best_params_}; Grid mean CV score: {grid.best_score_:.4f}")
#     metrics = evaluate_model(best, X, y, model_name='KNN Regression')
#     return best, metrics


from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from utils.evaluate import evaluate_model
import joblib

def train_knn(X, y):
    # print("=== KNN Regression ===")

    # Train-test split for realistic evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # KNN model
    model = KNeighborsRegressor(
        n_neighbors=7,
        weights='distance',
        metric='euclidean'
    )

    # Fit model
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, "models/knn_model.pkl")

    # Evaluate & return metrics
    metrics = evaluate_model(model, X_test, y_test, model_name="KNN Regression")

    return model, metrics

