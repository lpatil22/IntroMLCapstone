# models/model_ridge.py
import os
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from utils.evaluate import evaluate_model

def train_ridge(X, y, save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)
    ridge = Ridge()
    # small grid for speed but still meaningful
    params = {'alpha':[0.1, 1.0, 10.0]}
    grid = GridSearchCV(ridge, params, cv=3, n_jobs=-1)
    grid.fit(X, y)
    best = grid.best_estimator_
    joblib.dump(best, f'{save_dir}/ridge_model.pkl')
    print(f"Ridge best alpha: {grid.best_params_['alpha']}; Grid mean CV score: {grid.best_score_:.4f}")
    metrics = evaluate_model(best, X, y, model_name='Ridge Regression')
    return best, metrics
