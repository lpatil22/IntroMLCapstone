# models/model_polynomial.py
import os
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from utils.evaluate import evaluate_model

def train_polynomial(X, y, save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)
    # Only degree=2 to keep runtime reasonable
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', Ridge())
    ])
    param_grid = {'ridge__alpha':[1.0, 10.0]}
    grid = GridSearchCV(pipe, param_grid, cv=3, n_jobs=-1)
    grid.fit(X, y)
    best = grid.best_estimator_
    joblib.dump(best, f'{save_dir}/poly_model.pkl')
    print(f"Polynomial best params: {grid.best_params_}; Grid mean CV score: {grid.best_score_:.4f}")
    metrics = evaluate_model(best, X, y, model_name='Polynomial Regression')
    return best, metrics
