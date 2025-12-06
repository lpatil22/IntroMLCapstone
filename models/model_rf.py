# models/model_rf.py
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from utils.evaluate import evaluate_model

def train_rf(X, y, save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)
    # small grid to be fast; increase later if you want higher accuracy
    base = RandomForestRegressor(random_state=42, n_jobs=-1)
    params = {
        'n_estimators': [100],   # single value = no grid search overhead
        'max_depth': [10]
    }
    grid = GridSearchCV(base, params, cv=3, n_jobs=-1)
    grid.fit(X, y)
    best = grid.best_estimator_
    joblib.dump(best, f'{save_dir}/rf_model.pkl')
    print(f"RandomForest params (used): {grid.best_params_}; Grid mean CV score: {grid.best_score_:.4f}")
    # Feature importances (best_estimator_ supports it)
    try:
        importances = best.feature_importances_
        # Save a small text file of top importances (not too big)
        topk = min(20, len(importances))
        idx = np.argsort(importances)[-topk:][::-1]
        with open(os.path.join(save_dir, 'rf_feature_importances.txt'), 'w') as f:
            for i in idx:
                f.write(f"feat_{i}: {importances[i]:.6f}\n")
    except Exception:
        pass
    metrics = evaluate_model(best, X, y, model_name='Random Forest')
    return best, metrics
