# utils/evaluate.py
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

os.makedirs('plots', exist_ok=True)

def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {'MSE': float(mse), 'RMSE': float(rmse), 'MAE': float(mae), 'R2': float(r2)}

def evaluate_model(model, X, y, model_name='model'):
    """
    Computes metrics and saves two plots:
      - residuals (predicted vs residual)
      - actual vs predicted scatter
    Does NOT call plt.show() to avoid blocking.
    """
    y_pred = model.predict(X)
    metrics = compute_metrics(y, y_pred)

    # Print metrics
    print(f"=== {model_name} ===")
    print(f"MSE: {metrics['MSE']:.2f}, RMSE: {metrics['RMSE']:.2f}, MAE: {metrics['MAE']:.2f}, R2: {metrics['R2']:.4f}")

    # Residuals plot
    plt.figure(figsize=(6,4))
    residuals = y - y_pred
    plt.scatter(y_pred, residuals, s=10, alpha=0.6)
    plt.axhline(0, color='r', linestyle='--', linewidth=1)
    plt.xlabel('Predicted')
    plt.ylabel('Residual (True - Pred)')
    plt.title(f'{model_name} - Residuals')
    fname = os.path.join('plots', f'{model_name}_residuals.png')
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

    # Actual vs Predicted
    plt.figure(figsize=(6,6))
    mn = min(np.min(y), np.min(y_pred))
    mx = max(np.max(y), np.max(y_pred))
    plt.scatter(y, y_pred, s=10, alpha=0.6)
    plt.plot([mn,mx],[mn,mx], linestyle='--', color='r', linewidth=1)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'{model_name} - Actual vs Predicted')
    fname2 = os.path.join('plots', f'{model_name}_actual_vs_pred.png')
    plt.tight_layout()
    plt.savefig(fname2, dpi=150)
    plt.close()

    return metrics
