# models/model_linear.py
import joblib
from sklearn.linear_model import LinearRegression
from utils.evaluate import evaluate_model

def train_linear(X, y, save_dir='models'):
    import os
    os.makedirs(save_dir, exist_ok=True)
    model = LinearRegression(n_jobs=-1)
    model.fit(X, y)
    joblib.dump(model, f'{save_dir}/linear_model.pkl')
    print("Saved linear_model.pkl")
    metrics = evaluate_model(model, X, y, model_name='Linear Regression')
    return model, metrics

if __name__ == '__main__':
    print("Run through run_all.py")
