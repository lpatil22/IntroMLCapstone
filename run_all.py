# run_all.py
import os
from data_preprocessing import preprocess_save
from models.model_linear import train_linear
from models.model_ridge import train_ridge
from models.model_polynomial import train_polynomial
from models.model_rf import train_rf
from models.model_knn import train_knn
import json

def run_all():
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)

    print("Preprocessing data...")
    X, y = preprocess_save(filepath='data/train.csv', save_dir='data')

    results = {}
    print("\nTraining Linear Regression...")
    _, metrics = train_linear(X, y)
    results['Linear'] = metrics

    print("\nTraining Ridge Regression...")
    _, metrics = train_ridge(X, y)
    results['Ridge'] = metrics

    print("\nTraining Polynomial Regression...")
    _, metrics = train_polynomial(X, y)
    results['Polynomial'] = metrics

    print("\nTraining Random Forest (paper)...")
    _, metrics = train_rf(X, y)
    results['RandomForest'] = metrics

    print("\nTraining KNN (paper)...")
    _, metrics = train_knn(X, y)
    results['KNN'] = metrics

    # Save a results summary JSON
    with open('models/results_summary.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nAll done. Summary saved to models/results_summary.json")
    print("Plots saved to ./plots/ and models saved to ./models/")

if __name__ == '__main__':
    run_all()
