# data_preprocessing.py
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def preprocess_save(filepath='data/train.csv', save_dir='data'):
    """
    Load train.csv, preprocess features:
      - numeric: median impute + StandardScaler
      - categorical: most_frequent impute + OneHotEncoder (handle_unknown='ignore')
    Saves preprocessor to data/preprocessor.pkl
    Returns X (numpy array) and y (numpy array/Series)
    """
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(filepath)
    if 'SalePrice' not in df.columns:
        raise ValueError("train.csv must contain 'SalePrice' column.")
    y = df['SalePrice'].copy().values
    X = df.drop(columns=['SalePrice']).copy()

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    # Numeric pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical pipeline
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ], remainder='drop')

    X_processed = preprocessor.fit_transform(X)

    joblib.dump(preprocessor, os.path.join(save_dir, 'preprocessor.pkl'))
    print(f"Preprocessor saved to {os.path.join(save_dir, 'preprocessor.pkl')}")
    return X_processed, y

def load_preprocessor(path='data/preprocessor.pkl'):
    return joblib.load(path)

if __name__ == '__main__':
    # quick test
    X, y = preprocess_save()
    print("Preprocessing complete. X shape:", X.shape)
