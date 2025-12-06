# Intro ML Capstone — README

## Overview
This repository contains the full implementation of the Intro to Machine Learning Capstone project.  
The project focuses on **housing price prediction** using classical ML models and enhanced versions inspired by research papers.  
All scripts are modular, and the entire workflow can be executed end-to-end via **`run_all.py`**.

---

# Repository Contents

## **1. /data/** — Dataset & Preprocessing Artifacts
- **train.csv** — Training dataset  
- **test.csv** — Test dataset  
- **preprocessor.pkl** — Saved preprocessing pipeline  

---

## **2. /models/** — Model Scripts + Saved Models

### Training Scripts
- model_linear.py — Linear Regression  
- model_poly.py — Polynomial Regression  
- model_ridge.py — Ridge Regression  
- model_knn.py — KNN Regression  
- model_knn_paper.py — Enhanced KNN (paper-based)  
- model_rf_paper.py — Enhanced Random Forest (paper-based)  

### Saved Models
- linear_model.pkl  
- polynomial_model.pkl  
- ridge_model.pkl  
- knn_model.pkl  
- rf_model.pkl  

---

## **3. /plots/** — Evaluation Visualizations
Contains:
- *actual_vs_pred.png  
- *residuals.png  

For all models including Linear, Polynomial, Ridge, KNN, and Random Forest.

---

## **4. /utils/**
- evaluate.py — Shared evaluation metrics + plotting utilities

---

## **5. Root Files**
- **data_preprocessing.py** — Handles cleaning, encoding, scaling, and preprocessing pipeline  
- **run_all.py** — Runs all models, preprocessing, and generates plots and saved models  
- **requirements.txt** — Project dependencies  
- **report.sty** — LaTeX style file  

---

# Running the Project

### Install dependencies
```
pip install -r requirements.txt
```

### Run entire pipeline
```
python run_all.py
```

---

# Conclusion
This repository provides a complete, reproducible workflow for ML-based housing price prediction, including preprocessing, classic + paper-based models, automated evaluation, and visualization.
