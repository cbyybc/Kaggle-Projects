# src/utils.py
import numpy as np
from sklearn.metrics import r2_score

def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)

def save_models(models, path):
    import joblib
    joblib.dump(models, path)

def load_models(path):
    import joblib
    return joblib.load(path)
