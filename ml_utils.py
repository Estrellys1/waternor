import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, roc_auc_score, brier_score_loss
)

FEATURES = ["ph", "turbidity_ntu", "temperature_c", "flow_m3h", "residual_chlorine_mg_l"]


def prepare_supervised_data(df, target="norovirus_detected_clean"):
    features = [c for c in FEATURES if c in df.columns and df[c].notna().any()]
    labeled = df[df[target].notna()].copy() if target in df.columns else pd.DataFrame()
    return labeled, features


def eligibility(labeled, features, min_rows=60, min_class=10):
    if not features:
        return False, "No hay variables operativas numéricas utilizables."
    if len(labeled) < min_rows:
        return False, f"Se requieren al menos {min_rows} registros etiquetados; hay {len(labeled)}."
    counts = labeled["norovirus_detected_clean"].value_counts()
    if len(counts) < 2:
        return False, "La etiqueta contiene una sola clase. Se necesitan resultados detectados y no detectados."
    if counts.min() < min_class:
        return False, f"Se requieren al menos {min_class} registros por clase; la clase minoritaria tiene {int(counts.min())}."
    return True, "OK"


def chronological_split(labeled, test_fraction=0.25):
    ordered = labeled.sort_values("timestamp").copy()
    cut = int(np.floor(len(ordered) * (1 - test_fraction)))
    train, test = ordered.iloc[:cut], ordered.iloc[cut:]
    if train.empty or test.empty:
        raise ValueError("La división temporal produjo un conjunto vacío.")
    for name, part in [("entrenamiento", train), ("prueba", test)]:
        if part["norovirus_detected_clean"].nunique() < 2:
            raise ValueError(f"El conjunto de {name} tiene una sola clase. Añada más datos a lo largo del tiempo.")
    return train, test


def build_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
    ])


def evaluate_model(model, X, y, threshold=0.5):
    prob = model.predict_proba(X)[:, 1]
    pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return {
        "roc_auc": roc_auc_score(y, prob),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier_score": brier_score_loss(y, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, prob, pred


def bootstrap_ci(y, prob, metric, threshold=0.5, n_boot=1000, seed=42):
    y = np.asarray(y, dtype=bool)
    prob = np.asarray(prob, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], prob[idx]
        if np.unique(yy).size < 2:
            continue
        pred = pp >= threshold
        tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[False, True]).ravel()
        if metric == "roc_auc": val = roc_auc_score(yy, pp)
        elif metric == "balanced_accuracy": val = balanced_accuracy_score(yy, pred)
        elif metric == "sensitivity": val = tp / (tp + fn) if tp + fn else np.nan
        elif metric == "specificity": val = tn / (tn + fp) if tn + fp else np.nan
        else: raise ValueError(metric)
        if np.isfinite(val): vals.append(val)
    if len(vals) < 100:
        return (np.nan, np.nan)
    return tuple(np.quantile(vals, [0.025, 0.975]))
