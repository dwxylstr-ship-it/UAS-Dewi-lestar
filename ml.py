"""Pemuatan data, preprocessing, pelatihan, dan evaluasi model."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = [col for col in FEATURES if col not in NUMERIC]
SEED = 42


def load_data():
    path = Path(__file__).resolve().parent / "heart.csv"
    df = pd.read_csv(path, na_values="?")
    if set(df.columns) != set(FEATURES + ["num"]):
        raise ValueError("Kolom dataset tidak sesuai dengan Heart Disease Cleveland.")
    df = df[FEATURES + ["num"]].apply(pd.to_numeric, errors="raise")
    if df["num"].isna().any() or not df["num"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Label asli dataset tidak valid.")
    return df


def prepare_data(raw):
    # Hapus duplikasi persis sebelum split agar baris sama tidak bocor ke data uji.
    df = raw.drop_duplicates().copy()
    df["target"] = (df.pop("num") > 0).astype(int)
    # Target asli 1–4 digabung menjadi kelas 1; nilai 0 menjadi kelas 0.
    return df


def make_pipeline(estimator):
    preprocess = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("classifier", estimator)])


def fit_models(raw, test_size=0.20):
    df = prepare_data(raw)
    X, y = df[FEATURES], df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=SEED
    )
    estimators = {
        "Baseline (mayoritas)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, random_state=SEED, n_jobs=1
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics, models, outputs = [], {}, {}
    for name, estimator in estimators.items():
        # Imputer, scaler dan encoder dilatih ulang di tiap fold, hanya pada bagian latih.
        pipe = make_pipeline(estimator)
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring={"f1": "f1", "accuracy": "accuracy"})
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics.append({
            "Model": name,
            "CV F1": scores["test_f1"].mean(),
            "CV F1 SD": scores["test_f1"].std(),
            "CV Accuracy": scores["test_accuracy"].mean(),
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
        })
        models[name] = pipe
        outputs[name] = {
            "pred": pred, "prob": prob,
            "cm": confusion_matrix(y_test, pred, labels=[0, 1])
        }
    table = pd.DataFrame(metrics).set_index("Model")
    # Pemilihan dilakukan dari CV data latih, bukan hasil pada data uji.
    best = table.drop(index="Baseline (mayoritas)")["CV F1"].idxmax()
    return {
        "data": df, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test, "models": models,
        "outputs": outputs, "metrics": table, "best": best
    }


if __name__ == "__main__":
    result = fit_models(load_data())
    print(result["metrics"].round(4).to_string())
    print("Model terpilih dari CV:", result["best"])
    print("Data latih:", len(result["y_train"]), "| Data uji:", len(result["y_test"]))
