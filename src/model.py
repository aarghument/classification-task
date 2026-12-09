from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_score,
    train_test_split,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def get_train_data(df: pd.DataFrame):
    X = df["text_clean"]
    y = df["label"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    return model


def get_statistics(y_test, y_pred):
    print(classification_report(y_test, y_pred))
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Macro F1: {f1:.4f}")
    with open("reports/baseline_result.txt", "w") as f:
        f.write(f"Baseline Macro F1: {f1:.4f}")


def save_model(
    model: Pipeline,
    name: str,
    cv_score: float,
    test_score: float,
    filename: str = "models/best_model.joblib",
) -> None:

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model": model,
        "metadata": {
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "cv_macro_f1": cv_score,
            "test_macro_f1": test_score,
            "parameters": {step: estimator.get_params() for step, estimator in model.named_steps.items()},
            "label_mapping": {
                0: "negative",
                1: "neutral",
                2: "positive",
            },
        },
    }

    joblib.dump(checkpoint, path, compress=3)


def load_model(filename: str = "models/best_model.joblib") -> tuple[Pipeline, dict]:
    checkpoint = joblib.load(filename)

    return checkpoint["model"], checkpoint["metadata"]


def get_models() -> dict[str, Pipeline]:
    return {
        "baseline": Pipeline(
            [
                ("vectorizer", TfidfVectorizer()),
                ("model", LogisticRegression(max_iter=200)),
            ]
        ),
        "count_vectorizer": Pipeline(
            [
                ("vectorizer", CountVectorizer()),
                ("model", LogisticRegression(max_iter=200)),
            ]
        ),
        "tfidf_bigrams": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                    ),
                ),
                ("model", LogisticRegression(max_iter=200)),
            ]
        ),
        "linear_svc": Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                    ),
                ),
                ("model", LinearSVC(random_state=42)),
            ]
        ),
    }


def compare_models(
    x_train: pd.Series,
    y_train: pd.Series,
) -> pd.DataFrame:

    results = []

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    for name, pipeline in get_models().items():
        scores = cross_val_score(
            pipeline,
            x_train,
            y_train,
            groups=x_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )

        results.append(
            {
                "model": name,
                "macro_f1": scores.mean(),
                "std": scores.std(),
            }
        )

        print(f"{name}: {scores.mean():.4f}")

    return pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def tune_model(
    x_train: pd.Series,
    y_train: pd.Series,
    results: pd.DataFrame,
) -> GridSearchCV:

    model_name = results.loc[results["macro_f1"].idxmax(), "model"]
    pipeline = get_models()[model_name]

    param_grid = {
        "vectorizer__ngram_range": [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)],
        "vectorizer__min_df": [1, 2, 3],
        "model__C": [0.1, 1.0, 5.0, 10.0],
        "model__class_weight": [None, "balanced"],
    }

    if isinstance(pipeline.named_steps["vectorizer"], TfidfVectorizer):
        param_grid["vectorizer__sublinear_tf"] = [True, False]

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(x_train, y_train, groups=x_train)

    print(f"Оптимизируемая модель: {model_name}")
    print("Лучшие параметры:", search.best_params_)
    print(f"Лучший Macro F1: {search.best_score_:.4f}")

    return search


def select_best_model(
    results: pd.DataFrame,
    search: GridSearchCV,
    x_train: pd.Series,
    y_train: pd.Series,
) -> tuple[str, Pipeline, float]:

    best_result = results.loc[results["macro_f1"].idxmax()]

    model_name = best_result["model"]
    macro_f1 = best_result["macro_f1"]

    if search.best_score_ >= macro_f1:
        return (
            f"tuned_{model_name}",
            search.best_estimator_,
            search.best_score_,
        )

    pipeline = get_models()[model_name]
    pipeline.fit(x_train, y_train)

    return model_name, pipeline, macro_f1