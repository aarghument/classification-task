from pprint import pprint

import pandas as pd
from sklearn.metrics import f1_score

from src.data_loader import load_data
from src.eda import (
    add_text_features,
    analyze_classes,
    analyze_dataset,
    analyze_text_length,
    generate_observations,
    show_examples,
)
from src.error_analysis import (
    get_error_stats,
    get_errors,
    plot_confusion_matrix,
    plot_error_stats,
    show_error_examples,
)
from src.model import (
    compare_models,
    get_statistics,
    get_train_data,
    save_model,
    select_best_model,
    train_model,
    tune_model, get_models,
)
from src.preprocessing import encode_labels, preprocess_dataset

if __name__ == "__main__":
    df1 = load_data("data/data.csv")
    df2 = load_data("data/all-data.csv")
    df = pd.concat([df1, df2], ignore_index=True)

    analyze_dataset(df)
    analyze_classes(df)
    df = add_text_features(df)
    analyze_text_length(df)
    show_examples(df)
    observations = generate_observations(df)

    print("\n=== Наблюдения ===")

    pprint(observations, sort_dicts=False)

    df = preprocess_dataset(df)
    df = encode_labels(df)

    print(df.head())

    X_train, X_test, y_train, y_test = get_train_data(df)

    results = compare_models(X_train, y_train)

    baseline = get_models()["baseline"]
    baseline.fit(X_train, y_train)

    y_pred_baseline = baseline.predict(X_test)

    baseline_cv_score = results.loc[
        results["model"] == "baseline", "macro_f1"
    ].iloc[0]

    baseline_test_score = f1_score(
        y_test,
        y_pred_baseline,
        average="macro",
    )

    get_statistics(y_test, y_pred_baseline)


    save_model(
        model=baseline,
        name="baseline",
        cv_score=baseline_cv_score,
        test_score=baseline_test_score,
        filename="models/baseline.joblib",
    )

    search = tune_model(X_train, y_train, results)

    name, model, cv_score = select_best_model(results, search, x_train=X_train, y_train=y_train)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    test_score = f1_score(y_test, y_pred, average="macro")

    save_model(
        model=model,
        name=name,
        cv_score=cv_score,
        test_score=test_score,
    )

    plot_confusion_matrix(y_test, y_pred, labels=[0, 1, 2], model_name=name, output_path="confusion_matrix.png")
    errors = get_errors(X_test, y_test, y_pred)

    show_error_examples(errors)
    stats = get_error_stats(errors)

    print(stats.to_string(index=False))
    plot_error_stats(stats)
