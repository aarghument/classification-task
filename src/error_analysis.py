from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix

LABEL_MAPPING = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels,
    model_name,
    output_path,
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / output_path, dpi=150)
    plt.close()


def get_errors(X_test, y_test, y_pred_best) -> pd.DataFrame:
    results = pd.DataFrame(
        {
            "text": X_test,
            "actual": y_test,
            "predicted": y_pred_best,
        }
    )

    errors = results[results["actual"] != results["predicted"]].copy()

    errors["actual"] = errors["actual"].map(LABEL_MAPPING)
    errors["predicted"] = errors["predicted"].map(LABEL_MAPPING)

    return errors.reset_index(drop=True)


def show_error_examples(
    errors: pd.DataFrame,
    n: int = 5,
) -> None:
    for (actual, predicted), group in errors.groupby(["actual", "predicted"]):
        print(f"\n=== {actual} -> {predicted} ===")
        print(f"Всего ошибок: {len(group)}")

        examples = group.sample(
            n=min(n, len(group)),
            random_state=42,
        )

        for text in examples["text"]:
            print(f"- {text}")


def get_error_stats(errors: pd.DataFrame) -> pd.DataFrame:
    stats = (
        errors.groupby(["actual", "predicted"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )

    stats["percentage"] = (stats["count"] / len(errors) * 100).round(2)

    return stats


def plot_error_stats(stats: pd.DataFrame) -> None:
    stats = stats.copy()

    stats["error_type"] = stats["actual"] + " -> " + stats["predicted"]

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=stats,
        x="count",
        y="error_type",
        color="steelblue",
    )

    ax.bar_label(ax.containers[0], padding=5)
    ax.margins(x=0.15)

    plt.title("Типы ошибок классификации")
    plt.xlabel("Количество ошибок")
    plt.ylabel("Тип ошибок")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "error_types.png", dpi=300)
    plt.close()
