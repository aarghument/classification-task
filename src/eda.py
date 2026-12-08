from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_dataset(df: pd.DataFrame) -> None:
    print("\n=== Датасет ===")

    print(f"Строк: {df.shape[0]}")
    print(f"Столбцов: {df.shape[1]}")

    print("\nТипы колонок:")
    print(df.dtypes)

    print("\nПропущенные значения:")
    print(df.isna().sum())

    print("\nПроцент пропущенных значений (%):")
    print(df.isna().mean() * 100)

    print("\nДубликатов:")
    print(df.duplicated().sum())

    print("\nУникальных текстов:")
    print(df["text"].nunique())

    print("\nУникальных классов:")
    print(df["sentiment"].unique())


def analyze_classes(df: pd.DataFrame) -> None:
    print("\n=== Распределение классов ===")

    distribution = pd.DataFrame(
        {
            "count": df["sentiment"].value_counts(),
            "percentage": (df["sentiment"].value_counts(normalize=True) * 100).round(2),
        }
    )

    print(distribution)

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="sentiment",
        hue="sentiment",
        legend=False,
    )

    plt.title("Распределение классов")
    plt.xlabel("Тональность")
    plt.ylabel("Количество экземпляров")
    plt.tight_layout()
    plt.savefig(
        REPORTS_DIR / "sentiment_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    # plt.show()


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text_length"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()
    return df


def analyze_text_length(df: pd.DataFrame) -> None:
    print("\n=== Статистика объема текста ===")

    print(df[["text_length", "word_count"]].describe())

    print("\nОбъем текста по классам:")

    print(df.groupby("sentiment")[["text_length", "word_count"]].agg(["min", "max", "mean"]))

    plt.figure(figsize=(12, 6))

    sns.histplot(
        data=df,
        x="word_count",
        hue="sentiment",
        bins=50,
        kde=True,
    )
    plt.xlabel("Длина текста")
    plt.ylabel("Количество")
    plt.savefig(REPORTS_DIR / "text_length_distribution.png")


def show_examples(
    df: pd.DataFrame,
    n: int = 5,
    random_state: int = 42,
) -> None:
    print("\n=== Примеры текстов ===")

    for sentiment, group in df.groupby("sentiment"):
        print(f"\nКласс: {sentiment}")
        print("-" * 60)

        samples = group["text"].dropna()

        samples = samples.sample(
            n=min(n, len(samples)),
            random_state=random_state,
        )

        for i, text in enumerate(samples, start=1):
            print(f"{i}. {text}")


def generate_observations(df: pd.DataFrame) -> dict:
    class_counts = df["sentiment"].value_counts()

    return {
        "dataset_size": len(df),
        "number_of_classes": df["sentiment"].nunique(),
        "classes": class_counts.index.tolist(),
        "missing_texts": int(df["text"].isna().sum()),
        "missing_labels": int(df["sentiment"].isna().sum()),
        "empty_texts": int(df["text"].str.strip().eq("").sum()),
        "duplicates": int(df.duplicated(subset=["text", "sentiment"]).sum()),
        "majority_class": (class_counts.idxmax() if not class_counts.empty else None),
        "minority_class": (class_counts.idxmin() if not class_counts.empty else None),
        "imbalance_ratio": (round(class_counts.max() / class_counts.min(), 2) if not class_counts.empty else None),
        "mean_char_count": round(df["text_length"].mean(), 2),
        "mean_word_count": round(df["word_count"].mean(), 2),
        "median_word_count": df["word_count"].median(),
        "max_word_count": df["word_count"].max(),
        "min_word_count": df["word_count"].min(),
    }


def plot_results(results: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=results,
        x="macro_f1",
        y="model",
        hue="model",
        legend=False,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=5)

    plt.xlim(0, 1)

    plt.title("Сравнение моделей классификации")
    plt.xlabel("Macro F1")
    plt.ylabel("Модель")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=300)
    plt.show()
    plt.close()
