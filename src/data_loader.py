import pandas as pd


def load_data(filename: str = "data/data.csv") -> pd.DataFrame:
    df = pd.read_csv(filename)

    return df.rename(
        columns={
            "Sentence": "text",
            "Sentiment": "sentiment",
        }
    )
