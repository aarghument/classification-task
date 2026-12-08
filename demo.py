from pprint import pprint

from src.inference import SentimentPredictor

if __name__ == "__main__":
    predictor = SentimentPredictor()

    texts = [
        "Company reported record profits",
        "Shares fell after disappointing earnings",
        "Company published its annual report",
        "Revenue increased by 25 percent",
        "Company announced massive layoffs",
        "The board will meet next Monday",
        "Company reduced its debt significantly",
        "Revenue increased but net profit declined",
        "Company is not profitable",
    ]

    predictions = predictor.predict(texts)

    pprint(predictions)
