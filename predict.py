import argparse
import json

from src.inference import SentimentPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description='Определение тональнгости финансовых новостей')

    parser.add_argument(
        "texts",
        nargs="+",
        type=str,
        help="Текст (тексты) для классификации",
    )

    args = parser.parse_args()

    predictor = SentimentPredictor()
    predictions = predictor.predict(args.texts)

    print(json.dumps(predictions, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
