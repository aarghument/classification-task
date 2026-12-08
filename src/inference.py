from src.model import load_model
from src.preprocessing import text_clean


class SentimentPredictor:
    def __init__(self):
        self.model, self.metadata = load_model()
        self.label_mapping = self.metadata["label_mapping"]

    def predict(
        self,
        texts: str | list[str],
    ) -> list[dict]:

        if isinstance(texts, str):
            texts = [texts]

        if not isinstance(texts, list) or not texts:
            raise ValueError("Ожидается список текстов")

        cleaned_texts = []

        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Text must be a non-empty string")

            cleaned = text_clean(text)

            if not cleaned.strip():
                raise ValueError("Текст должен представлять собой непустую строку")

            cleaned_texts.append(cleaned)

        predictions = self.model.predict(cleaned_texts)

        return [
            {
                "text": text,
                "clean_text": cleaned,
                "label": int(label),
                "sentiment": self.label_mapping[int(label)],
            }
            for text, cleaned, label in zip(
                texts,
                cleaned_texts,
                predictions,
            )
        ]
