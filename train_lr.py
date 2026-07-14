import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from evaluate import (
    aspect_metrics,
    build_sentiment_data,
    choose_threshold,
    evaluate_absa_pipeline,
    load_dataset,
    save_aspect_predictions,
    save_json,
    save_pickle,
    save_sentiment_confusion_matrix,
    save_sentiment_predictions,
    sentiment_metrics,
    split_dataset,
)
from preprocess import ASPECT_LABELS, CLEAN_COL, PREPROCESSING_VERSION, SENTIMENT_LABELS

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output/model_1_logistic_regression"
MODELS, METRICS, PREDICTIONS = (
    OUTPUT / "models",
    OUTPUT / "metrics",
    OUTPUT / "predictions",
)
FIGURES = OUTPUT / "figures"
MODEL_KEY, MODEL_NAME = "lr", "Logistic Regression"
VECTORIZER_CONFIG = {
    "max_features": 12000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
}
LR_CONFIG = {
    "C": 2.0,
    "max_iter": 300,
    "solver": "saga",
    "class_weight": "balanced",
    "tol": 0.01,
    "random_state": 42,
}
LR_TUNING_CONFIGS = [
    {"config_id": 1, "max_features": 6000, "ngram_range": (1, 1), "C": 0.5},
    {"config_id": 2, "max_features": 8000, "ngram_range": (1, 2), "C": 1.0},
    {"config_id": 3, "max_features": 12000, "ngram_range": (1, 2), "C": 2.0},
]

def vectorizer():
    return TfidfVectorizer(**VECTORIZER_CONFIG)

def classifier(multilabel=False):
    model = LogisticRegression(**LR_CONFIG)
    return OneVsRestClassifier(model) if multilabel else model

def vectorizer_for_tuning(config):
    return TfidfVectorizer(
        max_features=config["max_features"],
        ngram_range=config["ngram_range"],
        min_df=VECTORIZER_CONFIG["min_df"],
        sublinear_tf=VECTORIZER_CONFIG["sublinear_tf"],
    )

def classifier_for_tuning(config, multilabel=False):
    params = {**LR_CONFIG, "C": config["C"]}
    model = LogisticRegression(**params)
    return OneVsRestClassifier(model) if multilabel else model

def run_tuning(train, validation):
    print("[0/2] Tuning nhanh Logistic Regression...")
    rows = []
    actual_aspect = validation[ASPECT_LABELS].astype(int).to_numpy()
    for config in LR_TUNING_CONFIGS:
        prep = vectorizer_for_tuning(config)
        model = classifier_for_tuning(config, multilabel=True)
        model.fit(prep.fit_transform(train[CLEAN_COL]), train[ASPECT_LABELS].astype(int))
        probabilities = model.predict_proba(prep.transform(validation[CLEAN_COL]))
        threshold = choose_threshold(actual_aspect, probabilities)
        predicted = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "task": "aspect",
                "config_id": config["config_id"],
                "max_features": config["max_features"],
                "ngram_range": str(config["ngram_range"]),
                "C": config["C"],
                "validation_metric": "f1_micro",
                "validation_score": f1_score(
                    actual_aspect, predicted, average="micro", zero_division=0
                ),
                "threshold": threshold,
            }
        )

    train_data = build_sentiment_data(train)
    validation_data = build_sentiment_data(validation)
    for config in LR_TUNING_CONFIGS:
        prep = vectorizer_for_tuning(config)
        model = classifier_for_tuning(config)
        model.fit(
            prep.fit_transform(train_data["model_input"]),
            train_data["sentiment"],
        )
        predicted = model.predict(prep.transform(validation_data["model_input"]))
        rows.append(
            {
                "task": "sentiment",
                "config_id": config["config_id"],
                "max_features": config["max_features"],
                "ngram_range": str(config["ngram_range"]),
                "C": config["C"],
                "validation_metric": "f1_macro",
                "validation_score": f1_score(
                    validation_data["sentiment"],
                    predicted,
                    labels=SENTIMENT_LABELS,
                    average="macro",
                    zero_division=0,
                ),
                "threshold": "",
            }
        )
    pd.DataFrame(rows).to_csv(
        METRICS / "tuning_results.csv", index=False, encoding="utf-8-sig"
    )

def train_aspects(train, validation, test):
    print("[1/2] Huấn luyện nhận diện khía cạnh...")
    prep = vectorizer()
    x_train = prep.fit_transform(train[CLEAN_COL])
    model = classifier(multilabel=True)
    model.fit(x_train, train[ASPECT_LABELS].astype(int))
    validation_prob = model.predict_proba(prep.transform(validation[CLEAN_COL]))
    threshold = choose_threshold(
        validation[ASPECT_LABELS].astype(int).to_numpy(), validation_prob
    )
    probabilities = model.predict_proba(prep.transform(test[CLEAN_COL]))
    actual = test[ASPECT_LABELS].astype(int).to_numpy()
    predicted = (probabilities >= threshold).astype(int)
    pd.DataFrame(
        [aspect_metrics(MODEL_KEY, MODEL_NAME, actual, predicted, threshold)]
    ).to_csv(METRICS / "aspect_metrics.csv", index=False)
    save_aspect_predictions(
        test,
        actual,
        predicted,
        probabilities,
        PREDICTIONS / "aspect_predictions.csv",
    )
    save_pickle(model, MODELS / "aspect_model.pkl")
    save_pickle(prep, MODELS / "aspect_preprocessor.pkl")
    save_json({"labels": ASPECT_LABELS}, MODELS / "aspect_labels.json")
    return probabilities, threshold

def train_sentiments(train, validation, test):
    print("[2/2] Huấn luyện cảm xúc theo khía cạnh...")
    train_data = build_sentiment_data(train)
    validation_data = build_sentiment_data(validation)
    test_data = build_sentiment_data(test)
    prep = vectorizer()
    model = classifier()
    model.fit(prep.fit_transform(train_data["model_input"]), train_data["sentiment"])
    probabilities = model.predict_proba(prep.transform(test_data["model_input"]))
    indices = np.argmax(probabilities, axis=1)
    predicted = model.classes_[indices]
    actual = test_data["sentiment"].to_numpy()
    confidence = probabilities[np.arange(len(indices)), indices]
    pd.DataFrame(
        [sentiment_metrics(MODEL_KEY, MODEL_NAME, actual, predicted)]
    ).to_csv(METRICS / "sentiment_metrics.csv", index=False)
    save_sentiment_confusion_matrix(
        actual,
        predicted,
        FIGURES / "sentiment_confusion_matrix.png",
        f"{MODEL_NAME} - Ma trận nhầm lẫn cảm xúc",
    )
    save_sentiment_predictions(
        test_data,
        actual,
        predicted,
        confidence,
        PREDICTIONS / "sentiment_predictions.csv",
    )
    save_pickle(model, MODELS / "sentiment_model.pkl")
    save_pickle(prep, MODELS / "sentiment_preprocessor.pkl")
    save_json({"labels": list(model.classes_)}, MODELS / "sentiment_labels.json")
    return model, prep, train_data, validation_data, test_data

def main():
    np.random.seed(42)
    for directory in (MODELS, METRICS, PREDICTIONS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    train, validation, test = split_dataset(data)
    print(
        f"LOGISTIC REGRESSION: train={len(train)}, "
        f"validation={len(validation)}, test={len(test)}"
    )
    run_tuning(train, validation)
    aspect_probabilities, threshold = train_aspects(train, validation, test)
    sentiment_model, sentiment_prep, sentiment_train, sentiment_val, sentiment_test = (
        train_sentiments(train, validation, test)
    )

    def predict_sentiment(texts):
        probabilities = sentiment_model.predict_proba(
            sentiment_prep.transform(texts)
        )
        indices = np.argmax(probabilities, axis=1)
        return (
            sentiment_model.classes_[indices],
            probabilities[np.arange(len(indices)), indices],
        )

    evaluate_absa_pipeline(
        test,
        aspect_probabilities,
        threshold,
        predict_sentiment,
        MODEL_KEY,
        MODEL_NAME,
        PREDICTIONS / "absa_predictions.csv",
        METRICS / "absa_metrics.csv",
    )
    save_json(
        {
            "status": "completed",
            "model_key": MODEL_KEY,
            "model_name": MODEL_NAME,
            "preprocessing": PREPROCESSING_VERSION,
            "text_column": CLEAN_COL,
            "random_state": 42,
            "train_reviews": len(train),
            "validation_reviews": len(validation),
            "test_reviews": len(test),
            "train_sentiment_examples": len(sentiment_train),
            "validation_sentiment_examples": len(sentiment_val),
            "test_sentiment_examples": len(sentiment_test),
            "aspect_threshold": threshold,
            "vectorizer": {
                **VECTORIZER_CONFIG,
                "ngram_range": list(VECTORIZER_CONFIG["ngram_range"]),
            },
            "classifier": LR_CONFIG,
        },
        OUTPUT / "config.json",
    )
    print(f"Hoàn thành. Kết quả tại {OUTPUT}")

if __name__ == "__main__":
    main()
