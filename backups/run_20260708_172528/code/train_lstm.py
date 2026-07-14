import argparse
import os
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

os.environ.setdefault("KERAS_BACKEND", "torch")

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
import keras

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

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
    save_training_history,
    sentiment_metrics,
    split_dataset,
)
from preprocess import (
    ASPECT_LABELS,
    CLEAN_COL,
    PREPROCESSING_VERSION,
    SENTIMENT_LABELS,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output/model_2_lstm"
MODELS, METRICS, PREDICTIONS = (
    OUTPUT / "models",
    OUTPUT / "metrics",
    OUTPUT / "predictions",
)
FIGURES = OUTPUT / "figures"
MODEL_KEY, MODEL_NAME = "lstm", "BiLSTM"
CONFIG = {
    "vocab_size": 15000,
    "max_length": 100,
    "embedding_dim": 128,
    "lstm_units": 64,
    "dropout": 0.3,
    "batch_size": 64,
}
LSTM_TUNING_CONFIGS = [
    {
        "config_id": 1,
        "vocab_size": 12000,
        "max_length": 80,
        "embedding_dim": 96,
        "lstm_units": 48,
        "dropout": 0.25,
        "batch_size": 64,
    },
    {
        "config_id": 2,
        "vocab_size": 15000,
        "max_length": 100,
        "embedding_dim": 128,
        "lstm_units": 64,
        "dropout": 0.3,
        "batch_size": 64,
    },
    {
        "config_id": 3,
        "vocab_size": 18000,
        "max_length": 120,
        "embedding_dim": 128,
        "lstm_units": 64,
        "dropout": 0.4,
        "batch_size": 128,
    },
]
TUNING_EPOCHS = 2
TUNING_FRACTION = 0.5

class SimpleTokenizer:
    def __init__(
        self,
        num_words=CONFIG["vocab_size"],
        max_length=CONFIG["max_length"],
    ):
        self.num_words = num_words
        self.max_length = max_length
        self.word_index = {}

    def fit(self, texts):
        counts = Counter(
            word for text in texts for word in str(text).split()
        )
        words = ["<PAD>", "<OOV>"] + [
            word for word, _ in counts.most_common(self.num_words - 2)
        ]
        self.word_index = {word: index for index, word in enumerate(words)}

    def encode(self, texts):
        unknown = self.word_index.get("<OOV>", 1)
        result = np.zeros(
            (len(texts), self.max_length), dtype=np.int32
        )
        for row, text in enumerate(texts):
            sequence = [
                self.word_index.get(word, unknown)
                for word in str(text).split()[: self.max_length]
            ]
            result[row, : len(sequence)] = sequence
        return result

    def export(self):
        return {
            "num_words": self.num_words,
            "max_length": self.max_length,
            "word_index": self.word_index,
        }

def build_model(output_size, multilabel=False, config=None):
    import keras
    from keras import layers

    config = config or CONFIG
    model = keras.Sequential(
        [
            layers.Embedding(config["vocab_size"], config["embedding_dim"]),
            layers.SpatialDropout1D(config["dropout"]),
            layers.Bidirectional(
                layers.LSTM(
                    config["lstm_units"], dropout=config["dropout"]
                )
            ),
            layers.Dense(64, activation="relu"),
            layers.Dropout(config["dropout"]),
            layers.Dense(
                output_size,
                activation="sigmoid" if multilabel else "softmax",
            ),
        ]
    )
    model.compile(
        optimizer="adam",
        loss=(
            "binary_crossentropy"
            if multilabel
            else "sparse_categorical_crossentropy"
        ),
        metrics=["accuracy"],
    )
    return model

def fit(
    model,
    x_train,
    y_train,
    x_validation,
    y_validation,
    epochs,
    weights=None,
    config=None,
    verbose=1,
):
    from keras.callbacks import EarlyStopping

    config = config or CONFIG
    return model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=config["batch_size"],
        class_weight=weights,
        callbacks=[
            EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            )
        ],
        verbose=verbose,
    )

def tuning_sample(data):
    if len(data) <= 1 or TUNING_FRACTION >= 1:
        return data.reset_index(drop=True)
    return data.sample(frac=TUNING_FRACTION, random_state=42).reset_index(drop=True)

def run_tuning(train, validation):
    print("[0/2] Tuning nhanh BiLSTM...")
    rows = []
    tune_train = tuning_sample(train)
    tune_validation = tuning_sample(validation)
    actual_aspect = tune_validation[ASPECT_LABELS].astype(int).to_numpy()

    for config in LSTM_TUNING_CONFIGS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(42 + config["config_id"])
        tokenizer = SimpleTokenizer(
            num_words=config["vocab_size"], max_length=config["max_length"]
        )
        tokenizer.fit(tune_train[CLEAN_COL])
        x_train = tokenizer.encode(tune_train[CLEAN_COL])
        x_validation = tokenizer.encode(tune_validation[CLEAN_COL])
        y_train = tune_train[ASPECT_LABELS].astype("float32").to_numpy()
        y_validation = tune_validation[ASPECT_LABELS].astype("float32").to_numpy()
        model = build_model(len(ASPECT_LABELS), multilabel=True, config=config)
        fit(
            model,
            x_train,
            y_train,
            x_validation,
            y_validation,
            TUNING_EPOCHS,
            config=config,
            verbose=0,
        )
        probabilities = model.predict(x_validation, verbose=0)
        threshold = choose_threshold(y_validation.astype(int), probabilities)
        predicted = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "task": "aspect",
                "config_id": config["config_id"],
                "vocab_size": config["vocab_size"],
                "max_length": config["max_length"],
                "embedding_dim": config["embedding_dim"],
                "lstm_units": config["lstm_units"],
                "dropout": config["dropout"],
                "batch_size": config["batch_size"],
                "validation_metric": "f1_micro",
                "validation_score": f1_score(
                    actual_aspect, predicted, average="micro", zero_division=0
                ),
                "threshold": threshold,
                "tuning_epochs": TUNING_EPOCHS,
                "tuning_fraction": TUNING_FRACTION,
            }
        )

    train_data = build_sentiment_data(tune_train)
    validation_data = build_sentiment_data(tune_validation)
    label_to_id = {label: index for index, label in enumerate(SENTIMENT_LABELS)}
    y_train_sentiment = train_data["sentiment"].map(label_to_id).to_numpy()
    y_validation_sentiment = validation_data["sentiment"].map(label_to_id).to_numpy()

    for config in LSTM_TUNING_CONFIGS:
        keras.backend.clear_session()
        keras.utils.set_random_seed(142 + config["config_id"])
        tokenizer = SimpleTokenizer(
            num_words=config["vocab_size"], max_length=config["max_length"]
        )
        tokenizer.fit(train_data["model_input"])
        classes = np.unique(y_train_sentiment)
        weights = dict(
            zip(
                classes,
                compute_class_weight(
                    class_weight="balanced",
                    classes=classes,
                    y=y_train_sentiment,
                ),
            )
        )
        model = build_model(len(SENTIMENT_LABELS), config=config)
        fit(
            model,
            tokenizer.encode(train_data["model_input"]),
            y_train_sentiment,
            tokenizer.encode(validation_data["model_input"]),
            y_validation_sentiment,
            TUNING_EPOCHS,
            weights,
            config=config,
            verbose=0,
        )
        probabilities = model.predict(
            tokenizer.encode(validation_data["model_input"]), verbose=0
        )
        predicted_ids = np.argmax(probabilities, axis=1)
        predicted = np.array([SENTIMENT_LABELS[index] for index in predicted_ids])
        rows.append(
            {
                "task": "sentiment",
                "config_id": config["config_id"],
                "vocab_size": config["vocab_size"],
                "max_length": config["max_length"],
                "embedding_dim": config["embedding_dim"],
                "lstm_units": config["lstm_units"],
                "dropout": config["dropout"],
                "batch_size": config["batch_size"],
                "validation_metric": "f1_macro",
                "validation_score": f1_score(
                    validation_data["sentiment"],
                    predicted,
                    labels=SENTIMENT_LABELS,
                    average="macro",
                    zero_division=0,
                ),
                "threshold": "",
                "tuning_epochs": TUNING_EPOCHS,
                "tuning_fraction": TUNING_FRACTION,
            }
        )
    pd.DataFrame(rows).to_csv(
        METRICS / "tuning_results.csv", index=False, encoding="utf-8-sig"
    )
    keras.backend.clear_session()

def train_aspects(train, validation, test, epochs):
    print("[1/2] Huấn luyện nhận diện khía cạnh...")
    tokenizer = SimpleTokenizer()
    tokenizer.fit(train[CLEAN_COL])
    x_train = tokenizer.encode(train[CLEAN_COL])
    x_validation = tokenizer.encode(validation[CLEAN_COL])
    x_test = tokenizer.encode(test[CLEAN_COL])
    y_train = train[ASPECT_LABELS].astype("float32").to_numpy()
    y_validation = validation[ASPECT_LABELS].astype("float32").to_numpy()
    actual = test[ASPECT_LABELS].astype(int).to_numpy()
    model = build_model(len(ASPECT_LABELS), multilabel=True)
    history = fit(
        model, x_train, y_train, x_validation, y_validation, epochs
    )
    save_training_history(
        history,
        FIGURES / "aspect_training_history.png",
        f"{MODEL_NAME} - Lịch sử huấn luyện khía cạnh",
    )
    threshold = choose_threshold(
        y_validation.astype(int), model.predict(x_validation, verbose=0)
    )
    probabilities = model.predict(x_test, verbose=0)
    predicted = (probabilities >= threshold).astype(int)
    metrics = aspect_metrics(
        MODEL_KEY, MODEL_NAME, actual, predicted, threshold
    )
    metrics["epochs_run"] = len(history.history["loss"])
    pd.DataFrame([metrics]).to_csv(
        METRICS / "aspect_metrics.csv", index=False
    )
    save_aspect_predictions(
        test,
        actual,
        predicted,
        probabilities,
        PREDICTIONS / "aspect_predictions.csv",
    )
    model.save(MODELS / "aspect_model.keras")
    save_pickle(tokenizer.export(), MODELS / "aspect_preprocessor.pkl")
    save_json({"labels": ASPECT_LABELS}, MODELS / "aspect_labels.json")
    return probabilities, threshold

def train_sentiments(train, validation, test, epochs):
    print("[2/2] Huấn luyện cảm xúc theo khía cạnh...")
    train_data = build_sentiment_data(train)
    validation_data = build_sentiment_data(validation)
    test_data = build_sentiment_data(test)
    label_to_id = {
        label: index for index, label in enumerate(SENTIMENT_LABELS)
    }
    y_train = train_data["sentiment"].map(label_to_id).to_numpy()
    y_validation = (
        validation_data["sentiment"].map(label_to_id).to_numpy()
    )
    y_test = test_data["sentiment"].map(label_to_id).to_numpy()
    tokenizer = SimpleTokenizer()
    tokenizer.fit(train_data["model_input"])
    classes = np.unique(y_train)
    weights = dict(
        zip(
            classes,
            compute_class_weight(
                class_weight="balanced", classes=classes, y=y_train
            ),
        )
    )
    model = build_model(len(SENTIMENT_LABELS))
    history = fit(
        model,
        tokenizer.encode(train_data["model_input"]),
        y_train,
        tokenizer.encode(validation_data["model_input"]),
        y_validation,
        epochs,
        weights,
    )
    save_training_history(
        history,
        FIGURES / "sentiment_training_history.png",
        f"{MODEL_NAME} - Lịch sử huấn luyện cảm xúc",
    )
    probabilities = model.predict(
        tokenizer.encode(test_data["model_input"]), verbose=0
    )
    predicted_ids = np.argmax(probabilities, axis=1)
    predicted = np.array([SENTIMENT_LABELS[index] for index in predicted_ids])
    actual = np.array([SENTIMENT_LABELS[index] for index in y_test])
    confidence = probabilities[np.arange(len(predicted_ids)), predicted_ids]
    metrics = sentiment_metrics(
        MODEL_KEY, MODEL_NAME, actual, predicted
    )
    metrics["epochs_run"] = len(history.history["loss"])
    pd.DataFrame([metrics]).to_csv(
        METRICS / "sentiment_metrics.csv", index=False
    )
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
    model.save(MODELS / "sentiment_model.keras")
    save_pickle(tokenizer.export(), MODELS / "sentiment_preprocessor.pkl")
    save_json(
        {"labels": SENTIMENT_LABELS}, MODELS / "sentiment_labels.json"
    )
    return model, tokenizer, train_data, validation_data, test_data

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình BiLSTM.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Bỏ qua bước tuning nhanh và giữ nguyên tuning_results.csv hiện có.",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs phải lớn hơn 0.")
    try:
        import keras
        import torch
    except ModuleNotFoundError as error:
        raise SystemExit(f"Thiếu thư viện huấn luyện: {error}") from error
    keras.utils.set_random_seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    for directory in (MODELS, METRICS, PREDICTIONS, FIGURES):
        directory.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    train, validation, test = split_dataset(data)
    print(
        f"BILSTM: train={len(train)}, validation={len(validation)}, "
        f"test={len(test)}"
    )
    if not args.skip_tuning:
        run_tuning(train, validation)
        keras.utils.set_random_seed(42)
        torch.manual_seed(42)
        np.random.seed(42)
    aspect_probabilities, threshold = train_aspects(
        train, validation, test, args.epochs
    )
    sentiment_model, tokenizer, sentiment_train, sentiment_val, sentiment_test = (
        train_sentiments(train, validation, test, args.epochs)
    )

    def predict_sentiment(texts):
        probabilities = sentiment_model.predict(
            tokenizer.encode(texts), verbose=0
        )
        indices = np.argmax(probabilities, axis=1)
        return (
            np.array([SENTIMENT_LABELS[index] for index in indices]),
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
            "epochs": args.epochs,
            "train_reviews": len(train),
            "validation_reviews": len(validation),
            "test_reviews": len(test),
            "train_sentiment_examples": len(sentiment_train),
            "validation_sentiment_examples": len(sentiment_val),
            "test_sentiment_examples": len(sentiment_test),
            "aspect_threshold": threshold,
            "aspect_hyperparameters": CONFIG,
            "sentiment_hyperparameters": CONFIG,
            **CONFIG,
        },
        OUTPUT / "config.json",
    )
    print(f"Hoàn thành. Kết quả tại {OUTPUT}")

if __name__ == "__main__":
    main()
