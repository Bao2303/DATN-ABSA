import argparse
import json
import os
import pickle
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch

import numpy as np

from preprocess import (
    ASPECT_LABELS,
    PREPROCESSING_VERSION,
    make_sentiment_input,
    preprocess_text,
)

ROOT = Path(__file__).resolve().parent
MODEL_INFO = {
    "lr": ("Logistic Regression", ROOT / "output/model_1_logistic_regression"),
    "lstm": ("BiLSTM", ROOT / "output/model_2_lstm"),
}
ASPECT_DISPLAY = {
    "nhan_su_dich_vu": "Nhân sự / Dịch vụ",
    "lich_trinh_di_chuyen_luu_tru": "Lịch trình / Di chuyển / Lưu trú",
    "an_uong_gia_ca": "Ăn uống / Giá cả",
    "trai_nghiem_diem_den": "Trải nghiệm / Điểm đến",
}
SENTIMENT_DISPLAY = {
    "rat_tich_cuc": "RẤT TÍCH CỰC",
    "tich_cuc": "TÍCH CỰC",
    "trung_lap": "TRUNG LẬP",
    "tieu_cuc": "TIÊU CỰC",
}

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_pickle(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)

def available(model_key):
    path = MODEL_INFO[model_key][1] / "config.json"
    if not path.exists():
        return False
    try:
        config = load_json(path)
        return (
            config.get("status") == "completed"
            and config.get("preprocessing") == PREPROCESSING_VERSION
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False

def pick_aspects(probabilities, threshold):
    indices = np.where(np.asarray(probabilities) >= threshold)[0].tolist()
    if not indices:
        indices = [int(np.argmax(probabilities))]
    return [(ASPECT_LABELS[index], float(probabilities[index])) for index in indices]

def load_lr(directory, threshold):
    models = directory / "models"
    aspect_model = load_pickle(models / "aspect_model.pkl")
    aspect_prep = load_pickle(models / "aspect_preprocessor.pkl")
    sentiment_model = load_pickle(models / "sentiment_model.pkl")
    sentiment_prep = load_pickle(models / "sentiment_preprocessor.pkl")

    def predict(text):
        aspect_prob = aspect_model.predict_proba(
            aspect_prep.transform([preprocess_text(text)])
        )[0]
        results = []
        for aspect, aspect_score in pick_aspects(aspect_prob, threshold):
            probabilities = sentiment_model.predict_proba(
                sentiment_prep.transform([make_sentiment_input(text, aspect)])
            )[0]
            index = int(np.argmax(probabilities))
            results.append(
                {
                    "aspect": aspect,
                    "aspect_probability": aspect_score,
                    "sentiment": str(sentiment_model.classes_[index]),
                    "sentiment_probability": float(probabilities[index]),
                }
            )
        return results

    return predict

def encode(texts, tokenizer, max_length):
    word_index = tokenizer["word_index"]
    unknown = word_index.get("<OOV>", 1)
    result = np.zeros((len(texts), max_length), dtype=np.int32)
    for row, text in enumerate(texts):
        sequence = [
            word_index.get(word, unknown)
            for word in str(text).split()[:max_length]
        ]
        result[row, : len(sequence)] = sequence
    return result

def load_lstm(directory, threshold, config):
    try:
        import keras
    except ModuleNotFoundError as error:
        raise ImportError("Thiếu keras để chạy BiLSTM.") from error
    models = directory / "models"
    aspect_model = keras.models.load_model(models / "aspect_model.keras")
    aspect_prep = load_pickle(models / "aspect_preprocessor.pkl")
    sentiment_model = keras.models.load_model(models / "sentiment_model.keras")
    sentiment_prep = load_pickle(models / "sentiment_preprocessor.pkl")
    sentiment_labels = load_json(models / "sentiment_labels.json")["labels"]
    aspect_length = config["aspect_hyperparameters"]["max_length"]
    sentiment_length = config["sentiment_hyperparameters"]["max_length"]

    def predict(text):
        aspect_prob = aspect_model.predict(
            encode([preprocess_text(text)], aspect_prep, aspect_length),
            verbose=0,
        )[0]
        results = []
        for aspect, aspect_score in pick_aspects(aspect_prob, threshold):
            probabilities = sentiment_model.predict(
                encode(
                    [make_sentiment_input(text, aspect)],
                    sentiment_prep,
                    sentiment_length,
                ),
                verbose=0,
            )[0]
            index = int(np.argmax(probabilities))
            results.append(
                {
                    "aspect": aspect,
                    "aspect_probability": aspect_score,
                    "sentiment": sentiment_labels[index],
                    "sentiment_probability": float(probabilities[index]),
                }
            )
        return results

    return predict

def load_predictor(model_key):
    if not available(model_key):
        raise FileNotFoundError("Mô hình chưa được huấn luyện bằng pipeline hiện tại.")
    _, directory = MODEL_INFO[model_key]
    config = load_json(directory / "config.json")
    threshold = float(config.get("aspect_threshold", 0.5))
    predictor = (
        load_lr(directory, threshold)
        if model_key == "lr"
        else load_lstm(directory, threshold, config)
    )
    return predictor, threshold

def choose_model():
    best = ROOT / "output/comparison/best_model.txt"
    if best.exists():
        key = best.read_text(encoding="utf-8").strip()
        if key in MODEL_INFO and available(key):
            return key
    return next((key for key in ("lstm", "lr") if available(key)), None)

def show(text, predictor):
    if not preprocess_text(text):
        print("Bình luận rỗng.")
        return
    print("\nKẾT QUẢ PHÂN TÍCH")
    for index, result in enumerate(predictor(text), 1):
        print(
            f"{index}. {ASPECT_DISPLAY[result['aspect']]} "
            f"({result['aspect_probability'] * 100:.2f}%)"
        )
        print(
            f"   {SENTIMENT_DISPLAY.get(result['sentiment'], result['sentiment'])} "
            f"({result['sentiment_probability'] * 100:.2f}%)"
        )

def main():
    parser = argparse.ArgumentParser(description="Demo phân tích bình luận.")
    parser.add_argument("--model", choices=list(MODEL_INFO))
    parser.add_argument("--text")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()
    if args.list_models:
        for key, (name, _) in MODEL_INFO.items():
            print(f"{key}: {name} - {'sẵn sàng' if available(key) else 'chưa chạy'}")
        return
    model_key = args.model or choose_model()
    if model_key is None:
        print("Chưa có mô hình phù hợp. Hãy huấn luyện mô hình trước.")
        return
    try:
        predictor, threshold = load_predictor(model_key)
    except (OSError, ValueError, ImportError) as error:
        print(f"Không thể nạp mô hình: {error}")
        return
    print(
        f"DEMO ABSA - {MODEL_INFO[model_key][0]} "
        f"(ngưỡng khía cạnh {threshold:.2f})"
    )
    if args.text is not None:
        show(args.text, predictor)
        return
    print("Nhập bình luận; nhập q để thoát.")
    while True:
        try:
            text = input("\nBình luận: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"q", "quit", "exit"}:
            break
        show(text, predictor)

if __name__ == "__main__":
    main()
