import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import matplotlib.pyplot as plt
import pandas as pd

from evaluate import load_dataset
from preprocess import ASPECT_LABELS, CX_COLS, SENTIMENT_LABELS
4
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output/eda"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_dataset()

    # 1) Phân bố khía cạnh
    aspect_counts = (
        data[ASPECT_LABELS]
        .astype(int)
        .sum()
        .rename("count")
        .reset_index()
        .rename(columns={"index": "aspect"})
    )
    aspect_counts.to_csv(OUTPUT / "aspect_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(aspect_counts["aspect"], aspect_counts["count"])
    ax.set_xlabel("Khía cạnh")
    ax.set_ylabel("Số lượng")
    ax.set_title("Phân bố nhãn khía cạnh")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "aspect_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2) Phân bố cảm xúc theo từng khía cạnh
    rows = []
    for aspect in ASPECT_LABELS:
        sentiment_col = CX_COLS[aspect]
        subset = data.loc[data[aspect].astype(int) == 1, sentiment_col]
        counts = subset.value_counts()
        for sentiment in SENTIMENT_LABELS:
            rows.append(
                {
                    "aspect": aspect,
                    "sentiment": sentiment,
                    "count": int(counts.get(sentiment, 0)),
                }
            )

    sentiment_distribution = pd.DataFrame(rows)
    sentiment_distribution.to_csv(
        OUTPUT / "sentiment_distribution.csv",
        index=False,
    )

    pivot = sentiment_distribution.pivot(
        index="aspect",
        columns="sentiment",
        values="count",
    ).fillna(0)
    pivot = pivot.reindex(columns=SENTIMENT_LABELS, fill_value=0)

    ax = pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_xlabel("Khía cạnh")
    ax.set_ylabel("Số lượng")
    ax.set_title("Phân bố cảm xúc theo khía cạnh")
    ax.tick_params(axis="x", rotation=25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(
        OUTPUT / "sentiment_by_aspect.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 3) Phân bố cảm xúc tổng thể trên tất cả cặp aspect-sentiment
    overall = (
        sentiment_distribution.groupby("sentiment", as_index=False)["count"]
        .sum()
        .set_index("sentiment")
        .reindex(SENTIMENT_LABELS, fill_value=0)
        .reset_index()
    )
    overall.to_csv(OUTPUT / "sentiment_overall.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(overall["sentiment"], overall["count"])
    ax.set_xlabel("Cảm xúc")
    ax.set_ylabel("Số lượng")
    ax.set_title("Phân bố cảm xúc tổng thể")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(OUTPUT / "sentiment_overall.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Đã tạo EDA tại: {OUTPUT}")


if __name__ == "__main__":
    main()
