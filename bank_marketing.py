"""Run with Python after installing pandas, matplotlib, and scikit-learn."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def run(output_dir, archive=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    if archive is None:
        with urlopen(URL, timeout=30) as response:
            archive = BytesIO(response.read())
    with ZipFile(archive) as outer, ZipFile(BytesIO(outer.read("bank.zip"))) as inner:
        with inner.open("bank-full.csv") as csv_file:
            data = pd.read_csv(csv_file, sep=";")

    y = data["y"].eq("yes").astype(int)
    X = data.drop(columns=["y", "duration"])
    train_x, test_x, train_y, test_y = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Rows: {len(data)}, inputs: {X.shape[1]}, positives: {y.sum()}")
    print(f"Train: {len(train_y)}, test: {len(test_y)}, test positives: {test_y.sum()}")
    print(f"Blank values: {data.isna().sum().sum()}, duplicate rows: {data.duplicated().sum()}")
    print(f"Majority-class accuracy: {1-test_y.mean():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout="constrained")
    train_y.value_counts().sort_index().rename(index={0: "No", 1: "Yes"}).plot.bar(
        ax=axes[0], color=["#32687b", "#b86532"], rot=0, title="Training outcomes"
    )
    axes[0].set_ylabel("Records")
    prior = train_x.assign(subscribed=train_y).groupby("poutcome")["subscribed"].agg(["mean", "size"])
    (prior["mean"] * 100).plot.bar(ax=axes[1], color="#32687b", rot=0, title="Subscription by prior outcome")
    axes[1].set(xlabel="", ylabel="Subscribed (%)", ylim=(0, 78))
    for position, rate in enumerate(prior["mean"] * 100):
        axes[1].text(position, rate + 1, f"{rate:.1f}%", ha="center", fontsize=8)
    fig.savefig(output_dir / "data.png", dpi=180)
    plt.close(fig)
    print(prior)

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.1), layout="constrained")
    metrics = []
    models = [
        ("Logistic regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Decision tree", DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=42)),
    ]
    for axis, (name, estimator) in zip(axes, models):
        preprocess = ColumnTransformer([
            ("numeric", StandardScaler(), make_column_selector(dtype_include="number")),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
        ])
        model = make_pipeline(preprocess, estimator)
        model.fit(train_x, train_y)
        predicted = model.predict(test_x)
        probability = model.predict_proba(test_x)[:, 1]
        # Keep the same test-row order when model scores tie.
        ranked_rows = np.argsort(-probability, kind="stable")
        subscribers = test_y.to_numpy()
        budget_hits = {
            budget: int(subscribers[ranked_rows[:budget]].sum())
            for budget in (250, 500, 1000)
        }
        matrix = confusion_matrix(test_y, predicted).tolist()
        metrics.append({
            "model": name, "accuracy": accuracy_score(test_y, predicted),
            "precision": precision_score(test_y, predicted), "recall": recall_score(test_y, predicted),
            "ap": average_precision_score(test_y, probability), "matrix": matrix,
            "budget_hits": budget_hits,
        })
        ConfusionMatrixDisplay(confusion_matrix(test_y, predicted), display_labels=["No", "Yes"]).plot(
            ax=axis, cmap="Blues", colorbar=False, values_format="d"
        )
        axis.set_title(name)
    fig.savefig(output_dir / "results.png", dpi=180)
    plt.close(fig)
    for row in metrics:
        print(row)
    return metrics


if __name__ == "__main__":
    run(Path("figures"))
