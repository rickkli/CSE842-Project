#!/usr/bin/env python3
"""TF-IDF logistic regression baseline on the same PAN Task 2 splits as RoBERTa."""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import joblib
from datasets import ClassLabel, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline


def clean_text(text):
    text = str(text).replace("_SEP_", " ").replace("\n", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", text).strip()


def compute_metrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, labels=list(range(6)), average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description="Full TF-IDF logistic regression PAN Task 2 baseline")
    parser.add_argument("--data-dir", default="pan25-generative-ai-detection-task2-train")
    parser.add_argument("--output-dir", default="logistic_regression_pan_task2")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    dev_path = data_dir / "dev.jsonl"
    for path in (train_path, dev_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset file: {path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(6))

    # Same complete files, label normalization, and stratified split as RoBERTa.
    raw = load_dataset("json", data_files={"train": str(train_path), "dev": str(dev_path)})

    def normalize_labels(batch):
        return {"label": [int(value) for value in batch["label"]]}

    raw = raw.map(normalize_labels, batched=True, desc="Normalize labels")
    raw = raw.cast_column("label", ClassLabel(names=[str(i) for i in labels]))
    train_val = raw["train"].train_test_split(
        test_size=args.val_fraction, seed=args.seed, stratify_by_column="label"
    )
    train_data = train_val["train"]
    val_data = train_val["test"]
    dev_data = raw["dev"]
    print(f"Examples: train={len(train_data)}, val={len(val_data)}, dev={len(dev_data)}", flush=True)

    # Keep the original notebook's TF-IDF and logistic regression settings.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), max_features=100_000, min_df=5, sublinear_tf=True
        )),
        ("lr", LogisticRegression(
            solver="saga", max_iter=500, random_state=args.seed, class_weight="balanced"
        )),
    ])

    start = time.perf_counter()
    pipeline.fit([clean_text(t) for t in train_data["text"]], train_data["label"])
    training_seconds = time.perf_counter() - start

    val_predictions = pipeline.predict([clean_text(t) for t in val_data["text"]])
    val_metrics = compute_metrics(val_data["label"], val_predictions)
    print(f"Validation: {val_metrics}", flush=True)

    # Evaluate once on the held-out PAN development file, as in RoBERTa.
    start = time.perf_counter()
    y_true = dev_data["label"]
    y_pred = pipeline.predict([clean_text(t) for t in dev_data["text"]])
    dev_seconds = time.perf_counter() - start
    dev_metrics = compute_metrics(y_true, y_pred)
    dev_metrics["dev_runtime"] = dev_seconds
    dev_metrics["dev_samples_per_second"] = len(dev_data) / dev_seconds if dev_seconds > 0 else None

    report = classification_report(
        y_true, y_pred, labels=labels, target_names=[str(i) for i in labels],
        zero_division=0, digits=4,
    )
    print("\nPAN development set classification report:\n" + report, flush=True)

    joblib.dump(pipeline, output_dir / "best_model.joblib")
    (output_dir / "classification_report.txt").write_text(report)
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(confusion_matrix(y_true, y_pred, labels=labels).tolist(), indent=2)
    )
    (output_dir / "metrics.json").write_text(json.dumps({
        "training": {"train_runtime": training_seconds},
        "validation": val_metrics,
        "development": dev_metrics,
    }, indent=2, default=float))
    (output_dir / "training_log.json").write_text(json.dumps([
        {"train_runtime": training_seconds},
        {"eval_accuracy": val_metrics["accuracy"], "eval_f1_macro": val_metrics["f1_macro"]},
    ], indent=2))

    with (output_dir / "dev_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row_index", "true_label", "predicted_label"])
        for i, (actual, predicted) in enumerate(zip(y_true, y_pred)):
            writer.writerow([i, int(actual), int(predicted)])

    print(f"\nFinished. Model and results saved in: {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
