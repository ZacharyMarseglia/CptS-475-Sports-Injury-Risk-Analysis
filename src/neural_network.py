"""Neural network (MLP) model for the sports injury pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.features import add_engineered_features
from src.run_analysis import build_preprocessor, load_and_profile, prepare_target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to the input CSV")
    parser.add_argument("--target", required=True, help="Binary injury target column")
    parser.add_argument("--positive-label", help="Value to treat as the injured class")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--hidden-layers", default="64,32", help="Comma-separated layer sizes")
    parser.add_argument("--max-iter", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    frame, _ = load_and_profile(args.data, args.target)
    frame = frame.drop_duplicates().dropna(subset=[args.target]).copy()
    y, mapping = prepare_target(frame[args.target], args.positive_label)
    X = frame.drop(columns=[args.target])

    # Same identifier-column rule as run_analysis.py
    identifier_columns = [
        column
        for column in X
        if X[column].notna().sum()
        and X[column].nunique() == X[column].notna().sum()
        and (
            str(column).lower() in {"id", "athlete_id", "player_id", "record_id"}
            or X[column].dtype == "object"
        )
    ]
    X = X.drop(columns=identifier_columns)
    # Keep only clean numeric features (no text, IDs, ranks or fantasy columns)
    fantasy = {"NBA_FANTASY_PTS", "WNBA_FANTASY_PTS", "FP_HIGH_SCORE"}
    X = X.select_dtypes("number")
    X = X.drop(
        columns=[
            c for c in X
            if str(c).endswith("_RANK")
            or c in fantasy
            or "player_id" in str(c).lower()
            or "game_id" in str(c).lower()
        ]
    )
    print(f"Using {X.shape[1]} features")
    X, _ = add_engineered_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    layers = tuple(int(size) for size in args.hidden_layers.split(","))
    model = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_train)),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=layers,
                    max_iter=args.max_iter,
                    random_state=args.random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": "Neural Network (MLP)",
        "hidden_layers": args.hidden_layers,
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
        "baseline_accuracy": 1 - y_test.mean(),
        "baseline_pr_auc": y_test.mean(),
    }
    pd.DataFrame([metrics]).to_csv(args.results_dir / "neural_network_metrics.csv", index=False)
    print(pd.DataFrame([metrics]).T.to_string(header=False))
    print(f"Target mapping: {mapping}")
    print(f"Saved metrics to {args.results_dir / 'neural_network_metrics.csv'}")


if __name__ == "__main__":
    main()
