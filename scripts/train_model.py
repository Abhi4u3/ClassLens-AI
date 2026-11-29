
import sys
import os
import re
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dotenv import load_dotenv

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.model_selection import (
    LeaveOneGroupOut,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])

OUTPUT = ROOT / "outputs"
MODELS_DIR = ROOT / "models"

OUTPUT.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


# Selected numerical features.
# Recording identifiers and labels are excluded.

FEATURES = [
    "words_per_minute",
    "questions_per_minute",
    "encouragement_per_minute",
    "homework_mentions",
    "quiet_percentage",
    "mean_active_volume_db",
    "volume_variation_db",
    "average_brightness",
    "dark_frame_percentage",
    "average_sharpness"
]


LABELS = [
    "Poor",
    "Average",
    "Good",
    "Excellent"
]


def build_group_mapping():

    mapping = {}

    for folder in sorted(DATASET.iterdir()):

        if not folder.is_dir():
            continue

        videos = sorted(folder.glob("*.mp4"))

        for index, video in enumerate(videos, 1):

            sample_id = f"{folder.name}_{index}"

            match = re.search(
                r"\bb\d+\b",
                video.stem.lower()
            )

            group = (
                match.group()
                if match
                else sample_id
            )

            mapping[sample_id] = group

    return mapping


def build_pipeline(estimator):

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            estimator
        )
    ])


def main():

    print("=" * 65)
    print("CLASSLENS AI - MACHINE LEARNING TRAINING")
    print("=" * 65)

    df = pd.read_csv(
        OUTPUT / "training_dataset.csv"
    )

    if len(df) < 8:
        raise ValueError(
            "Expected eight labelled recordings"
        )

    missing = [
        feature
        for feature in FEATURES
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    X = df[FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = df["label"]

    group_mapping = build_group_mapping()

    groups = df["sample_id"].map(
        group_mapping
    )

    if groups.isna().any():
        raise ValueError(
            "Recording group mapping incomplete"
        )

    cv = LeaveOneGroupOut()

    print(f"\nTraining samples: {len(df)}")
    print(f"Selected features: {len(FEATURES)}")
    print(f"Recording groups: {groups.nunique()}")

    print("\nClass distribution:")
    print(y.value_counts().to_string())

    models = {
        "Dummy Baseline": build_pipeline(
            DummyClassifier(
                strategy="uniform",
                random_state=42
            )
        ),

        "Logistic Regression": build_pipeline(
            LogisticRegression(
                C=0.1,
                max_iter=2000,
                random_state=42
            )
        ),

        "KNN": build_pipeline(
            KNeighborsClassifier(
                n_neighbors=3,
                weights="distance"
            )
        ),

        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=3,
                min_samples_leaf=1,
                random_state=42
            )
        )
    }

    results = []
    predictions = []
    reports = {}

    for name, model in models.items():

        print("\n" + "-" * 65)
        print(f"Evaluating: {name}")

        start = time.time()

        predicted = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=cv
        )

        accuracy = accuracy_score(
            y,
            predicted
        )

        macro_f1 = f1_score(
            y,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        elapsed = round(
            time.time() - start,
            2
        )

        correct = int(
            np.sum(
                y.to_numpy() == predicted
            )
        )

        result = {
            "model": name,
            "accuracy": round(
                accuracy * 100, 2
            ),
            "macro_f1": round(
                macro_f1, 4
            ),
            "correct": correct,
            "total": len(df),
            "seconds": elapsed
        }

        results.append(result)

        print(
            f"Accuracy: {accuracy * 100:.2f}%"
        )

        print(
            f"Macro F1: {macro_f1:.4f}"
        )

        print(
            f"Correct predictions: "
            f"{correct}/{len(df)}"
        )

        print("\nIndividual predictions:")

        for sample_id, actual, prediction in zip(
            df["sample_id"],
            y,
            predicted
        ):

            status = (
                "CORRECT"
                if actual == prediction
                else "INCORRECT"
            )

            print(
                f"{sample_id:15} | "
                f"Actual: {actual:10} | "
                f"Predicted: {prediction:10} | "
                f"{status}"
            )

            predictions.append({
                "model": name,
                "sample_id": sample_id,
                "actual": actual,
                "predicted": prediction,
                "correct": actual == prediction
            })

        reports[name] = {
            "confusion_matrix": confusion_matrix(
                y,
                predicted,
                labels=LABELS
            ).tolist(),

            "classification_report":
                classification_report(
                    y,
                    predicted,
                    labels=LABELS,
                    output_dict=True,
                    zero_division=0
                )
        }

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["macro_f1", "accuracy"],
        ascending=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON RESULTS")
    print("=" * 65)

    print(
        results_df.to_string(index=False)
    )

    results_df.to_csv(
        OUTPUT / "ml_model_comparison.csv",
        index=False
    )

    pd.DataFrame(predictions).to_csv(
        OUTPUT / "ml_predictions.csv",
        index=False
    )

    with open(
        OUTPUT / "ml_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4
        )

    # Select the best non-dummy candidate.
    # This is exploratory model selection.

    candidates = results_df[
        results_df["model"] != "Dummy Baseline"
    ]

    best_name = candidates.iloc[0]["model"]

    best_model = models[best_name]

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING")
    print("=" * 65)

    print(f"Selected candidate: {best_name}")

    # Refit selected candidate on all eight
    # labelled recordings for deployment.

    best_model.fit(X, y)

    model_bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": FEATURES,
        "labels": LABELS,
        "training_samples": len(df),
        "evaluation_method": "LeaveOneGroupOut",
        "experimental": True
    }

    model_path = (
        MODELS_DIR / "classlens_model.pkl"
    )

    joblib.dump(
        model_bundle,
        model_path
    )

    print(
        "\nModel saved successfully:"
    )

    print(model_path)

    print(
        "\nWARNING: Evaluation is exploratory "
        "because the labelled dataset is very small."
    )

    print(
        "Model selection and evaluation used "
        "the same development dataset."
    )


if __name__ == "__main__":
    main()