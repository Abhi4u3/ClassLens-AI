
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.transcript_analyzer import load_vtt
import src.hybrid_engine as engine

DATASET = Path(os.environ["DATASET_PATH"])
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

MODELS = [
    "qwen2.5:3b",
    "gemma3:4b",
    "llama3:latest"
]

CATEGORIES = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor"
}

results = []

print("=" * 65)
print("CLASSLENS AI - HYBRID MODEL COMPARISON")
print("=" * 65)

for model in MODELS:

    engine.MODEL = model

    print("\n" + "=" * 65)
    print("MODEL:", model)
    print("=" * 65)

    for category, expected in CATEGORIES.items():

        transcripts = sorted(
            (DATASET / category).glob("*.vtt")
        )

        if len(transcripts) < 2:
            continue

        # Use the second recording in each category.
        transcript = transcripts[1]

        print("\nExpected:", expected)

        start = time.time()

        try:

            segments = load_vtt(transcript)

            result = engine.assess_classroom(
                segments
            )

            predicted = result.get(
                "classification"
            )

            coverage = result.get(
                "evidence_coverage", 0
            )

            observations = result.get(
                "observations", []
            )

            improvements = result.get(
                "improvements", []
            )

            elapsed = round(
                time.time() - start, 2
            )

            row = {
                "model": model,
                "expected": expected,
                "predicted": predicted,
                "score": result.get(
                    "overall_score"
                ),
                "coverage": coverage,
                "observations": len(observations),
                "improvements": len(improvements),
                "errors": len(
                    result.get("errors", [])
                ),
                "correct": predicted == expected,
                "seconds": elapsed
            }

            results.append(row)

            print("Predicted:", predicted)
            print("Score:", row["score"])
            print("Coverage:", coverage)
            print("Observations:", len(observations))
            print("Improvements:", len(improvements))
            print("Errors:", row["errors"])
            print("Time:", elapsed)

            print("\nCriterion scores:")

            for key, value in result.get(
                "scores", {}
            ).items():

                print(f"{key}: {value}")

        except Exception as error:

            print(
                "FAILED:",
                type(error).__name__
            )

            results.append({
                "model": model,
                "expected": expected,
                "predicted": None,
                "score": None,
                "coverage": 0,
                "observations": 0,
                "improvements": 0,
                "errors": 1,
                "correct": False,
                "seconds": round(
                    time.time() - start, 2
                )
            })

        pd.DataFrame(results).to_csv(
            OUTPUT / "hybrid_model_comparison.csv",
            index=False
        )

    # Release the current model before
    # testing another model.
    try:

        engine.client.generate(
            model=model,
            prompt="",
            keep_alive=0
        )

    except Exception:

        pass


df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

if not df.empty:

    summary = df.groupby("model").agg(
        accuracy=("correct", "mean"),
        mean_coverage=("coverage", "mean"),
        mean_observations=("observations", "mean"),
        mean_improvements=("improvements", "mean"),
        total_errors=("errors", "sum"),
        mean_seconds=("seconds", "mean")
    )

    summary["accuracy"] *= 100

    print(summary.round(2).to_string())

    summary.to_csv(
        OUTPUT / "hybrid_model_summary.csv"
    )

print("\nComparison completed.")