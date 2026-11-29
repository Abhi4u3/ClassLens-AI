
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.transcript_analyzer import (
    load_vtt,
    sample_transcript
)
from src.assessment_engine import assess_transcript

load_dotenv(ROOT / ".env")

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


def main():

    results = []

    print("=" * 65)
    print("CLASSLENS AI - MODEL COMPARISON")
    print("=" * 65)

    for model in MODELS:

        print(f"\nMODEL: {model}")
        print("-" * 65)

        for category, expected in CATEGORIES.items():

            files = sorted(
                (DATASET / category).glob("*.vtt")
            )

            if not files:
                continue

            file = files[0]

            try:

                segments = load_vtt(file)
                transcript = sample_transcript(segments)

                start = time.time()

                result = assess_transcript(
                    transcript,
                    model=model
                )

                elapsed = round(
                    time.time() - start, 2
                )

                predicted = result["classification"]

                row = {
                    "model": model,
                    "expected": expected,
                    "predicted": predicted,
                    "score": result["overall_score"],
                    "correct": predicted == expected,
                    "seconds": elapsed,
                    "prompt_tokens": result.get(
                        "prompt_tokens", 0
                    )
                }

                results.append(row)

                print(
                    f"Expected: {expected:10} | "
                    f"Predicted: {predicted:10} | "
                    f"Score: {row['score']:6.2f} | "
                    f"Time: {elapsed}s | "
                    f"Tokens: {row['prompt_tokens']}"
                )

                pd.DataFrame(results).to_csv(
                    OUTPUT / "model_comparison.csv",
                    index=False
                )

            except Exception as error:

                print(
                    f"Failed: {model} / {category} / "
                    f"{type(error).__name__}"
                )

    if not results:
        print("No successful assessments.")
        return

    df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON RESULTS")
    print("=" * 65)

    print(df.to_string(index=False))

    summary = df.groupby("model").agg(
        completed=("correct", "count"),
        accuracy=("correct", "mean"),
        average_seconds=("seconds", "mean")
    )

    summary["accuracy"] *= 100

    print("\nMODEL PERFORMANCE")
    print(summary.round(2).to_string())

    print("\nResults saved locally.")


if __name__ == "__main__":
    main()