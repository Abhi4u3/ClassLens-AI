
import os
import sys
import json
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.transcript_analyzer import (
    load_vtt,
    sample_transcript
)

from src.evidence_engine import assess_evidence

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

CATEGORIES = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor"
}

MODEL = "qwen2.5:3b"


def main():

    results = []

    print("=" * 65)
    print("CLASSLENS AI - BEHAVIOURAL ASSESSMENT")
    print("=" * 65)

    for category, expected in CATEGORIES.items():

        files = sorted(
            (DATASET / category).glob("*.vtt")
        )

        if not files:
            continue

        print("\n" + "=" * 65)
        print(f"Expected: {expected}")
        print(f"Model: {MODEL}")
        print("Analyzing classroom behaviours...")

        try:
            segments = load_vtt(files[0])

            transcript = sample_transcript(
                segments,
                window_seconds=90
            )

            result = assess_evidence(
                transcript,
                model=MODEL
            )

            result["expected"] = expected

            results.append(result)

            print(
                "Predicted:",
                result["classification"]
            )

            print(
                "Overall score:",
                result["overall_score"]
            )

            print(
                "Evidence coverage:",
                result["evidence_coverage"],
                "%"
            )

            print(
                "Processing time:",
                result["processing_seconds"],
                "seconds"
            )

            print(
                "Prompt tokens:",
                result["prompt_tokens"]
            )

            print("\nDetected behaviours:")

            for key, item in result["behaviours"].items():

                print(
                    f"  {key:25} "
                    f"{item['level']:12} "
                    f"Score: {item['score']}"
                )

        except Exception as error:

            print(
                f"FAILED: {type(error).__name__}: "
                f"{error}"
            )

    output_file = OUTPUT / "evidence_assessment.json"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    correct = sum(
        r["classification"] == r["expected"]
        for r in results
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT SUMMARY")
    print("=" * 65)

    print(f"Attempted: {len(CATEGORIES)}")
    print(f"Completed: {len(results)}")
    print(f"Correct: {correct}")

    print(
        f"Accuracy including failures: "
        f"{correct / len(CATEGORIES) * 100:.2f}%"
    )

    print("Detailed results saved locally.")


if __name__ == "__main__":
    main()