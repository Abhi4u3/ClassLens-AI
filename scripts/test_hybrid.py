
import os
import sys
import json
import traceback
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.transcript_analyzer import load_vtt
from src.hybrid_engine import assess_classroom

DATASET = Path(os.environ["DATASET_PATH"])

OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

CATEGORIES = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor"
}

results = []

print("=" * 65)
print("CLASSLENS AI - HYBRID ASSESSMENT TEST")
print("=" * 65)

print(
    "Assessment model:",
    os.getenv("ASSESSMENT_MODEL", "Not configured")
)


def show_progress(progress, message):

    print(
        f"[{progress * 100:.0f}%] "
        f"{message}",
        flush=True
    )


for category, expected in CATEGORIES.items():

    transcripts = sorted(
        (DATASET / category).glob("*.vtt")
    )

    if not transcripts:

        print(f"No transcripts found for {category}")
        continue

    print("\n" + "-" * 65)

    print("Expected classification:", expected)

    try:

        segments = load_vtt(transcripts[0])

        print("Transcript segments:", len(segments))

        result = assess_classroom(
            segments,
            progress_callback=show_progress
        )

        predicted = result["classification"]

        print("\nPredicted:", predicted)

        print(
            "Overall score:",
            result["overall_score"]
        )

        print(
            "Evidence coverage:",
            result["evidence_coverage"]
        )

        print(
            "Validated observations:",
            len(result["observations"])
        )

        print(
            "Processing time:",
            result["processing_seconds"]
        )

        print(
            "Section errors:",
            result["errors"]
        )

        print("\nCriterion scores:")

        for criterion, score in result["scores"].items():

            print(f"{criterion}: {score}")

        results.append({
            **result,
            "expected": expected,
            "predicted": predicted,
            "correct": expected == predicted
        })

    except Exception as error:

        print("\n" + "!" * 65)
        print("ASSESSMENT ERROR")
        print("!" * 65)

        print("Error type:", type(error).__name__)
        print("Error message:", str(error))

        print("\nFULL TRACEBACK:")

        traceback.print_exc(file=sys.stdout)

        print("!" * 65)

        results.append({
            "expected": expected,
            "predicted": None,
            "correct": False,
            "error": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc()
        })


correct = sum(
    result["correct"]
    for result in results
)

failed = sum(
    "error" in result
    for result in results
)

classified = sum(
    result.get("predicted") is not None
    for result in results
)

print("\n" + "=" * 65)
print("HYBRID ASSESSMENT SUMMARY")
print("=" * 65)

print("Total recordings:", len(results))
print("Successful classifications:", classified)
print("Failed assessments:", failed)

print(
    f"Correct predictions: "
    f"{correct}/{len(CATEGORIES)}"
)

if failed == len(results) or not results:

    print(
        "Exploratory accuracy: N/A "
        "(No successful assessments)"
    )

else:

    print(
        f"Exploratory accuracy: "
        f"{correct / len(CATEGORIES) * 100:.2f}%"
    )


with open(
    OUTPUT / "hybrid_test_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved locally.")