
import os
import sys
import json
import time
from pathlib import Path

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


def main():

    test_categories = {
        "excellent": "Excellent",
        "weak": "Poor"
    }

    results = []

    for folder, expected in test_categories.items():

        files = sorted(
            (DATASET / folder).glob("*.vtt")
        )

        if not files:
            print(f"No transcripts found: {folder}")
            continue

        file = files[0]

        print("\n" + "=" * 60)
        print(f"Testing category: {folder}")
        print(f"Expected classification: {expected}")
        print("Running local AI assessment...")
        print("=" * 60)

        start = time.time()

        try:
            segments = load_vtt(file)

            transcript = sample_transcript(segments)

            result = assess_transcript(transcript)

            elapsed = round(time.time() - start, 2)

            result["expected"] = expected
            result["processing_seconds"] = elapsed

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
                "Processing time:",
                elapsed,
                "seconds"
            )

            print("\nDimension scores:")

            for key, value in result["scores"].items():
                print(f"  {key}: {value}")

        except Exception as error:
            print(
                f"Assessment failed: "
                f"{type(error).__name__}: {error}"
            )

    output_file = OUTPUT / "initial_assessment.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nDetailed results saved locally.")


if __name__ == "__main__":
    main()