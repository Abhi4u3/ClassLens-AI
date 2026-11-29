
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.transcript_analyzer import load_vtt
import src.hybrid_engine as engine

engine.MODEL = "gemma3:4b"

DATASET = Path(os.environ["DATASET_PATH"])

transcripts = sorted(
    (DATASET / "weak").glob("*.vtt")
)

segments = load_vtt(transcripts[1])

print("=" * 65)
print("CLASSLENS AI - GEMMA OBSERVATION INSPECTION")
print("=" * 65)

result = engine.assess_classroom(segments)

print("\nExpected: Poor")
print("Predicted:", result["classification"])
print("Score:", result["overall_score"])
print("Coverage:", result["evidence_coverage"])

print("\nSTRENGTHS")
print("-" * 65)

for index, item in enumerate(
    result["strengths"], 1
):
    print(f"{index}. {item}")

print("\nAREAS FOR IMPROVEMENT")
print("-" * 65)

for index, item in enumerate(
    result["improvements"], 1
):
    print(f"{index}. {item}")

print("\nTIMESTAMPED OBSERVATIONS")
print("-" * 65)

for item in result["observations"]:

    print(
        f"\nTimestamp: {item['timestamp']}"
    )

    print(
        f"Criterion: {item['criterion']}"
    )

    print(
        f"Level: {item['level']}"
    )

    print(
        f"Observation: {item['observation']}"
    )

print("\nInspection completed.")