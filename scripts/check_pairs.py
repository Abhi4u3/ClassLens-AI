
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.transcript_analyzer import load_vtt

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])

media = pd.read_csv(
    ROOT / "outputs" / "multimodal_features.csv"
)

print("=" * 65)
print("CLASSLENS AI - RECORDING PAIR INSPECTION")
print("=" * 65)

for folder in sorted(DATASET.iterdir()):

    if not folder.is_dir():
        continue

    print("\n" + "=" * 65)
    print("CATEGORY:", folder.name)
    print("=" * 65)

    videos = sorted(folder.glob("*.mp4"))
    transcripts = sorted(folder.glob("*.vtt"))

    print("\nVIDEO FILES:")

    for index, video in enumerate(videos, 1):

        sample_id = f"{folder.name}_{index}"

        row = media[
            media["sample_id"] == sample_id
        ]

        duration = (
            row.iloc[0]["video_duration_minutes"]
            if not row.empty else None
        )

        print(f"Video {index}: {video.name}")
        print(f"Duration: {duration} minutes")

    print("\nTRANSCRIPT FILES:")

    for index, transcript in enumerate(
        transcripts, 1
    ):

        segments = load_vtt(transcript)

        duration = round(
            max(
                (s["end"] for s in segments),
                default=0
            ) / 60,
            2
        )

        print(
            f"Transcript {index}: "
            f"{transcript.name}"
        )

        print(f"Duration: {duration} minutes")

print("\nInspection completed.")