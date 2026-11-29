
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.transcription import transcribe_video

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])

videos = sorted(
    (DATASET / "excellent").glob("*.mp4")
)

if not videos:
    raise FileNotFoundError("No test video found")

video = videos[0]

print("=" * 65)
print("CLASSLENS AI - WHISPER TRANSCRIPTION TEST")
print("=" * 65)

print("Test recording: excellent_1")
print("Model: Whisper Small")
print("Device: CPU")
print("\nStarting transcription...")

start = time.time()

result = transcribe_video(
    str(video),
    model_size="small",
    device="cpu"
)

elapsed = time.time() - start

segments = result["segments"]

print("\n" + "=" * 65)
print("TRANSCRIPTION RESULTS")
print("=" * 65)

print("Detected language:", result["language"])

print(
    "Language probability:",
    result["language_probability"]
)

print("Total segments:", len(segments))

print(
    "Processing time:",
    round(elapsed, 2),
    "seconds"
)

if segments:

    print(
        "Transcript duration:",
        round(segments[-1]["end"] / 60, 2),
        "minutes"
    )

    print(
        "Total words:",
        sum(
            len(segment["text"].split())
            for segment in segments
        )
    )

print("\nTranscription test completed.")