
import os
import re
from pathlib import Path

import pandas as pd
import webvtt
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

dataset_path = os.getenv("DATASET_PATH")

if not dataset_path:
    raise ValueError("DATASET_PATH is missing from .env")

DATASET = Path(dataset_path)
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

if not DATASET.is_dir():
    raise FileNotFoundError("Dataset folder not found")


def timestamp_to_seconds(timestamp):
    hours, minutes, seconds = timestamp.split(":")

    return (
        int(hours) * 3600
        + int(minutes) * 60
        + float(seconds)
    )


def analyze_transcript(file_path, category, sample_id):
    captions = list(webvtt.read(str(file_path)))

    if not captions:
        raise ValueError("Empty transcript")

    transcript = " ".join(
        caption.text for caption in captions
    )

    duration = max(
        timestamp_to_seconds(caption.end)
        for caption in captions
    )

    words = re.findall(r"\b\w+\b", transcript)
    word_count = len(words)

    duration_minutes = duration / 60

    return {
        "sample_id": sample_id,
        "category": category,
        "duration_minutes": round(duration_minutes, 2),
        "word_count": word_count,
        "words_per_minute": round(
            word_count / max(duration_minutes, 0.01), 2
        ),
        "caption_count": len(captions),
        "question_marks": transcript.count("?"),
        "homework_mentions": len(
            re.findall(
                r"\b(homework|assignment|home work)\b",
                transcript,
                re.IGNORECASE
            )
        ),
        "encouragement_mentions": len(
            re.findall(
                r"\b(very good|well done|excellent|great job|"
                r"good job|wonderful|brilliant)\b",
                transcript,
                re.IGNORECASE
            )
        )
    }


def main():
    results = []

    print("\n" + "=" * 60)
    print("CLASSLENS AI - DATASET EXPLORATION")
    print("=" * 60)

    for folder in sorted(DATASET.iterdir()):

        if not folder.is_dir():
            continue

        category = folder.name

        videos = list(folder.glob("*.mp4"))
        transcripts = sorted(folder.glob("*.vtt"))

        print(f"\nCategory: {category.upper()}")
        print(f"Videos: {len(videos)}")
        print(f"Transcripts: {len(transcripts)}")

        for index, transcript in enumerate(transcripts, 1):
            sample_id = f"{category}_{index}"

            try:
                result = analyze_transcript(
                    transcript,
                    category,
                    sample_id
                )

                results.append(result)

                print(
                    f"  Analyzed: {sample_id}"
                    f" | {result['duration_minutes']} min"
                    f" | {result['word_count']} words"
                )

            except Exception as error:
                print(
                    f"  Error processing {sample_id}: "
                    f"{type(error).__name__}"
                )

    if not results:
        print("No transcripts were analyzed.")
        return

    df = pd.DataFrame(results)

    output_file = OUTPUT / "dataset_analysis.csv"
    df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(df.to_string(index=False))

    summary = df.groupby("category").mean(
        numeric_only=True
    ).round(2)

    print("\nCATEGORY-WISE AVERAGES")
    print(summary.to_string())

    print(f"\nTotal transcripts analyzed: {len(df)}")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()