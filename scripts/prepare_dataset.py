
import os
import sys
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.transcript_analyzer import load_vtt

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

LABELS = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor"
}


def recording_key(file_path):

    name = file_path.stem.lower()

    # Match regular classroom recordings
    batch = re.search(
        r"\bb\d+\b",
        name
    )

    if batch:

        level = re.search(
            r"\b(beginner|intermediate|advanced)\b",
            name
        )

        return (
            batch.group(),
            level.group() if level else ""
        )

    # Match demo recordings by language
    if "demo" in name:

        if "malayalam" in name:
            return ("demo", "malayalam")

        if "english" in name:
            return ("demo", "english")

    return None


def extract_transcript_features(segments):

    if not segments:
        raise ValueError("Empty transcript")

    text = " ".join(
        segment["text"]
        for segment in segments
    ).lower()

    duration = max(
        segment["end"]
        for segment in segments
    ) / 60

    duration = max(duration, 0.01)

    words = re.findall(
        r"\b\w+\b",
        text
    )

    encouragement_words = [
        "very good",
        "well done",
        "excellent",
        "good job",
        "great job",
        "good work",
        "wonderful"
    ]

    homework_words = [
        "homework",
        "assignment",
        "practice at home"
    ]

    encouragement_count = sum(
        text.count(word)
        for word in encouragement_words
    )

    homework_count = sum(
        text.count(word)
        for word in homework_words
    )

    return {
        "transcript_duration_minutes": round(
            duration, 2
        ),

        "word_count": len(words),

        "words_per_minute": round(
            len(words) / duration, 2
        ),

        "questions_per_minute": round(
            text.count("?") / duration, 4
        ),

        "encouragement_per_minute": round(
            encouragement_count / duration, 4
        ),

        "homework_mentions": homework_count
    }


def main():

    media_features = pd.read_csv(
        OUTPUT / "multimodal_features.csv"
    )

    records = []
    used_transcripts = set()

    warnings = 0

    print("=" * 65)
    print("CLASSLENS AI - DATASET PREPARATION V2")
    print("=" * 65)

    for folder in sorted(DATASET.iterdir()):

        if not folder.is_dir():
            continue

        videos = sorted(folder.glob("*.mp4"))

        transcripts = sorted(
            folder.glob("*.vtt")
        )

        for index, video in enumerate(videos, 1):

            sample_id = f"{folder.name}_{index}"

            print("\n" + "-" * 65)
            print(f"Checking: {sample_id}")

            video_key = recording_key(video)

            if video_key is None:

                print("FAILED: Unknown recording identifier")
                continue

            matches = [
                transcript
                for transcript in transcripts
                if recording_key(transcript) == video_key
            ]

            if len(matches) != 1:

                print("FAILED: No unique transcript match")
                continue

            transcript = matches[0]

            if transcript in used_transcripts:

                print("FAILED: Duplicate transcript match")
                continue

            media_row = media_features[
                media_features["sample_id"]
                == sample_id
            ]

            if len(media_row) != 1:

                print("FAILED: Missing media features")
                continue

            try:

                segments = load_vtt(transcript)

                text_features = (
                    extract_transcript_features(
                        segments
                    )
                )

                media = media_row.iloc[0].to_dict()

                video_duration = float(
                    media["video_duration_minutes"]
                )

                transcript_duration = float(
                    text_features[
                        "transcript_duration_minutes"
                    ]
                )

                duration_difference = abs(
                    video_duration
                    - transcript_duration
                )

                duration_ratio = (
                    transcript_duration
                    / max(video_duration, 0.01)
                )

                needs_review = (
                    duration_difference > 2
                )

                if needs_review:

                    warnings += 1

                    print(
                        "WARNING: Significant "
                        "duration difference"
                    )

                used_transcripts.add(transcript)

                record = {
                    **media,
                    **text_features,

                    "duration_difference_minutes": round(
                        duration_difference, 2
                    ),

                    "transcript_duration_ratio": round(
                        duration_ratio * 100, 2
                    ),

                    "pairing_review_required": needs_review,

                    "label": LABELS.get(
                        folder.name.lower(),
                        "Unlabelled"
                    )
                }

                records.append(record)

                print("Recording identifier matched.")

                print(
                    f"Video duration: "
                    f"{video_duration:.2f} min"
                )

                print(
                    f"Transcript duration: "
                    f"{transcript_duration:.2f} min"
                )

                print(
                    f"Duration difference: "
                    f"{duration_difference:.2f} min"
                )

                print(
                    f"Label: {record['label']}"
                )

            except Exception as error:

                print(
                    f"FAILED: "
                    f"{type(error).__name__}"
                )

    if not records:

        print("\nNo matched recordings.")
        return

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT / "combined_dataset.csv",
        index=False
    )

    # Only use clearly labelled recordings
    # without unresolved pairing warnings
    training_data = df[
        (df["label"] != "Unlabelled")
        & (~df["pairing_review_required"])
    ].copy()

    training_data.to_csv(
        OUTPUT / "training_dataset.csv",
        index=False
    )

    additional_data = df[
        df["label"] == "Unlabelled"
    ].copy()

    additional_data.to_csv(
        OUTPUT / "additional_dataset.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL DATASET SUMMARY")
    print("=" * 65)

    print(
        f"Matched recordings: {len(df)}"
    )

    print(
        f"Labelled training candidates: "
        f"{len(training_data)}"
    )

    print(
        f"Additional recordings: "
        f"{len(additional_data)}"
    )

    print(
        f"Duration warnings: {warnings}"
    )

    print("\nLABEL DISTRIBUTION")

    print(
        training_data["label"].value_counts()
    )

    print("\nGENERATED FILES")

    print("outputs/combined_dataset.csv")
    print("outputs/training_dataset.csv")
    print("outputs/additional_dataset.csv")

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()