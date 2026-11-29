
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.audio_analyzer import analyze_audio
from src.video_analyzer import analyze_video

load_dotenv(ROOT / ".env")

DATASET = Path(os.environ["DATASET_PATH"])

OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)


def main():

    results = []

    print("=" * 65)
    print("CLASSLENS AI - MULTIMODAL FEATURE EXTRACTION")
    print("=" * 65)

    for folder in sorted(DATASET.iterdir()):

        if not folder.is_dir():
            continue

        videos = sorted(folder.glob("*.mp4"))

        for index, video in enumerate(videos, 1):

            sample_id = f"{folder.name}_{index}"

            print("\n" + "-" * 65)
            print(f"Processing: {sample_id}")

            start = time.time()

            try:

                print("Extracting audio features...")

                audio_features = analyze_audio(
                    video
                )

                print("Extracting video features...")

                video_features = analyze_video(
                    video,
                    interval=15
                )

                result = {
                    "sample_id": sample_id,
                    "category": folder.name,
                    **audio_features,
                    **video_features
                }

                results.append(result)

                elapsed = round(
                    time.time() - start, 2
                )

                print(
                    f"Completed in {elapsed} seconds"
                )

                print(
                    f"Quiet audio: "
                    f"{audio_features['quiet_percentage']}%"
                )

                print(
                    f"Brightness: "
                    f"{video_features['average_brightness']}"
                )

                print(
                    f"Sampled frames: "
                    f"{video_features['sampled_frames']}"
                )

                pd.DataFrame(results).to_csv(
                    OUTPUT / "multimodal_features.csv",
                    index=False
                )

            except Exception as error:

                print(
                    f"FAILED: "
                    f"{type(error).__name__}"
                )

    if not results:
        print("No recordings processed.")
        return

    df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("MULTIMODAL FEATURE SUMMARY")
    print("=" * 65)

    print(df.to_string(index=False))

    summary = df.groupby("category").mean(
        numeric_only=True
    ).round(2)

    print("\nCATEGORY-WISE AVERAGES")

    print(summary.to_string())

    print(
        f"\nSuccessfully processed: {len(df)} videos"
    )

    print("Results saved locally.")


if __name__ == "__main__":
    main()