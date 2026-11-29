
import time
from pathlib import Path

from src.transcription import transcribe_video
from src.audio_analyzer import analyze_audio
from src.video_analyzer import analyze_video
from src.hybrid_engine import assess_classroom


def analyze_classroom_video(
    video_path,
    device="cpu",
    progress_callback=None
):

    start = time.time()

    video_path = Path(video_path)

    if not video_path.is_file():
        raise FileNotFoundError("Video file not found")

    def update(progress, message):

        if progress_callback:
            progress_callback(progress, message)

    # STEP 1: Transcription

    update(
        0.05,
        "Transcribing classroom audio..."
    )

    transcription = transcribe_video(
        str(video_path),
        model_size="small",
        device=device
    )

    segments = transcription["segments"]

    if not segments:
        raise ValueError(
            "No speech could be transcribed."
        )

    # STEP 2: Audio analysis

    update(
        0.55,
        "Extracting audio features..."
    )

    audio = analyze_audio(
        str(video_path)
    )

    # STEP 3: Video analysis

    update(
        0.70,
        "Extracting visual features..."
    )

    video = analyze_video(
        str(video_path)
    )

    # STEP 4: Hybrid assessment

    update(
        0.85,
        "Evaluating teaching behaviours..."
    )

    def assessment_progress(progress, message):

        update(
            0.85 + progress * 0.14,
            message
        )

    assessment = assess_classroom(
        segments,
        audio=audio,
        video=video,
        progress_callback=assessment_progress
    )

    # STEP 5: Combine results

    result = {
        **assessment,

        "audio_metrics": audio,

        "video_metrics": video,

        "transcription": {
            "language": transcription["language"],

            "language_probability":
                transcription["language_probability"],

            "segment_count": len(segments),

            "word_count": sum(
                len(s["text"].split())
                for s in segments
            )
        },

        "total_processing_seconds": round(
            time.time() - start,
            2
        ),

        "experimental": True
    }

    update(
        1.0,
        "Classroom assessment completed"
    )

    return result