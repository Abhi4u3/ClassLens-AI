
import gc

from faster_whisper import WhisperModel


def transcribe_video(
    video_path,
    model_size="small",
    device="cpu"
):

    compute_type = (
        "int8_float16"
        if device == "cuda"
        else "int8"
    )

    model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type
    )

    try:

        segments, info = model.transcribe(
            str(video_path),
            beam_size=3,
            vad_filter=True
        )

        transcript = []

        for segment in segments:

            text = segment.text.strip()

            if text:
                transcript.append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": text
                })

        if not transcript:
            raise ValueError(
                "No speech could be transcribed"
            )

        return {
            "segments": transcript,
            "language": info.language,
            "language_probability": float(
                info.language_probability
            )
        }

    finally:
        del model
        gc.collect()