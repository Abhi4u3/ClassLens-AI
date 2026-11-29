
import subprocess

import numpy as np


SAMPLE_RATE = 16000


def analyze_audio(video_path):

    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "pipe:1"
    ]

    process = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True
    )

    audio = np.frombuffer(
        process.stdout,
        dtype=np.float32
    )

    if audio.size == 0:
        raise ValueError("No audio detected")

    duration = len(audio) / SAMPLE_RATE

    # Divide audio into one-second windows
    frame_size = SAMPLE_RATE

    usable_length = (
        len(audio) // frame_size
    ) * frame_size

    if usable_length == 0:
        raise ValueError("Audio is too short")

    frames = audio[:usable_length].reshape(
        -1, frame_size
    )

    rms = np.sqrt(
        np.mean(frames ** 2, axis=1)
    )

    rms_db = 20 * np.log10(
        np.maximum(rms, 1e-8)
    )

    quiet_threshold = -45

    quiet_frames = rms_db < quiet_threshold

    quiet_percentage = (
        np.mean(quiet_frames) * 100
    )

    active_frames = rms_db[~quiet_frames]

    longest_quiet = 0
    current_quiet = 0

    for is_quiet in quiet_frames:

        if is_quiet:
            current_quiet += 1
            longest_quiet = max(
                longest_quiet,
                current_quiet
            )
        else:
            current_quiet = 0

    return {
        "audio_duration_minutes": round(
            duration / 60, 2
        ),

        "quiet_percentage": round(
            float(quiet_percentage), 2
        ),

        "longest_quiet_seconds": int(
            longest_quiet
        ),

        "mean_active_volume_db": (
            round(float(np.mean(active_frames)), 2)
            if active_frames.size else None
        ),

        "volume_variation_db": (
            round(float(np.std(active_frames)), 2)
            if active_frames.size else None
        ),

        "clipping_percentage": round(
            float(
                np.mean(np.abs(audio) >= 0.99)
                * 100
            ),
            4
        )
    }