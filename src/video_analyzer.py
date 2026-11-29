
import cv2
import numpy as np


def analyze_video(video_path, interval=15):

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise ValueError("Cannot open video")

    fps = capture.get(cv2.CAP_PROP_FPS)

    frame_count = capture.get(
        cv2.CAP_PROP_FRAME_COUNT
    )

    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise ValueError("Invalid video metadata")

    duration = frame_count / fps

    brightness_values = []
    sharpness_values = []
    movement_values = []

    dark_frames = 0
    sampled_frames = 0

    previous_gray = None

    try:

        for timestamp in np.arange(
            0, duration, interval
        ):

            capture.set(
                cv2.CAP_PROP_POS_MSEC,
                float(timestamp * 1000)
            )

            success, frame = capture.read()

            if not success:
                continue

            frame = cv2.resize(
                frame,
                (640, 360)
            )

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            brightness = float(
                np.mean(gray)
            )

            sharpness = float(
                cv2.Laplacian(
                    gray,
                    cv2.CV_64F
                ).var()
            )

            brightness_values.append(
                brightness
            )

            sharpness_values.append(
                sharpness
            )

            if brightness < 45:
                dark_frames += 1

            if previous_gray is not None:

                difference = cv2.absdiff(
                    gray,
                    previous_gray
                )

                movement_values.append(
                    float(np.mean(difference))
                )

            previous_gray = gray
            sampled_frames += 1

    finally:
        capture.release()

    if sampled_frames == 0:
        raise ValueError("No frames analyzed")

    return {
        "video_duration_minutes": round(
            duration / 60, 2
        ),

        "sampled_frames": sampled_frames,

        "average_brightness": round(
            float(np.mean(brightness_values)), 2
        ),

        "brightness_variation": round(
            float(np.std(brightness_values)), 2
        ),

        "average_sharpness": round(
            float(np.mean(sharpness_values)), 2
        ),

        "dark_frame_percentage": round(
            dark_frames / sampled_frames * 100,
            2
        ),

        "average_screen_change": (
            round(
                float(np.mean(movement_values)), 2
            )
            if movement_values else None
        )
    }