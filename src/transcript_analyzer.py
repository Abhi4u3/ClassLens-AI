
import webvtt


def to_seconds(timestamp):
    h, m, s = timestamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def format_time(seconds):
    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def load_vtt(file_path):
    segments = []

    for caption in webvtt.read(str(file_path)):
        text = caption.text.strip()

        if not text:
            continue

        segments.append({
            "start": to_seconds(caption.start),
            "end": to_seconds(caption.end),
            "text": text
        })

    return segments


def sample_transcript(segments, window_seconds=180):
    if not segments:
        raise ValueError("Transcript is empty")

    duration = max(s["end"] for s in segments)

    positions = [
        ("Opening", 0),
        ("Early lesson", duration * 0.25),
        ("Middle lesson", duration * 0.50),
        ("Late lesson", duration * 0.75),
        ("Conclusion", duration)
    ]

    sections = []

    for name, position in positions:

        start = max(0, position - window_seconds / 2)

        if name == "Opening":
            start = 0

        elif name == "Conclusion":
            start = max(0, duration - window_seconds)

        end = min(duration, start + window_seconds)

        lines = []

        for segment in segments:
            if start <= segment["start"] < end:
                lines.append(
                    f"[{format_time(segment['start'])}] "
                    f"{segment['text']}"
                )

        sections.append(
            f"\n--- {name} ---\n" + "\n".join(lines)
        )

    return "\n".join(sections)