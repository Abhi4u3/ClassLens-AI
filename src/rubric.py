
RUBRIC = {
    "engagement": {
        "name": "Student Engagement",
        "weight": 25,
        "criteria": (
            "Individual attention, meaningful questions, "
            "student participation and comprehension checks."
        )
    },
    "rapport": {
        "name": "Rapport and Inclusiveness",
        "weight": 20,
        "criteria": (
            "Welcoming introduction, positive interaction, "
            "encouragement and inclusion of students."
        )
    },
    "communication": {
        "name": "Communication and Delivery",
        "weight": 20,
        "criteria": (
            "Clear explanations, supportive communication, "
            "appropriate pacing and responsiveness."
        )
    },
    "structure": {
        "name": "Lesson Structure",
        "weight": 15,
        "criteria": (
            "Logical progression, revision, examples, "
            "activities and explanation of concepts."
        )
    },
    "technical": {
        "name": "Technical and Visual Quality",
        "weight": 10,
        "criteria": (
            "Audio clarity, lighting, camera visibility "
            "and effective classroom presentation."
        )
    },
    "closure": {
        "name": "Homework and Conclusion",
        "weight": 10,
        "criteria": (
            "Lesson recap, appropriate homework, "
            "feedback and meaningful conclusion."
        )
    }
}


def classify_score(score):
    if score >= 85:
        return "Excellent"
    elif score >= 70:
        return "Good"
    elif score >= 50:
        return "Average"
    else:
        return "Poor"


def calculate_score(scores):
    total = 0
    available_weight = 0

    for key, item in RUBRIC.items():
        value = scores.get(key)

        if value is None:
            continue

        value = max(0, min(100, float(value)))

        total += value * item["weight"]
        available_weight += item["weight"]

    if available_weight == 0:
        raise ValueError("No valid assessment scores")

    return round(total / available_weight, 2)