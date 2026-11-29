
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "src" / "hybrid_engine.py"

source = FILE.read_text(encoding="utf-8")

if "def is_meaningful_observation(" in source:
    print("Filter already exists.")
    raise SystemExit(0)

FILTER = '''
def is_meaningful_observation(item):

    observation = str(
        item.get("observation", "")
    ).strip()

    level = str(
        item.get("level", "")
    ).lower().strip()

    text = observation.lower()

    invalid_values = {
        "", "strong", "adequate",
        "limited", "weak", "uncertain",
        "none", "unknown", "n/a"
    }

    if text in invalid_values:
        return False

    if len(observation.split()) < 5:
        return False

    generic_phrases = [
        "clear effective instructional behaviour",
        "clear effective instructional behavior"
    ]

    if any(
        text.startswith(phrase)
        for phrase in generic_phrases
    ):
        return False

    for rating in [
        "strong", "adequate",
        "limited", "weak", "uncertain"
    ]:

        if text.startswith(
            (rating + ":", rating + " -")
        ):
            if rating != level:
                return False

    return True


'''

OLD = "    result = calculate_assessment(observations)"

NEW = '''    raw_observation_count = len(observations)

    observations = [
        item
        for item in observations
        if is_meaningful_observation(item)
    ]

    rejected_count = (
        raw_observation_count - len(observations)
    )

    result = calculate_assessment(observations)

    result["raw_observation_count"] = raw_observation_count

    result["rejected_observation_count"] = rejected_count'''

if source.count(OLD) != 1:
    raise RuntimeError(
        "Cannot locate unique scoring statement."
    )

if source.count("def assess_classroom(") != 1:
    raise RuntimeError(
        "Cannot locate assessment function."
    )

updated = source.replace(
    "def assess_classroom(",
    FILTER + "def assess_classroom(",
    1
)

updated = updated.replace(OLD, NEW, 1)

# Validate Python syntax before replacing.
compile(updated, str(FILE), "exec")

# Preserve the original file.
backup = FILE.with_suffix(".py.bak")

shutil.copy2(FILE, backup)

FILE.write_text(updated, encoding="utf-8")

print("=" * 60)
print("HYBRID ENGINE UPDATED SUCCESSFULLY")
print("=" * 60)
print("Updated file:", FILE)
print("Backup:", backup)
print("Total lines:", len(updated.splitlines()))
print("Evidence filter: Installed")
print("Syntax validation: Passed")