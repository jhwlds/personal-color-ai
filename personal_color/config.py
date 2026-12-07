"""Shared constants for personal color analysis."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_ID = "menes000/armocromia-12-season"
EFFNET_REPO = "menes000/armocromia-4-season-effnetv2s"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# English alphabetical — must match EfficientNet checkpoint (see HF model card).
SEASONS = ["autumn", "spring", "summer", "winter"]

SUBTYPE_TO_SEASON = {
    "autumn_deep": "autumn",
    "autumn_soft": "autumn",
    "autumn_warm": "autumn",
    "spring_bright": "spring",
    "spring_light": "spring",
    "spring_warm": "spring",
    "summer_cool": "summer",
    "summer_light": "summer",
    "summer_soft": "summer",
    "winter_bright": "winter",
    "winter_cool": "winter",
    "winter_deep": "winter",
}

OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_VISION_MODEL = "gemma3:4b"

DISCLAIMER = (
    "Personal color results are styling suggestions based on automated image analysis, "
    "not definitive assessments. Season boundaries are subjective; consult a professional "
    "color analyst for important decisions."
)