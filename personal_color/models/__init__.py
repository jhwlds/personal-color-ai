from personal_color.models.clip_model import CLIPClassifier
from personal_color.models.efficientnet import EfficientNetClassifier
from personal_color.models.gemma_ollama import GemmaOllamaClassifier

MODEL_REGISTRY = {
    "efficientnetv2s": EfficientNetClassifier,
    "clip_zero_shot": CLIPClassifier,
    "gemma3_ollama": GemmaOllamaClassifier,
}


def get_classifier(key: str):
    if key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {key}; choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]()