#!/usr/bin/env python3
"""Gradio web UI for personal color analysis."""

from __future__ import annotations

import gradio as gr


def _patch_gradio_api_schema_bug():
    """Gradio 4.44 + gradio-client 1.3 crash when JSON schema uses additionalProperties: false."""
    import gradio_client.utils as client_utils

    if getattr(client_utils, "_personal_color_patched", False):
        return

    _orig_get_type = client_utils.get_type
    _orig_json_schema = client_utils._json_schema_to_python_type

    def get_type(schema):
        if not isinstance(schema, dict):
            return "Any"
        return _orig_get_type(schema)

    def _json_schema_to_python_type(schema, defs):
        if isinstance(schema, bool):
            return "Any"
        return _orig_json_schema(schema, defs)

    client_utils.get_type = get_type
    client_utils._json_schema_to_python_type = _json_schema_to_python_type
    client_utils._personal_color_patched = True


_patch_gradio_api_schema_bug()

import numpy as np
from PIL import Image

from personal_color.config import DISCLAIMER
from personal_color.face_preprocess import get_face_preprocessor
from personal_color.models import MODEL_REGISTRY, get_classifier
from personal_color.models.efficientnet import preprocess_for_effnet
from personal_color.palettes import palette_html

_loaded = {}
_preprocessor = get_face_preprocessor()


def _to_pil(image):
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype("uint8"))
    return image


def available_models():
    out = []
    for key in MODEL_REGISTRY:
        c = get_classifier(key)
        if c.is_available():
            out.append(key)
    return out or ["efficientnetv2s", "clip_zero_shot"]


def _get_model(key: str):
    if key not in _loaded:
        clf = get_classifier(key)
        if clf.is_available():
            clf.load()
        _loaded[key] = clf
    return _loaded[key]


def preprocess_for_model(image: Image.Image, model_key: str) -> Image.Image:
    if model_key == "efficientnetv2s":
        return preprocess_for_effnet(image)
    return image.convert("RGB")


def run_face_preprocess(upload):
    upload = _to_pil(upload)
    if upload is None:
        return None, "Upload a portrait photo to detect and mask the face."
    fp = _preprocessor.preprocess(upload)
    if fp.masked_224 is None:
        return None, fp.message
    return fp.masked_224, fp.message


def _format_prediction(title: str, image: Image.Image, model_key: str) -> str:
    clf = _get_model(model_key)
    if not clf.is_available():
        return f"### {title}\nModel unavailable."
    img = preprocess_for_model(image, model_key)
    r = clf.predict(img)
    if r.error:
        return f"### {title}\nError: {r.error}"
    probs = ", ".join(f"{s} {r.probabilities.get(s, 0) * 100:.1f}%" for s in sorted(r.probabilities, key=r.probabilities.get, reverse=True))
    return (
        f"### {title}\n"
        f"**{r.season.title()}** ({r.inference_ms:.0f} ms)\n\n"
        f"{probs}"
    )


def analyze_with_masked(model_key: str, original, masked, status_msg: str):
    if original is None:
        return "Upload and preprocess first.", ""
    if masked is None:
        return f"Cannot analyze: {status_msg}", ""
    clf = _get_model(model_key)
    r = clf.predict(preprocess_for_model(masked, model_key))
    if r.error:
        return f"Error: {r.error}", ""
    probs = ", ".join(
        f"{s} {r.probabilities.get(s, 0) * 100:.1f}%"
        for s in sorted(r.probabilities, key=r.probabilities.get, reverse=True)
    )
    text = (
        f"### Prediction (masked 224×224)\n"
        f"**{r.season.title()}** ({r.inference_ms:.0f} ms)\n\n{probs}"
    )
    return text, palette_html(r.season)


def compare_raw_vs_masked(model_key: str, original, masked, status_msg: str):
    if original is None:
        return "Upload an image first."
    if masked is None:
        return f"Preprocessing required: {status_msg}"
    raw_block = _format_prediction("Original upload (no face mask)", original, model_key)
    masked_block = _format_prediction("After face mask + 224×224 crop", masked, model_key)
    r1 = _get_model(model_key).predict(preprocess_for_model(original, model_key))
    r2 = _get_model(model_key).predict(preprocess_for_model(masked, model_key))
    changed = ""
    if r1.season and r2.season and r1.season != r2.season:
        changed = f"\n\n**Season changed:** {r1.season} → {r2.season}"
    elif r1.season == r2.season:
        changed = f"\n\nSame season ({r1.season}) before and after preprocessing."
    return f"{raw_block}\n\n---\n\n{masked_block}{changed}"


def compare_all_masked(masked, status_msg: str):
    if masked is None:
        return f"Preprocessing required: {status_msg}"
    lines = [f"*{DISCLAIMER}*\n", "_All models run on masked 224×224 input._\n"]
    for key in MODEL_REGISTRY:
        clf = get_classifier(key)
        if not clf.is_available():
            lines.append(f"**{key}**: unavailable")
            continue
        clf = _get_model(key)
        r = clf.predict(preprocess_for_model(masked, key))
        if r.error:
            lines.append(f"**{key}**: error — {r.error}")
        else:
            lines.append(f"**{key}**: **{r.season}** ({r.inference_ms:.0f} ms)")
    return "\n\n".join(lines)


def build_app():
    choices = available_models()
    with gr.Blocks(title="AI Personal Color Analyzer") as demo:
        gr.Markdown(
            "# AI Personal Color Analyzer\n"
            "Upload a portrait; we detect the face with **MediaPipe Face Landmarker**, mask the "
            "background black (similar to the Armocromia dataset), and classify the season.\n\n"
            f"**Disclaimer:** {DISCLAIMER}"
        )
        status = gr.Markdown("")
        with gr.Row():
            upload = gr.Image(type="pil", label="Upload portrait")
            preprocessed = gr.Image(type="pil", label="Preprocessed (masked, 224×224)", interactive=False)
        with gr.Row():
            model_dd = gr.Dropdown(choices=choices, value=choices[0], label="Model")
        with gr.Row():
            prep_btn = gr.Button("Detect face & mask", variant="secondary")
            btn = gr.Button("Analyze masked photo", variant="primary")
            cmp_raw_btn = gr.Button("Compare raw vs masked")
            cmp_btn = gr.Button("Compare all models (masked)")
        with gr.Row():
            result_md = gr.Markdown()
            palette = gr.HTML()
        cmp_out = gr.Markdown()

        upload.change(
            run_face_preprocess,
            inputs=upload,
            outputs=[preprocessed, status],
        )
        prep_btn.click(
            run_face_preprocess,
            inputs=upload,
            outputs=[preprocessed, status],
        )
        btn.click(
            analyze_with_masked,
            inputs=[model_dd, upload, preprocessed, status],
            outputs=[result_md, palette],
        )
        cmp_raw_btn.click(
            compare_raw_vs_masked,
            inputs=[model_dd, upload, preprocessed, status],
            outputs=cmp_out,
        )
        cmp_btn.click(
            compare_all_masked,
            inputs=[preprocessed, status],
            outputs=cmp_out,
        )
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name="127.0.0.1",
        show_api=False,
    )