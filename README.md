# AI Personal Color Analyzer (CS 470)

Compare **EfficientNetV2-S**, **CLIP zero-shot**, and optional **Gemma 3 4B (Ollama)** on the
[menes000/armocromia-12-season](https://huggingface.co/datasets/menes000/armocromia-12-season) test set.
Twelve sub-type labels are mapped to four seasons via `label.split("_")[0]`.

No training or fine-tuning — pretrained / zero-shot / VLM only.

## Setup

```bash
cd personal-color-ai
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset should already be in the Hugging Face cache (`~/.cache/huggingface/`). Scripts do not re-download the full dataset if cached.

Verify data:

```bash
python inspect_dataset.py
```

### Optional: Gemma 3 via Ollama

Install [Ollama](https://ollama.com), then:

```bash
ollama pull gemma3:4b
```

If Ollama is missing or the model is not pulled, evaluation skips Gemma and reports why.

## Evaluation

Smoke test (8 stratified test images):

```bash
python run_eval.py --limit 8
```

Full test set (912 images):

```bash
python run_eval.py --full
```

Select models:

```bash
python run_eval.py --full --models efficientnetv2s clip_zero_shot
```

Outputs under `results/<run_id>/`:

- `*_metrics.json` — accuracy, macro F1, per-class accuracy, majority baseline, timing
- `*_predictions.csv`
- `*_confusion_matrix.png`
- `summary.json`

## Experiments

```bash
python run_experiments.py --limit 32
```

- CLIP prompt templates (best prompt chosen on a **train** stratified subset, scores on **test**)
- Brightness perturbation (EfficientNet)
- Cross-model disagreement table

## Web app

```bash
python app.py
# Opens http://127.0.0.1:7860 (uses show_api=False for Gradio 4.44 compatibility)
```

Upload a portrait; the app runs **MediaPipe Face Landmarker**, masks the background black, crops to 224×224 (Armocromia-style), and classifies. You can compare predictions on the raw upload vs the masked image.

Dataset masks were built with **FACER face parsing** and expert cleanup (`tools/inspect_dataset_masks.py` summarizes the cached test split). The web app approximates that with face-oval landmarks.

**Note:** Results are styling suggestions, not definitive assessments.

## Project layout

```
inspect_dataset.py      # unchanged dataset check
personal_color/         # models, data, metrics, experiments
run_eval.py             # main evaluation CLI
run_experiments.py      # brightness / prompts / disagreement
app.py                  # Gradio UI
results/                # generated metrics and plots
```

## Models

| Key | Source |
|-----|--------|
| `efficientnetv2s` | [menes000/armocromia-4-season-effnetv2s](https://huggingface.co/menes000/armocromia-4-season-effnetv2s) (`tf_efficientnetv2_s`, class order: autumn, spring, summer, winter) |
| `clip_zero_shot` | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) |
| `gemma3_ollama` | Local Ollama `gemma3:4b` vision chat API |

Device: Apple **MPS** when available, otherwise **CPU**.

## License

Dataset and EfficientNet checkpoint are **research-only** (see Hugging Face model cards). Use accordingly.