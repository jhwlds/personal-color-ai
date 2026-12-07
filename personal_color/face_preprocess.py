"""
Face crop + mask preprocessing for web uploads.

Dataset reference (Deep Armocromia / menes000/armocromia-12-season):
- Images are 224×224 RGB with pure black (0,0,0) outside the face region.
- Masks come from FACER face parsing, expert-corrected; masked files are bbox-cropped
  (MERGED_masked_RGB_BBOXED). Non-black area is mostly an oval face+hair region (~60–84%
  of pixels on typical test samples).
- This module approximates that with MediaPipe Face Landmarker face-oval landmarks,
  expansion for forehead/hair, black background, square crop, and 224×224 resize.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Face oval contour indices (MediaPipe Face Mesh / Landmarker).
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_DIR = Path(__file__).resolve().parent / "mediapipe_models"
OUTPUT_SIZE = 224


class FacePreprocessStatus(str, Enum):
    OK = "ok"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    ERROR = "error"


@dataclass
class FacePreprocessResult:
    status: FacePreprocessStatus
    message: str
    original: Optional[Image.Image] = None
    masked_full: Optional[Image.Image] = None
    masked_224: Optional[Image.Image] = None
    num_faces: int = 0
    selected_face_index: int = 0


class FacePreprocessor:
    """MediaPipe Face Landmarker wrapper (lazy-loaded)."""

    def __init__(self):
        self._landmarker = None

    def _model_path(self) -> Path:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        dest = MODEL_DIR / "face_landmarker.task"
        if not dest.exists():
            urllib.request.urlretrieve(MODEL_URL, dest)
        return dest

    def _get_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self._model_path())),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def preprocess(self, image: Image.Image) -> FacePreprocessResult:
        image = image.convert("RGB")
        original = image.copy()
        try:
            import mediapipe as mp

            landmarker = self._get_landmarker()
            arr = np.array(image)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            result = landmarker.detect(mp_image)
            faces = result.face_landmarks or []
            n = len(faces)
            if n == 0:
                return FacePreprocessResult(
                    status=FacePreprocessStatus.NO_FACE,
                    message="No face detected. Use a clear front-facing portrait.",
                    original=original,
                    num_faces=0,
                )
            face_idx = _pick_largest_face(faces, image.size)
            msg = "Face detected and masked to match dataset-style preprocessing."
            status = FacePreprocessStatus.OK
            if n > 1:
                status = FacePreprocessStatus.MULTIPLE_FACES
                msg = (
                    f"Detected {n} faces; using the largest (index {face_idx}). "
                    "For best results, upload a single-person photo."
                )
            masked_full, masked_224 = _mask_and_crop(faces[face_idx], image)
            return FacePreprocessResult(
                status=status,
                message=msg,
                original=original,
                masked_full=masked_full,
                masked_224=masked_224,
                num_faces=n,
                selected_face_index=face_idx,
            )
        except Exception as e:
            return FacePreprocessResult(
                status=FacePreprocessStatus.ERROR,
                message=f"Preprocessing failed: {e}",
                original=original,
            )


def _pick_largest_face(faces, image_size: Tuple[int, int]) -> int:
    w, h = image_size
    best, best_area = 0, -1.0
    for i, lm in enumerate(faces):
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best = i
    return best


def _landmark_points(face_landmarks, width: int, height: int) -> List[Tuple[float, float]]:
    pts = []
    for idx in FACE_OVAL_IDX:
        p = face_landmarks[idx]
        pts.append((p.x * width, p.y * height))
    return _expand_polygon(pts, scale=1.14)


def _expand_polygon(pts: List[Tuple[float, float]], scale: float) -> List[Tuple[float, float]]:
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in pts]


def _mask_and_crop(face_landmarks, image: Image.Image) -> Tuple[Image.Image, Image.Image]:
    w, h = image.size
    poly = _landmark_points(face_landmarks, w, h)

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(poly, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=2))

    arr = np.array(image)
    alpha = np.array(mask).astype(np.float32) / 255.0
    out = arr.copy()
    for c in range(3):
        out[:, :, c] = (arr[:, :, c] * alpha).astype(np.uint8)
    # Pure black outside (dataset uses exact zeros).
    black_bg = np.zeros_like(arr)
    m3 = alpha[..., None]
    blended = (arr * m3 + black_bg * (1 - m3)).astype(np.uint8)
    masked_full = Image.fromarray(blended)

    ys, xs = np.where(alpha > 0.25)
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    side = int(max(bw, bh) * 1.18)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    right = left + side
    bottom = top + side

    square = Image.new("RGB", (side, side), (0, 0, 0))
    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(w, right)
    src_bottom = min(h, bottom)
    dst_left = src_left - left
    dst_top = src_top - top
    crop = masked_full.crop((src_left, src_top, src_right, src_bottom))
    square.paste(crop, (dst_left, dst_top))

    masked_224 = square.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS)
    return masked_full, masked_224


_default_preprocessor: Optional[FacePreprocessor] = None


def get_face_preprocessor() -> FacePreprocessor:
    global _default_preprocessor
    if _default_preprocessor is None:
        _default_preprocessor = FacePreprocessor()
    return _default_preprocessor