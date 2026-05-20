import io
import base64
import time
import logging
import os
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import segmentation_models_pytorch as smp


# ------------------- LOGGING -------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ------------------- CONFIG -------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATHS = [
    os.path.join(BASE_DIR, "model_fixed.pth"),
    os.path.join(BASE_DIR, "model_best.pth"),
]
MODEL_PATH = os.getenv(
    "LANDCOVER_MODEL_PATH",
    next((path for path in DEFAULT_MODEL_PATHS if os.path.isfile(path)), DEFAULT_MODEL_PATHS[-1]),
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE = (256, 256)

CLASS_NAMES = ["Vegetation", "Urban", "Agriculture", "Water", "Barren"]

# BGR colors for OpenCV (stored as RGB here, converted below)
COLORS_RGB = [
    (34,  197,  94),   # Vegetation — green
    (239,  68,  68),   # Urban      — red
    (234, 179,   8),   # Agriculture— yellow
    ( 59, 130, 246),   # Water      — blue
    (168,  85, 247),   # Barren     — purple
]
# Convert to BGR for cv2
COLORS_BGR = [(b, g, r) for (r, g, b) in COLORS_RGB]

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/webp"}
MAX_FILE_BYTES = 20 * 1024 * 1024   # 20 MB


# ------------------- APP -------------------

app = FastAPI(
    title="Land Cover Segmentation API",
    description="Semantic segmentation of satellite/aerial imagery into 5 land-cover classes.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------- MODEL -------------------

def infer_num_classes(state_dict: dict) -> int:
    head_weight = state_dict.get("segmentation_head.0.weight")
    if head_weight is None:
        raise RuntimeError("Checkpoint is missing segmentation_head.0.weight")
    return int(head_weight.shape[0])


def load_model() -> tuple[nn.Module, int]:
    if not os.path.isfile(MODEL_PATH):
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    try:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    num_classes = infer_num_classes(state_dict)

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
        activation=None,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    logger.info("Model loaded from %s on %s (%s classes)", MODEL_PATH, DEVICE, num_classes)
    return model, num_classes


model, NUM_CLASSES = load_model()
ACTIVE_CLASS_NAMES = CLASS_NAMES[:NUM_CLASSES]
if len(ACTIVE_CLASS_NAMES) < NUM_CLASSES:
    ACTIVE_CLASS_NAMES += [f"Class {i}" for i in range(len(ACTIVE_CLASS_NAMES), NUM_CLASSES)]


# ------------------- HELPERS -------------------

def preprocess(image: np.ndarray) -> torch.Tensor:
    """
    Resize to the training tile size, scale to [0,1], then convert to NCHW.
    Expects HWC uint8 RGB input.
    """
    img = cv2.resize(image, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))             # HWC → CHW
    img = np.expand_dims(img, axis=0)              # → NCHW
    return torch.tensor(img, dtype=torch.float32)


def decode_mask(mask: np.ndarray) -> np.ndarray:
    """Convert class-index mask (H,W) to BGR color image."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(COLORS_BGR):
        color_mask[mask == i] = color
    return color_mask


def make_overlay(image: np.ndarray, color_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend original image with color mask. Both must be BGR uint8."""
    resized_mask = cv2.resize(color_mask, (image.shape[1], image.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
    return cv2.addWeighted(image, 1 - alpha, resized_mask, alpha, 0)


def encode_image_b64(img_bgr: np.ndarray) -> str:
    """Encode BGR numpy array as base64 PNG string."""
    ok, buffer = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buffer).decode("utf-8")


def get_class_distribution(mask: np.ndarray) -> dict:
    total = mask.size
    return {
        ACTIVE_CLASS_NAMES[i]: round(float(np.sum(mask == i)) / total * 100, 2)
        for i in range(NUM_CLASSES)
    }


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


# ------------------- ROUTES -------------------

@app.get("/", tags=["meta"])
def home():
    return {
        "message": "Land Cover Segmentation API",
        "version": "2.0.0",
        "device": DEVICE,
        "model_path": MODEL_PATH,
        "classes": ACTIVE_CLASS_NAMES,
    }


@app.get("/health", tags=["meta"])
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_path": MODEL_PATH,
        "classes": ACTIVE_CLASS_NAMES,
    }


@app.post("/predict", tags=["inference"])
async def predict(file: UploadFile = File(...)):
    # ── Validate content type ──────────────────────────────────────────────
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. "
                   f"Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    # ── Read & size-check ─────────────────────────────────────────────────
    contents = await file.read()
    if len(contents) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(contents)//1024} KB). Max is {MAX_FILE_BYTES//1024} KB.",
        )

    # ── Decode image ──────────────────────────────────────────────────────
    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {exc}")

    image_rgb = np.array(pil_image, dtype=np.uint8)
    image_bgr = rgb_to_bgr(image_rgb)              # keep BGR for cv2 ops

    # ── Inference ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        input_tensor = preprocess(image_rgb).to(DEVICE)
        with torch.no_grad():
            output = model(input_tensor)            # (1, C, H, W)
            mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()  # (H, W)
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ── Post-process ──────────────────────────────────────────────────────
    color_mask = decode_mask(mask)
    overlay_img = make_overlay(image_bgr, color_mask)

    return {
        "mask":               encode_image_b64(color_mask),
        "overlay":            encode_image_b64(overlay_img),
        "class_distribution": get_class_distribution(mask),
        "inference_ms":       elapsed_ms,
        "image_size":         {"width": pil_image.width, "height": pil_image.height},
        "device":             DEVICE,
    }
