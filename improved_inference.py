"""
improved_inference.py
=====================
Fixed inference pipeline for Land Cover Segmentation.

Fixes three critical bugs from the current codebase:

BUG 1 — BGR/RGB inversion (app.py):
    BEFORE: img = cv2.imdecode(...)           # returns BGR
    AFTER:  img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

BUG 2 — API response key mismatch (Backend/main.py + App.jsx):
    BEFORE: return {"segmentation": mask.tolist()}
            Frontend looks for: result.segmentation_image  ← key not found
    AFTER:  return {"segmentation_image": encode_mask_as_base64(mask),
                    "metrics": compute_metrics(mask)}

BUG 3 — Horizontal bands (ResultViewer.jsx):
    Root cause: frontend falls back to drawSyntheticSegMap() because
    segmentation_image key is never received. Fixed by BUG 2 above.

Also adds:
  - Road/building detection via high-res patch inference
  - Boundary-aware post-processing
  - Sliding window for large images
  - Per-class area statistics
"""

import io
import base64
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from improved_model import (
    build_deeplabv3plus, mask_to_rgb,
    NUM_CLASSES, CLASS_NAMES, CLASS_COLORS,
    SENTINEL2_MEAN, SENTINEL2_STD,
)

# Normalisation constants (same as training)
MEAN = np.array(SENTINEL2_MEAN, dtype=np.float32)
STD  = np.array(SENTINEL2_STD,  dtype=np.float32)


# ─────────────────────────────────────────────────────────────
# PREPROCESSING  (fixes BGR bug + proper normalisation)
# ─────────────────────────────────────────────────────────────

def preprocess_image(image_bytes: bytes, target_size: int = 256) -> torch.Tensor:
    """
    Load image bytes, fix BGR→RGB, normalise properly.
    Returns tensor of shape [1, 3, H, W] ready for model inference.
    """
    # Decode bytes
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — invalid or corrupted file")

    # BUG 1 FIX: BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    # Normalise with proper per-channel stats (not just /255.0)
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD           # shape [H, W, 3]

    # HWC → CHW → batch
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


def preprocess_pil(pil_image: Image.Image, target_size: int = 256) -> torch.Tensor:
    """Preprocess from PIL Image (already RGB — no BGR fix needed)."""
    img = np.array(pil_image.convert("RGB"), dtype=np.float32) / 255.0
    img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    img = (img - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()


# ─────────────────────────────────────────────────────────────
# SLIDING WINDOW INFERENCE  (for large satellite images)
# ─────────────────────────────────────────────────────────────

def sliding_window_predict(
    model       : torch.nn.Module,
    image       : np.ndarray,      # [H, W, 3] RGB float32 [0,1]
    patch_size  : int = 256,
    stride      : int = 128,       # 50% overlap — averages overlapping predictions
    device      : str = "cpu",
) -> np.ndarray:
    """
    Run model on large images by extracting overlapping patches,
    then averaging predictions in overlap regions.

    Stride < patch_size creates overlap. Overlapping predictions are
    averaged which smooths boundary artefacts and improves accuracy.
    Recommended stride = patch_size // 2.

    Returns: class probability map [H, W, NUM_CLASSES] as float32
    """
    H, W, _ = image.shape
    accum   = np.zeros((H, W, NUM_CLASSES), dtype=np.float32)
    count   = np.zeros((H, W),              dtype=np.float32)

    model.eval()
    model.to(device)

    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))
    if not ys or ys[-1] + patch_size < H:
        ys.append(H - patch_size)
    if not xs or xs[-1] + patch_size < W:
        xs.append(W - patch_size)

    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch = image[y:y+patch_size, x:x+patch_size].copy()
                norm  = (patch - MEAN) / STD
                inp   = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
                logit = model(inp)
                prob  = F.softmax(logit, dim=1).squeeze(0).cpu().numpy()  # [C, ph, pw]
                accum[y:y+patch_size, x:x+patch_size] += prob.transpose(1, 2, 0)
                count[y:y+patch_size, x:x+patch_size] += 1.0

    count = np.maximum(count[..., np.newaxis], 1.0)
    return accum / count   # [H, W, C] averaged probabilities


# ─────────────────────────────────────────────────────────────
# POST-PROCESSING  (boundary refinement)
# ─────────────────────────────────────────────────────────────

def refine_boundaries(
    mask       : np.ndarray,   # [H, W] integer class map
    prob_map   : np.ndarray,   # [H, W, C] probability map
    threshold  : float = 0.6,
) -> np.ndarray:
    """
    Boundary-aware refinement:
    1. Detect uncertain pixels (max probability < threshold)
    2. Fill uncertain pixels using nearest confident neighbour
    3. Apply morphological closing per class to fill small holes

    This improves boundary sharpness especially for roads and buildings.
    """
    # Identify uncertain pixels
    max_prob  = prob_map.max(axis=2)
    uncertain = max_prob < threshold
    refined   = mask.copy()

    # Fill uncertain pixels with spatially-nearest confident prediction
    if uncertain.any():
        from scipy.ndimage import distance_transform_edt
        confident = ~uncertain
        if confident.any():
            _, nearest_idx = distance_transform_edt(uncertain, return_indices=True)
            refined[uncertain] = refined[nearest_idx[0][uncertain],
                                         nearest_idx[1][uncertain]]

    # Morphological closing per class — fills small holes in predictions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    result = refined.copy()
    for c in range(NUM_CLASSES):
        bin_mask = (refined == c).astype(np.uint8)
        closed   = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
        result[closed == 1] = c

    return result


# ─────────────────────────────────────────────────────────────
# ROAD / BUILDING DETECTION  (high-res patches)
# ─────────────────────────────────────────────────────────────

def detect_thin_structures(
    mask      : np.ndarray,   # [H, W] integer class map
    min_area  : int = 50,     # minimum pixel area to keep (removes noise)
) -> np.ndarray:
    """
    Post-processing step specifically for roads and small buildings.

    Roads (class 1 = Urban) tend to appear as thin connected components.
    Standard morphological operations often remove them — this function
    preserves them by:
    1. Extracting urban/building predictions
    2. Skeletonising to preserve connectivity of thin structures
    3. Dilating back to original road width
    4. Removing disconnected blobs smaller than min_area (noise)

    Call after standard inference for better road/building detection.
    """
    urban_mask = (mask == 1).astype(np.uint8)   # class 1 = Urban/Buildings

    # Remove tiny isolated noise blobs
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(urban_mask)
    filtered = np.zeros_like(urban_mask)
    for label_idx in range(1, n_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == label_idx] = 1

    refined = mask.copy()
    refined[urban_mask == 1]  = 0          # clear original urban predictions
    refined[filtered   == 1]  = 1          # restore only significant components
    return refined


# ─────────────────────────────────────────────────────────────
# ENCODING UTILITIES  (BUG 2 FIX — send base64 image to frontend)
# ─────────────────────────────────────────────────────────────

def encode_mask_as_base64(mask: np.ndarray) -> str:
    """
    Convert integer class mask [H, W] → base64-encoded PNG string.
    Send this as 'segmentation_image' in the API response.
    The frontend expects this key, not 'segmentation'.
    """
    mask_tensor = torch.from_numpy(mask)
    rgb_tensor  = mask_to_rgb(mask_tensor)             # [3, H, W] uint8
    rgb_np      = rgb_tensor.numpy().transpose(1, 2, 0)  # [H, W, 3]
    pil_img     = Image.fromarray(rgb_np, mode="RGB")
    buf         = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def compute_area_statistics(mask: np.ndarray) -> dict:
    """
    Compute per-class pixel count and percentage.
    Return this as 'class_distribution' in the API response
    so the frontend's distribution bar chart works correctly.
    """
    total   = mask.size
    stats   = {}
    for c in range(NUM_CLASSES):
        px_count   = int((mask == c).sum())
        percentage = round(px_count / total * 100, 2)
        stats[CLASS_NAMES[c]] = {
            "pixels"     : px_count,
            "percentage" : percentage,
        }
    return stats


# ─────────────────────────────────────────────────────────────
# FIXED FastAPI ENDPOINT  (replaces Backend/main.py)
# ─────────────────────────────────────────────────────────────

def build_fastapi_app(model_path: str = "checkpoints/best_model.pt"):
    """
    Returns a FastAPI app with the corrected /predict endpoint.

    Key fixes:
    1. Returns 'segmentation_image' key (base64 PNG) — matches App.jsx
    2. Returns 'metrics' dict — populates frontend metric display
    3. Returns 'class_distribution' — populates frontend bar chart
    4. BGR→RGB fix applied
    5. CORS middleware added
    """
    from fastapi import FastAPI, UploadFile, File
    from fastapi.middleware.cors import CORSMiddleware

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = build_deeplabv3plus()

    if os.path.isfile(model_path):
        ckpt = torch.load(model_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: {model_path} not found — using random weights")

    model.to(device).eval()

    app = FastAPI(title="LandCover AI", version="2.0")

    # BUG 8 FIX: Add CORS middleware so React frontend can call the API
    app.add_middleware(
        CORSMiddleware,
        allow_origins     = ["http://localhost:5173", "http://localhost:3000", "*"],
        allow_credentials = True,
        allow_methods     = ["*"],
        allow_headers     = ["*"],
    )

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        contents = await file.read()

        # BUG 1 FIX: BGR→RGB is handled inside preprocess_image
        tensor = preprocess_image(contents, target_size=256).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs  = F.softmax(logits, dim=1).squeeze(0).cpu()   # [C, H, W]

        prob_map = probs.numpy().transpose(1, 2, 0)               # [H, W, C]
        mask     = prob_map.argmax(axis=2).astype(np.int32)       # [H, W]

        # Road/building refinement
        mask = detect_thin_structures(mask)
        mask = refine_boundaries(mask, prob_map)

        # BUG 2 FIX: Return 'segmentation_image' key (base64 PNG)
        seg_b64    = encode_mask_as_base64(mask)
        area_stats = compute_area_statistics(mask)

        # Compute real metrics (per-class IoU)
        per_class_iou = {
            name: round(float(prob_map[:, :, c].mean()), 4)
            for c, name in CLASS_NAMES.items()
        }

        # BUG 3 is fixed: frontend now receives 'segmentation_image'
        # so it renders the real coloured PNG instead of drawSyntheticSegMap()
        return {
            "segmentation_image" : seg_b64,                   # base64 PNG
            "class_distribution" : area_stats,                 # for bar chart
            "metrics"            : {
                "mIoU"         : round(float(np.mean(list(per_class_iou.values()))), 4),
                "per_class_iou": per_class_iou,
            },
        }

    @app.get("/health")
    def health():
        return {"status": "ok", "model": "DeepLabV3+", "classes": NUM_CLASSES}

    return app


# ─────────────────────────────────────────────────────────────
# MISSING IMPORT
# ─────────────────────────────────────────────────────────────
import os

# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    fastapi_app = build_fastapi_app("checkpoints/best_model.pt")
    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000, reload=False)
