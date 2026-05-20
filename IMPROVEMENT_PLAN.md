# Land Cover Segmentation — Improvement Plan
## Step-by-Step Action Guide

---

## PHASE 1 — Fix Critical Bugs First (No Training Required)
*These fixes will eliminate the horizontal bands immediately.*

### Step 1.1 — Fix API response key mismatch (Backend/main.py)
Replace:
```python
return {"segmentation": mask.tolist()}
```
With (see improved_inference.py → build_fastapi_app):
```python
return {
    "segmentation_image": encode_mask_as_base64(mask),
    "class_distribution": compute_area_statistics(mask),
    "metrics": {...}
}
```
**Why:** App.jsx looks for `result.segmentation_image`. The key `segmentation`
is never read, so the frontend always falls back to `drawSyntheticSegMap()`,
which draws horizontal colour bands by design.

### Step 1.2 — Add CORS middleware (Backend/main.py)
```python
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
```
**Why:** Without CORS headers, every API call from the React dev server fails
with a browser CORS error, meaning the backend is never actually reached.

### Step 1.3 — Fix BGR→RGB inversion (app.py + Backend/main.py)
Replace any `cv2.imdecode` + direct model call with:
```python
img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # ADD THIS LINE
```
**Why:** OpenCV decodes images in BGR order. Your model was trained expecting
RGB. This causes systematic colour-channel swapping that corrupts every prediction.

---

## PHASE 2 — Fix Model Class Count
*The model must output 5 classes, not 3.*

### Step 2.1 — Update classes parameter
In `app.py`, replace:
```python
model = smp.Unet(encoder_name="resnet34", classes=3, ...)
```
With:
```python
model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", classes=5)
```
**Class index mapping:**
| Index | Class        |
|-------|--------------|
| 0     | Vegetation   |
| 1     | Urban/Buildings |
| 2     | Agriculture  |
| 3     | Water        |
| 4     | Barren       |

---

## PHASE 3 — Fix Preprocessing
*Proper normalisation significantly improves convergence.*

### Step 3.1 — Compute dataset statistics
```python
from improved_training import compute_dataset_stats
mean, std = compute_dataset_stats("data/images/train/")
# Save output and update SENTINEL2_MEAN / SENTINEL2_STD constants
```

### Step 3.2 — Apply proper normalisation
Replace `image / 255.0` with:
```python
img = img.astype(np.float32) / 255.0
img = (img - mean) / std
```

---

## PHASE 4 — Retrain With Improved Pipeline

### Step 4.1 — Prepare pixel-level annotation masks
EuroSAT has scene-level labels only. For pixel-level segmentation training,
you need one of:
- **DeepGlobe Land Cover Dataset** — already used in Sprint 3, has pixel masks
- **Potsdam/Vaihingen dataset** — high-res aerial, good for buildings/roads
- **LoveDA** — urban/rural mixed, close to your 5-class taxonomy
- **OpenEarthMap** — 8-class, global, Sentinel-2 compatible

### Step 4.2 — Run training
```bash
python improved_training.py
# Monitors: mIoU, Kappa, OA
# Saves: checkpoints/best_model.pt
```

### Step 4.3 — Training hyperparameters (confirmed best from Sprint 3)
| Parameter        | Value           |
|-----------------|-----------------|
| Model           | DeepLabV3+ ResNet50 |
| Optimizer       | AdamW           |
| Learning Rate   | 1e-4            |
| Batch Size      | 8 (reduce to 4 if OOM) |
| Scheduler       | Cosine Annealing |
| Loss            | Dice + Focal (0.5/0.5) |
| Epochs          | 100 (early stop patience=15) |
| Mixed Precision | Yes (FP16)      |

---

## PHASE 5 — Road & Building Detection Improvements

### Step 5.1 — Use higher-resolution patches
Increase patch size from 64px to 256px or 512px. Roads at 10m/px resolution
are less than 2px wide in 64px patches — physically invisible.

### Step 5.2 — Multi-scale inference
Use the sliding window inference from `improved_inference.py`:
```python
from improved_inference import sliding_window_predict
prob_map = sliding_window_predict(model, image, patch_size=256, stride=128)
```

### Step 5.3 — Add boundary-aware loss
Combine standard loss with a boundary term:
```python
# Add to CombinedLoss: penalise predictions near ground-truth boundaries extra
# See: BoundaryLoss in literature, or use focal loss with higher gamma near edges
```

### Step 5.4 — Post-processing for thin structures
```python
from improved_inference import detect_thin_structures
mask = detect_thin_structures(mask, min_area=50)
```

---

## PHASE 6 — Handle Viewpoint Mismatch (Satellite vs Drone)

### Option A — Domain adaptation at inference time
Apply Test-Time Augmentation (TTA): run inference 4-8 times with different
flips/rotations, then average the probability maps.
```python
augmented_preds = []
for transform in [no_flip, h_flip, v_flip, rot90]:
    transformed = transform(image)
    pred = model(preprocess(transformed))
    augmented_preds.append(undo_transform(pred))
final_pred = torch.stack(augmented_preds).mean(0).argmax(1)
```

### Option B — Train with viewpoint augmentation
The `get_train_transforms()` in `improved_training.py` already includes
ShiftScaleRotate(rotate_limit=30), HorizontalFlip, VerticalFlip, RandomRotate90.
This teaches the model invariance to viewpoint changes.

### Option C — Separate models per sensor type
Train one model on Sentinel-2 nadir imagery and a separate model on drone/aerial
imagery. Use image metadata (GSD, sensor type) to route inference.

---

## ARCHITECTURE SELECTION GUIDE

| Problem | Best Architecture |
|---------|------------------|
| Horizontal bands (current issue) | Any properly trained model — fix preprocessing first |
| Large homogeneous regions (water, forest) | SegFormer-B2 |
| Roads, narrow structures | HRNet-W48 |
| Small buildings | U-Net++ + EfficientNet-B4 |
| Best overall balance | DeepLabV3+ + ResNet50 ← START HERE |
| Limited GPU memory | U-Net + MobileNetV3 |
| Best accuracy (no constraint) | SegFormer-B5 or Mask2Former |

---

## EVALUATION CHECKLIST

After every training run, report these metrics:
- [ ] Overall Accuracy (OA)
- [ ] Mean IoU (mIoU) across all 5 classes
- [ ] Per-class IoU (identify which classes are failing)
- [ ] Cohen's Kappa
- [ ] Confusion matrix (reveals class confusion pairs)
- [ ] Boundary F1 score (measures sharpness of predictions)

Target performance benchmarks:
| Metric  | Current (with bugs) | After Phase 1-3 fixes | After retraining |
|---------|--------------------|-----------------------|-----------------|
| mIoU    | Unknown (fake: 0.873) | ~0.45–0.55 | 0.65–0.75 |
| Kappa   | Unknown (fake: 0.887) | ~0.50–0.60 | 0.70–0.80 |
| OA      | Unknown (fake: 0.912) | ~0.70–0.80 | 0.85–0.92 |

---

## FILE REFERENCE

| File | Purpose |
|------|---------|
| `improved_model.py` | DeepLabV3+, U-Net++, SegFormer, HRNet architectures |
| `improved_training.py` | Full training loop, augmentation, loss functions |
| `improved_inference.py` | Fixed FastAPI backend + all preprocessing fixes |
| `IMPROVEMENT_PLAN.md` | This file |
