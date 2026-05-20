"""
improved_model.py
=================
Improved segmentation architectures for Land Cover Mapping.
Replaces the current U-Net (classes=3, no pretrained encoder) with:
  1. DeepLabV3+ with ResNet50 encoder  — best practical upgrade
  2. U-Net++ with EfficientNet-B4 encoder — sharper boundaries
  3. SegFormer-B2                        — best long-range context

All models output 5 channels corresponding to:
    0 = Vegetation
    1 = Urban / Buildings
    2 = Agriculture
    3 = Water
    4 = Barren Land

Requirements:
    pip install segmentation-models-pytorch timm transformers torchvision
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
NUM_CLASSES   = 5          # Vegetation, Urban, Agriculture, Water, Barren
IN_CHANNELS   = 3          # RGB  (change to 4 if you add NIR)
IMG_SIZE      = 256        # Input tile size in pixels

CLASS_NAMES = {
    0: "Vegetation",
    1: "Urban/Buildings",
    2: "Agriculture",
    3: "Water",
    4: "Barren",
}

# CORINE-aligned colour palette for visualisation (RGB)
CLASS_COLORS = {
    0: (34,  139,  34),   # Vegetation   — forest green
    1: (169, 169, 169),   # Urban        — grey
    2: (255, 215,   0),   # Agriculture  — gold
    3: (30,  144, 255),   # Water        — dodger blue
    4: (210, 180, 140),   # Barren       — tan
}


# ─────────────────────────────────────────────────────────────
# MODEL 1: DeepLabV3+  (RECOMMENDED — best immediate upgrade)
# ─────────────────────────────────────────────────────────────
def build_deeplabv3plus(num_classes=NUM_CLASSES, in_channels=IN_CHANNELS):
    """
    DeepLabV3+ with ResNet50 encoder pretrained on ImageNet.
    ASPP captures multi-scale context at 4 different dilation rates,
    which directly fixes the 'no spatial structure' problem.

    Key improvements over current U-Net:
    - ImageNet pretrained encoder (your current model has encoder_weights=None)
    - Atrous convolutions preserve spatial resolution throughout
    - Multi-scale feature fusion via ASPP
    - Decoder explicitly uses low-level features for boundary sharpness
    """
    model = smp.DeepLabV3Plus(
        encoder_name        = "resnet50",        # stronger than resnet34
        encoder_weights     = "imagenet",        # CRITICAL: use pretrained weights
        in_channels         = in_channels,
        classes             = num_classes,
        activation          = None,              # raw logits — we apply softmax in loss
        encoder_output_stride = 16,             # 16 = good balance speed/accuracy
        decoder_atrous_rates  = (6, 12, 18),    # ASPP dilation rates
    )
    return model


# ─────────────────────────────────────────────────────────────
# MODEL 2: U-Net++  (sharper boundaries, good for buildings)
# ─────────────────────────────────────────────────────────────
def build_unetplusplus(num_classes=NUM_CLASSES, in_channels=IN_CHANNELS):
    """
    U-Net++ with EfficientNet-B4 encoder.
    Dense nested skip connections provide richer gradient flow
    and significantly sharper segmentation boundaries vs vanilla U-Net.
    Best for detecting buildings, roads, field boundaries.
    """
    model = smp.UnetPlusPlus(
        encoder_name    = "efficientnet-b4",
        encoder_weights = "imagenet",
        in_channels     = in_channels,
        classes         = num_classes,
        activation      = None,
        decoder_channels = (256, 128, 64, 32, 16),
    )
    return model


# ─────────────────────────────────────────────────────────────
# MODEL 3: SegFormer  (best for long-range spatial context)
# ─────────────────────────────────────────────────────────────
class SegFormerForLandCover(nn.Module):
    """
    SegFormer-B2 from HuggingFace Transformers.
    Mix Transformer encoder captures long-range dependencies
    across the entire image — critical for large homogeneous land cover
    regions (water bodies, forest). Lightweight MLP decoder.

    Recommended when: you have >10k training images and a GPU.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        try:
            from transformers import SegformerForSemanticSegmentation
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/mit-b2",
                num_labels          = num_classes,
                ignore_mismatched_sizes = True,
            )
        except ImportError:
            raise ImportError("pip install transformers")
        self.num_classes = num_classes

    def forward(self, x):
        outputs = self.model(pixel_values=x)
        # SegFormer outputs at H/4 x W/4; upsample to input size
        logits = F.interpolate(
            outputs.logits,
            size  = x.shape[-2:],
            mode  = "bilinear",
            align_corners = False,
        )
        return logits


# ─────────────────────────────────────────────────────────────
# MODEL 4: HRNet  (best for narrow structures — roads)
# ─────────────────────────────────────────────────────────────
def build_hrnet(num_classes=NUM_CLASSES, in_channels=IN_CHANNELS):
    """
    HRNet maintains high-resolution feature maps in parallel branches
    throughout the entire network. Unlike U-Net which downsamples to
    a bottleneck, HRNet never loses spatial resolution, making it the
    best architecture for detecting narrow structures like roads and
    field boundaries.

    Requires: pip install segmentation-models-pytorch[timm]
    """
    model = smp.Unet(
        encoder_name    = "tu-hrnet_w48",   # HRNet-W48 via timm
        encoder_weights = "imagenet",
        in_channels     = in_channels,
        classes         = num_classes,
        activation      = None,
    )
    return model


# ─────────────────────────────────────────────────────────────
# FEATURE PYRAMID NETWORK  (good for multi-scale detection)
# ─────────────────────────────────────────────────────────────
def build_fpn(num_classes=NUM_CLASSES, in_channels=IN_CHANNELS):
    """
    FPN aggregates features from multiple encoder scales and fuses them.
    Good middle ground — better multi-scale detection than U-Net,
    faster than HRNet.
    """
    model = smp.FPN(
        encoder_name    = "resnet50",
        encoder_weights = "imagenet",
        in_channels     = in_channels,
        classes         = num_classes,
        activation      = None,
        upsampling      = 4,
    )
    return model


# ─────────────────────────────────────────────────────────────
# MASK → COLOUR IMAGE  (replaces the fake frontend renderer)
# ─────────────────────────────────────────────────────────────
def mask_to_rgb(mask: torch.Tensor) -> torch.Tensor:
    """
    Convert integer class mask [H, W] → RGB image [3, H, W] (uint8).
    Use this on the backend and send as base64 PNG to the frontend
    to fix the horizontal-bands rendering bug.

    Args:
        mask: torch.Tensor of shape [H, W] with values in [0, NUM_CLASSES-1]
    Returns:
        rgb: torch.Tensor of shape [3, H, W], dtype=uint8
    """
    H, W = mask.shape
    rgb = torch.zeros((3, H, W), dtype=torch.uint8)
    for class_idx, color in CLASS_COLORS.items():
        pixels = (mask == class_idx)
        rgb[0][pixels] = color[0]
        rgb[1][pixels] = color[1]
        rgb[2][pixels] = color[2]
    return rgb


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    batch = torch.randn(2, IN_CHANNELS, IMG_SIZE, IMG_SIZE).to(device)

    print("\n--- DeepLabV3+ ---")
    m1 = build_deeplabv3plus().to(device)
    out = m1(batch)
    print(f"  Input:  {batch.shape}")
    print(f"  Output: {out.shape}")   # expect [2, 5, 256, 256]

    print("\n--- U-Net++ ---")
    m2 = build_unetplusplus().to(device)
    out = m2(batch)
    print(f"  Output: {out.shape}")

    print("\n--- FPN ---")
    m3 = build_fpn().to(device)
    out = m3(batch)
    print(f"  Output: {out.shape}")

    # Test mask colouring
    fake_mask = torch.randint(0, NUM_CLASSES, (IMG_SIZE, IMG_SIZE))
    rgb = mask_to_rgb(fake_mask)
    print(f"\n--- Mask→RGB: {rgb.shape} (dtype={rgb.dtype}) ---")
    print("All models OK.")
