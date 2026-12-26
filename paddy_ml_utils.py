"""
PaddyGuard AI - Shared ML Preprocessing, Low-Light Enhancement, Multi-Label TTA & Video Keyframe Engine
Shared by BOTH training and app.py inference so there is zero train/serve skew.
"""
import io
import os
import tempfile
import numpy as np
from PIL import Image

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


def assess_lighting_condition(image: Image.Image) -> tuple[str, float]:
    """
    Analyzes luminance distribution to categorize capture lighting:
    - 'low_light_night': dark dusk/night/flash-edge image
    - 'harsh_glare': overexposed midday sun / blown highlights
    - 'moderate_shade': overcast or shaded canopy
    - 'daylight': well-lit balanced scene
    """
    arr = np.array(image.convert("RGB"), dtype=np.uint8)
    # Perceptual luminance
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_lum = float(np.mean(lum))
    hi_frac = float(np.mean(lum > 235))
    lo_frac = float(np.mean(lum < 45))

    if mean_lum < 72 or lo_frac > 0.45:
        return "low_light_night", round(mean_lum, 1)
    if mean_lum > 205 or hi_frac > 0.30:
        return "harsh_glare", round(mean_lum, 1)
    if mean_lum < 105:
        return "moderate_shade", round(mean_lum, 1)
    return "daylight", round(mean_lum, 1)


def enhance_low_light(image: Image.Image, force: bool = False) -> tuple[Image.Image, str]:
    """
    Applies gentle LAB-space CLAHE + adaptive gamma correction for night, shadow,
    or harsh-glare field photos so foliar lesions & chlorosis remain visible.
    Returns (enhanced_pil_image, lighting_tag).
    """
    img_rgb = image.convert("RGB")
    lighting, mean_lum = assess_lighting_condition(img_rgb)

    if not force and lighting == "daylight":
        return img_rgb, lighting

    arr = np.array(img_rgb, dtype=np.uint8)

    if lighting == "low_light_night":
        gamma = max(0.45, min(0.80, np.log(0.48) / np.log(max(mean_lum / 255.0, 0.04))))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        arr = lut[arr]
    elif lighting == "moderate_shade":
        lut = np.array([((i / 255.0) ** 0.84) * 255 for i in range(256)], dtype=np.uint8)
        arr = lut[arr]
    elif lighting == "harsh_glare":
        lut = np.array([((i / 255.0) ** 1.18) * 255 for i in range(256)], dtype=np.uint8)
        arr = lut[arr]

    if CV2_AVAILABLE:
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        lab = cv2.merge((l_ch, a_ch, b_ch))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(arr), lighting


def compute_plant_ratio(image: Image.Image) -> tuple[float, float]:
    """
    Computes (plant_pixel_ratio, abnormal_lesion_or_chlorosis_ratio) after lighting normalization.
    More tolerant of pale/bleached nutrient deficiencies, purple phosphorus stress, and low light.
    """
    enhanced, _ = enhance_low_light(image)
    img_rgb = np.array(enhanced.convert("RGB"), dtype=np.float32)
    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    total_pixels = r.size

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    delta = max_c - min_c
    sat = np.zeros_like(max_c)
    nz = max_c > 0
    sat[nz] = delta[nz] / max_c[nz]
    val = max_c / 255.0

    hue = np.zeros_like(max_c)
    dnz = delta > 0
    mr = dnz & (max_c == r)
    hue[mr] = (60.0 * ((g[mr] - b[mr]) / delta[mr]) + 360.0) % 360.0
    mg = dnz & (max_c == g) & (~mr)
    hue[mg] = (60.0 * ((b[mg] - r[mg]) / delta[mg]) + 120.0) % 360.0
    mb = dnz & (~mr) & (~mg)
    hue[mb] = (60.0 * ((r[mb] - g[mb]) / delta[mb]) + 240.0) % 360.0

    exg = 2.0 * g - r - b
    is_green = (hue >= 42.0) & (hue <= 170.0) & (sat >= 0.12) & (val >= 0.10) & (exg > 2.0)
    is_yellow = (hue >= 28.0) & (hue < 45.0) & (sat >= 0.22) & (val >= 0.15) & (g >= r * 0.78)
    is_bronze_brown = (hue >= 15.0) & (hue < 38.0) & (sat >= 0.28) & (val >= 0.15) & (val <= 0.78) & (r > b * 1.35)
    is_plant = is_green | is_yellow | is_bronze_brown
    plant_pixels = int(np.sum(is_plant))
    plant_ratio = plant_pixels / max(total_pixels, 1)

    if plant_pixels == 0:
        return 0.0, 0.0

    # Necrotic lesions (brown/black/grey spots) + chlorosis (pale/yellow/bleached)
    is_lesion = is_plant & (
        ((r > g * 1.03) & (r > b * 1.10) & (val < 0.78) & (val > 0.10))
        | ((r < 72) & (g < 72) & (b < 72) & (val > 0.08))
        | ((np.abs(r - g) < 18) & (np.abs(g - b) < 18) & (val >= 0.50) & (val < 0.92))
    )
    is_chlorotic = is_plant & (
        ((hue >= 30.0) & (hue < 98.0) & (val >= 0.25))
        | ((val >= 0.65) & (sat <= 0.32))
        | (r > g * 0.74)
    )
    abnormal_ratio = float(np.sum(is_lesion | is_chlorotic)) / max(plant_pixels, 1)
    return float(plant_ratio), abnormal_ratio


def build_dual_head_model(num_classes: int, arch: str = "efficientnet_b0", pretrained: bool = False):
    """
    Dual-Head Deep Vision Classifier:
    - Backbone: EfficientNet-B0 (1280-dim features, ~17 MB checkpoint) or MobileNetV3-Large
    - head_cls: calibrated single-label logits (trained with class-balanced label-smoothed CE)
    - head_multi: multi-label presence logits (trained with BCE on single + composite dual-disorder leaves)
    """
    import torch
    import torch.nn as nn
    from torchvision import models

    class PaddyDualHeadNet(nn.Module):
        def __init__(self, n_cls: int, backbone_name: str, use_pretrained: bool):
            super().__init__()
            self.arch = backbone_name
            if backbone_name == "efficientnet_b0":
                w = models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
                base = models.efficientnet_b0(weights=w)
                self.features = base.features
                self.pool = base.avgpool
                feat_dim = base.classifier[1].in_features
            elif backbone_name == "efficientnet_b2":
                w = models.EfficientNet_B2_Weights.DEFAULT if use_pretrained else None
                base = models.efficientnet_b2(weights=w)
                self.features = base.features
                self.pool = base.avgpool
                feat_dim = base.classifier[1].in_features
            elif backbone_name == "mobilenet_v3_large":
                w = models.MobileNet_V3_Large_Weights.DEFAULT if use_pretrained else None
                base = models.mobilenet_v3_large(weights=w)
                self.features = base.features
                self.pool = base.avgpool
                feat_dim = 960
            else:
                w = models.MobileNet_V3_Small_Weights.DEFAULT if use_pretrained else None
                base = models.mobilenet_v3_small(weights=w)
                self.features = base.features
                self.pool = base.avgpool
                feat_dim = 576

            self.neck = nn.Sequential(
                nn.Flatten(),
                nn.LayerNorm(feat_dim),
                nn.Dropout(p=0.30),
                nn.Linear(feat_dim, 512),
                nn.SiLU(),
                nn.Dropout(p=0.20),
            )
            self.head_cls = nn.Linear(512, n_cls)
            self.head_multi = nn.Linear(512, n_cls)

        def forward(self, x):
            f = self.pool(self.features(x))
            h = self.neck(f)
            return self.head_cls(h), self.head_multi(h)

    return PaddyDualHeadNet(num_classes, arch, pretrained)


def get_eval_transform(img_size: int = 224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def predict_with_tta_and_patches(
    model,
    image: Image.Image,
    classes: list,
    img_size: int = 224,
    temperature: float = 1.0,
    enable_patches: bool = True,
    multi_threshold: float = 0.42,
    is_dual_head: bool = True,
) -> dict:
    """
    Robust multi-view inference across angles, lighting (day/night/glare), and multi-leaf regions:
    1. Builds 5 TTA views of the full image (original, flip, center crop, +12° tilt, lighting-enhanced).
    2. If enable_patches=True and image is large enough, scans 4 overlapping leaf quadrants to catch
       CO-OCCURRING infections & nutrient deficiencies (multi-issue scanning!).
    Returns calibrated softmax probabilities, multi-label scores, top-K candidates, and patch hits.
    """
    import torch
    from PIL import ImageOps

    transform = get_eval_transform(img_size)
    raw_rgb = image.convert("RGB")
    enhanced_rgb, lighting = enhance_low_light(raw_rgb, force=False)
    w, h = raw_rgb.size

    # Center zoom crop (focuses closely on leaf lesions/chlorosis)
    cw, ch = int(w * 0.78), int(h * 0.78)
    cx0, cy0 = (w - cw) // 2, (h - ch) // 2
    center_crop = enhanced_rgb.crop((cx0, cy0, cx0 + cw, cy0 + ch))

    # Second tighter zoom (focuses closely on lesion texture without black rotation corners)
    zw, zh = int(w * 0.68), int(h * 0.68)
    zx0, zy0 = (w - zw) // 2, (h - zh) // 2
    tight_crop = enhanced_rgb.crop((zx0, zy0, zx0 + zw, zy0 + zh))

    tta_views = [
        raw_rgb,
        ImageOps.mirror(raw_rgb),
        enhanced_rgb,
        center_crop,
        ImageOps.mirror(tight_crop),
    ]

    # View weights (favor enhanced + original + mirror + crops)
    weights = np.array([0.24, 0.20, 0.24, 0.18, 0.14], dtype=np.float32)

    batch = torch.stack([transform(v) for v in tta_views])
    with torch.no_grad():
        out = model(batch)
        if is_dual_head and isinstance(out, (tuple, list)):
            logits_cls, logits_multi = out[0], out[1]
            probs_cls = torch.softmax(logits_cls / max(temperature, 0.25), dim=1).cpu().numpy()
            probs_multi = torch.sigmoid(logits_multi).cpu().numpy()
        else:
            logits_cls = out[0] if isinstance(out, (tuple, list)) else out
            probs_cls = torch.softmax(logits_cls / max(temperature, 0.25), dim=1).cpu().numpy()
            probs_multi = probs_cls.copy()

    avg_cls = np.sum(probs_cls * weights[:, None], axis=0)
    avg_multi = np.sum(probs_multi * weights[:, None], axis=0)

    # Multi-region patch scan to detect multiple infections/deficiencies in one frame!
    patch_hits = {}
    if enable_patches and min(w, h) >= 200:
        pw, ph = int(w * 0.62), int(h * 0.62)
        coords = [
            ("top_left", (0, 0, pw, ph)),
            ("top_right", (w - pw, 0, w, ph)),
            ("bottom_left", (0, h - ph, pw, h)),
            ("bottom_right", (w - pw, h - ph, w, h)),
        ]
        patch_imgs = []
        valid_regions = []
        for rname, box in coords:
            crop = enhanced_rgb.crop(box)
            pr, _ = compute_plant_ratio(crop)
            if pr >= 0.30:  # Only analyze regions with substantial plant foliage
                patch_imgs.append(transform(crop))
                valid_regions.append(rname)

        if patch_imgs:
            pbatch = torch.stack(patch_imgs)
            with torch.no_grad():
                pout = model(pbatch)
                if is_dual_head and isinstance(pout, (tuple, list)):
                    p_cls = torch.softmax(pout[0] / max(temperature, 0.25), dim=1).cpu().numpy()
                    p_mul = torch.sigmoid(pout[1]).cpu().numpy()
                else:
                    pl = pout[0] if isinstance(pout, (tuple, list)) else pout
                    p_cls = torch.softmax(pl / max(temperature, 0.25), dim=1).cpu().numpy()
                    p_mul = p_cls.copy()

            for rname, pc, pm in zip(valid_regions, p_cls, p_mul):
                top_i = int(np.argmax(pc))
                top_cls_name = classes[top_i]
                top_p = float(pc[top_i])
                if top_p >= 0.65 and "Non_Plant" not in top_cls_name and "Healthy" not in top_cls_name:
                    prev = patch_hits.get(top_cls_name, {"prob": 0.0, "regions": []})
                    prev["prob"] = max(prev["prob"], top_p)
                    prev["regions"].append(rname)
                    patch_hits[top_cls_name] = prev
                # Gently boost multi-label score only with strong patch evidence
                avg_multi = np.maximum(avg_multi, pm * 0.78)

    # Sort single-label candidates
    order = np.argsort(avg_cls)[::-1]
    top_candidates = [
        {"class_name": classes[int(i)], "confidence": round(float(avg_cls[int(i)]) * 100.0, 2)}
        for i in order[:5]
    ]

    # Build multi-issue detections (exclude Non_Plant & Healthy when disorders exist)
    disorder_detections = []
    for idx, cname in enumerate(classes):
        if "Non_Plant" in cname or "Healthy" in cname:
            continue
        p_cls_v = float(avg_cls[idx])
        p_mul_v = float(avg_multi[idx])
        patch_info = patch_hits.get(cname)
        # Combined presence score
        score = max(p_cls_v, p_mul_v)
        if patch_info:
            score = max(score, patch_info["prob"] * 0.92)
        if score >= multi_threshold:
            disorder_detections.append({
                "class_name": cname,
                "confidence": round(score * 100.0, 2),
                "cls_prob": round(p_cls_v * 100.0, 2),
                "multi_prob": round(p_mul_v * 100.0, 2),
                "regions": patch_info["regions"] if patch_info else ["full_leaf"],
            })

    disorder_detections.sort(key=lambda x: x["confidence"], reverse=True)
    # Cap displayed secondary issues to top 4 most likely distinct disorders
    disorder_detections = disorder_detections[:4]

    return {
        "lighting_condition": lighting,
        "top_class": top_candidates[0]["class_name"],
        "top_confidence": top_candidates[0]["confidence"],
        "top_candidates": top_candidates,
        "multi_detections": disorder_detections,
        "avg_cls_probs": avg_cls,
        "avg_multi_probs": avg_multi,
        "patch_hits": patch_hits,
    }


def extract_video_keyframes(video_bytes: bytes, max_frames: int = 8, suffix: str = ".mp4") -> list[dict]:
    """
    Extracts sharp, diverse keyframes across angles/plants from a farmer's field video.
    Filters out blurry frames (Laplacian variance) and near-duplicate frames (histogram delta).
    """
    if not CV2_AVAILABLE:
        return []

    tmp_path = None
    frames_out = []
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if total_frames <= 0:
            total_frames = 300

        # Sample up to ~24 candidate positions evenly across the video
        sample_count = min(24, max(max_frames * 2, 8), total_frames)
        step = max(1, total_frames // sample_count)

        candidates = []
        idx = 0
        prev_hist = None
        while idx < total_frames and len(candidates) < 24:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            hist = cv2.calcHist([rgb], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            cv2.normalize(hist, hist)
            diff = 1.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))

            if diff >= 0.14 or prev_hist is None:
                pil_frame = Image.fromarray(rgb)
                pil_frame.thumbnail((640, 640), Image.Resampling.LANCZOS)
                candidates.append({
                    "frame_idx": idx,
                    "timestamp_sec": round(idx / max(fps, 1.0), 1),
                    "sharpness": round(sharpness, 1),
                    "diversity": round(diff, 3),
                    "image": pil_frame,
                })
                prev_hist = hist
            idx += step

        cap.release()

        # Rank primarily by sharpness, keeping chronological order for selected frames
        candidates.sort(key=lambda x: x["sharpness"], reverse=True)
        selected = candidates[:max_frames]
        selected.sort(key=lambda x: x["timestamp_sec"])
        frames_out = selected
    except Exception:
        pass
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return frames_out
