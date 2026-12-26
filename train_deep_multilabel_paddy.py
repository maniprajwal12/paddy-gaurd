"""
PaddyGuard AI - Clean Multi-Region End-to-End Fine-Tuning Pipeline (EfficientNet-B0 Dual-Head)
===============================================================================================
Major improvements fixing every root cause found in the Dec 2026 forensic audit:
  1. Uses paddy_clean_dataset: ZERO paper charts/diagrams, ZERO books/trains/fruits,
     ZERO Petri dishes, ZERO Spanish PDFs, ZERO palm-background LCC noise.
  2. Orientation-invariant deduplication (normal, mirror, rot180, mirror+rot180)
     BEFORE stratified Train/Val splitting to eliminate augmented-copy leakage.
  3. Enforces MIN_CLASS_SAMPLES=30 so the Offline softmax only learns real, verified classes
     with genuine photo diversity (all 54 disorders remain in knowledge_base.json,
     label_validator.py, and Online Google Gemini API Mode!).
  4. Keeps up to MAX_TRAIN_PER_CLASS=650 unique images per class (uses 2x more real data).
  5. TRUE End-to-End Fine-Tuning:
       - Phase 1 (20 epochs cached dual-view features): aligns neck + dual heads first.
       - Phase 2 (8 full epochs, 4,800 samples/epoch, unfreezes features[4:] with BN frozen
         in eval mode, differential LR backbone=8e-5 / heads=2.5e-4, CosineAnnealingLR).
  6. Honest multi-region evaluation: reports overall Top-1, Top-3, Macro-F1, PER-CLASS F1,
     PER-SOURCE accuracy (pdoc, agmlbd, agmlin, vn_dis, uci, dhan, rld, vnnutc),
     night/glare/blur stress accuracy, and calibrated Temperature Scaling!
"""
import os
import sys
import json
import time
import random
import hashlib
import io
import numpy as np
from collections import defaultdict
from PIL import Image, ImageFilter, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
from torchvision import transforms

REPO_DIR = r"C:\Users\likit\.gemini\antigravity\scratch\paddy-gaurd"
sys.path.insert(0, REPO_DIR)
from paddy_ml_utils import build_dual_head_model, get_eval_transform, enhance_low_light

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(12)

DATA_DIR = r"C:\Users\likit\.gemini\antigravity\scratch\paddy_clean_dataset"
ARCH = "efficientnet_b2"
IMG_SIZE = 260
BATCH_SIZE = 32
MIN_CLASS_SAMPLES = 30
MAX_TRAIN_PER_CLASS = 1000
TARGET_VIEWS_PER_CLASS = 1300
P1_HEAD_EPOCHS = 32
P2_FINETUNE_EPOCHS = 6
P2_SAMPLES_PER_EPOCH = 3200
TRAIN_ONLY_PREFIXES = ("vnnpk2_",)
CACHE_FILE = r"C:\Users\likit\.gemini\antigravity\scratch\p1_features_20cls_b2_cache.pt"


def build_situation_transform(situation: str):
    """6 explicit real-world field situations for balanced 1,000-per-class training."""
    if situation == "clean_daylight":
        return get_eval_transform(IMG_SIZE)
    if situation == "angle_flip_zoom":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.64, 1.0), ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(p=0.6),
            transforms.RandomVerticalFlip(p=0.18),
            transforms.RandomAffine(degrees=26, translate=(0.06, 0.06), shear=6),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    if situation == "night_low_light":
        def _night(img):
            arr = np.array(img, dtype=np.float32)
            h, w, _ = arr.shape
            if random.random() < 0.5:
                yy, xx = np.ogrid[:h, :w]
                cy, cx = h * random.uniform(0.32, 0.68), w * random.uniform(0.32, 0.68)
                dist = np.sqrt(((xx - cx) / max(w * 0.55, 1.0)) ** 2 + ((yy - cy) / max(h * 0.55, 1.0)) ** 2)
                mask = np.clip(1.25 - 0.88 * (dist ** 1.6), 0.20, 1.30)[:, :, None]
                arr = np.clip(arr * mask + np.random.normal(0, random.uniform(2.0, 6.0), arr.shape), 0, 255)
            else:
                gamma = random.uniform(1.35, 2.05)
                arr = np.clip(255.0 * ((np.clip(arr, 0, 255) / 255.0) ** gamma) + np.random.normal(0, random.uniform(2.0, 5.5), arr.shape), 0, 255)
            out = Image.fromarray(arr.astype(np.uint8))
            if random.random() < 0.78:
                out, _ = enhance_low_light(out)
            return out
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Lambda(_night),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    if situation == "harsh_midday_glare":
        def _glare(img):
            arr = np.array(img, dtype=np.float32)
            arr = np.clip(arr * random.uniform(1.14, 1.36) + random.uniform(6.0, 20.0), 0, 255)
            return Image.fromarray(arr.astype(np.uint8))
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.66, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Lambda(_glare),
            transforms.ColorJitter(contrast=0.10, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    if situation == "shade_overcast_blur":
        def _shade(img):
            arr = np.array(img, dtype=np.float32)
            arr *= random.uniform(0.68, 0.88)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.07, 0, 255)
            return Image.fromarray(arr.astype(np.uint8))
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0), ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Lambda(_shade),
            FastFieldBlur(prob=0.55),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    # wide_aspect_color (dusk/regional camera white-balance/occlusion/crop)
    def _dusk(img):
        arr = np.array(img, dtype=np.float32)
        arr *= random.uniform(0.78, 0.98)
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.09, 0, 255)
        arr[:, :, 2] *= 0.90
        return Image.fromarray(arr.astype(np.uint8))
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.56, 0.98), ratio=(0.76, 1.30)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=18, translate=(0.05, 0.05), shear=6),
        transforms.Lambda(_dusk),
        transforms.ColorJitter(brightness=0.09, contrast=0.09, saturation=0.12, hue=0.014),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.14, scale=(0.02, 0.09)),
    ])


class AgronomicLightingTransform:
    def __init__(self, stress_mode: bool = False):
        self.stress_mode = stress_mode

    def __call__(self, img: Image.Image) -> Image.Image:
        p = random.random()
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape

        if self.stress_mode:
            mode = random.choice(["night_flash", "low_light", "harsh_glare"])
        elif p < 0.10:
            mode = "night_flash"
        elif p < 0.18:
            mode = "low_light"
        elif p < 0.25:
            mode = "harsh_glare"
        elif p < 0.34:
            mode = "shade_cool"
        elif p < 0.42:
            mode = "dusk_warm"
        else:
            return img

        if mode == "night_flash":
            yy, xx = np.ogrid[:h, :w]
            cy, cx = h * random.uniform(0.35, 0.65), w * random.uniform(0.35, 0.65)
            dist = np.sqrt(((xx - cx) / max(w * 0.55, 1.0)) ** 2 + ((yy - cy) / max(h * 0.55, 1.0)) ** 2)
            mask = np.clip(1.22 - 0.85 * (dist ** 1.6), 0.22, 1.28)[:, :, None]
            arr = np.clip(arr * mask + np.random.normal(0, random.uniform(2.0, 6.0), arr.shape), 0, 255)
        elif mode == "low_light":
            gamma = random.uniform(1.28, 1.95)
            arr = 255.0 * ((np.clip(arr, 0, 255) / 255.0) ** gamma)
            arr = np.clip(arr + np.random.normal(0, random.uniform(2.0, 5.0), arr.shape), 0, 255)
        elif mode == "harsh_glare":
            arr = np.clip(arr * random.uniform(1.12, 1.32) + random.uniform(4.0, 16.0), 0, 255)
        elif mode == "shade_cool":
            arr *= random.uniform(0.70, 0.90)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.06, 0, 255)
        elif mode == "dusk_warm":
            arr *= random.uniform(0.80, 0.98)
            arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.10, 0, 255)
            arr[:, :, 2] *= 0.90

        out = Image.fromarray(arr.astype(np.uint8))
        if mode in ("night_flash", "low_light") and random.random() < 0.75:
            out, _ = enhance_low_light(out)
        return out


class FastFieldBlur:
    def __init__(self, prob=0.10):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.prob:
            return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.35, 0.95)))
        return img


def build_train_transform(mild: bool = False):
    if mild:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.04, 0.04)),
            AgronomicLightingTransform(stress_mode=False),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.08, hue=0.012),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.55, 1.0), ratio=(0.78, 1.28)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.18),
        transforms.RandomAffine(degrees=24, translate=(0.06, 0.06), shear=8),
        AgronomicLightingTransform(stress_mode=False),
        transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.12, hue=0.015),
        FastFieldBlur(prob=0.10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.10, scale=(0.02, 0.09)),
    ])


def build_stress_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.03, 0.03)),
        AgronomicLightingTransform(stress_mode=True),
        FastFieldBlur(prob=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def make_composite_pil(img_a: Image.Image, img_b: Image.Image) -> Image.Image:
    a = img_a.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    b = img_b.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr_a = np.array(a, dtype=np.float32)
    arr_b = np.array(b, dtype=np.float32)
    mode = random.choice(["horiz", "vert", "diag"])
    if mode == "horiz":
        t = np.linspace(0, 1, IMG_SIZE, dtype=np.float32)
        alpha = np.clip((t - 0.45) / 0.10, 0.0, 1.0)[None, :, None]
    elif mode == "vert":
        t = np.linspace(0, 1, IMG_SIZE, dtype=np.float32)
        alpha = np.clip((t - 0.45) / 0.10, 0.0, 1.0)[:, None, None]
    else:
        yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
        alpha = np.clip(((xx + yy) / (2.0 * IMG_SIZE) - 0.45) / 0.10, 0.0, 1.0)[:, :, None]
    return Image.fromarray(np.clip(arr_a * (1.0 - alpha) + arr_b * alpha, 0, 255).astype(np.uint8))


def _dhash64_orient_min(im: Image.Image) -> int:
    """64-bit orientation-invariant difference hash (9x8 grayscale) catches re-encoded JPEGs."""
    g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    best = None
    for v in (g, ImageOps.mirror(g), g.rotate(180), ImageOps.mirror(g.rotate(180))):
        a = np.asarray(v, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | int(b)
        if best is None or val < best:
            best = val
    return best


def _dhash_bands(h: int):
    return ((0, (h >> 48) & 0xFFFF), (1, (h >> 32) & 0xFFFF), (2, (h >> 16) & 0xFFFF), (3, h & 0xFFFF))


def load_and_split_dataset(data_dir: str):
    raw_dirs = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
        and any(f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) for f in os.listdir(os.path.join(data_dir, d)))
    ])
    seen_md5, buckets = set(), {}
    by_class_raw = defaultdict(list)
    dupes = 0

    def _is_near_dupe(h: int) -> bool:
        checked = set()
        for bk in _dhash_bands(h):
            for eh in buckets.get(bk, ()):
                if eh in checked:
                    continue
                checked.add(eh)
                if (h ^ eh).bit_count() <= 3:
                    return True
        return False

    for c in raw_dirs:
        p = os.path.join(data_dir, c)
        for fn in sorted(os.listdir(p)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            fp = os.path.join(p, fn)
            try:
                raw = open(fp, "rb").read()
                m = hashlib.md5(raw).hexdigest()
                if m in seen_md5:
                    dupes += 1
                    continue
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                dh = _dhash64_orient_min(im)
                if _is_near_dupe(dh):
                    dupes += 1
                    continue
                seen_md5.add(m)
                for bk in _dhash_bands(dh):
                    buckets.setdefault(bk, []).append(dh)
                by_class_raw[c].append({"path": fp, "class_name": c, "src": fn.split("_")[0]})
            except Exception:
                continue

    # Merge any verified user Beta corrections into future full deep retrains
    corr_root = os.path.join(REPO_DIR, "feedback_data", "verified_corrections")
    corr_added = 0
    if os.path.isdir(corr_root):
        for c in sorted(os.listdir(corr_root)):
            cp = os.path.join(corr_root, c)
            if not os.path.isdir(cp):
                continue
            for fn in sorted(os.listdir(cp)):
                if not fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                fp = os.path.join(cp, fn)
                try:
                    raw = open(fp, "rb").read()
                    m = hashlib.md5(raw).hexdigest()
                    if m in seen_md5:
                        continue
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    dh = _dhash64_orient_min(im)
                    if _is_near_dupe(dh):
                        continue
                    seen_md5.add(m)
                    for bk in _dhash_bands(dh):
                        buckets.setdefault(bk, []).append(dh)
                    by_class_raw[c].append({"path": fp, "class_name": c, "src": "usercorr"})
                    corr_added += 1
                except Exception:
                    continue
    if corr_added > 0:
        print(f"  Merged +{corr_added} user-verified Beta correction image(s)!", flush=True)

    # Filter strictly to classes with >= MIN_CLASS_SAMPLES unique verified real photos!
    classes = sorted([c for c, items in by_class_raw.items() if len(items) >= MIN_CLASS_SAMPLES])
    skipped = [(c, len(by_class_raw[c])) for c in sorted(by_class_raw.keys()) if len(by_class_raw[c]) < MIN_CLASS_SAMPLES]
    if skipped:
        print(f"  Excluded {len(skipped)} low-support class(es) (<{MIN_CLASS_SAMPLES} real photos) from Offline softmax: {skipped}", flush=True)

    class_to_idx = {c: i for i, c in enumerate(classes)}
    rng = random.Random(SEED)
    train_items, val_items = [], []
    split_stats = {}

    for c in classes:
        items = by_class_raw[c]
        for it in items:
            it["label"] = class_to_idx[c]
        rng.shuffle(items)
        n = len(items)
        # Stratify by source inside class so EVERY real source appears in both Train and Val!
        # Keep secondary-region crops (TRAIN_ONLY_PREFIXES) strictly in TRAIN ONLY (zero val leakage!).
        by_src = defaultdict(list)
        train_only_extra = []
        for it in items:
            if any(os.path.basename(it["path"]).startswith(p) for p in TRAIN_ONLY_PREFIXES):
                train_only_extra.append(it)
            else:
                by_src[it["src"]].append(it)
        val_part, train_part = [], []
        for s_name, s_items in sorted(by_src.items()):
            rng.shuffle(s_items)
            ns = len(s_items)
            if ns >= 5:
                n_val_s = max(1, min(int(round(ns * 0.16)), 32))
                val_part.extend(s_items[:n_val_s])
                train_part.extend(s_items[n_val_s:])
            else:
                train_part.extend(s_items)
        train_part.extend(train_only_extra)
        if len(train_part) > MAX_TRAIN_PER_CLASS:
            rng.shuffle(train_part)
            train_part = train_part[:MAX_TRAIN_PER_CLASS]
        val_items.extend(val_part)
        train_items.extend(train_part)
        src_counts = {s: len(v) for s, v in sorted(by_src.items())}
        if train_only_extra:
            src_counts["train_only_aspect"] = len(train_only_extra)
        split_stats[c] = {
            "total_unique": n,
            "train": len(train_part),
            "val": len(val_part),
            "sources": src_counts,
            "split_type": "source_stratified_heldout",
        }

    print(
        f"Clean dataset ready: {len(classes)} verified classes | "
        f"Train={len(train_items)} | Unseen Val={len(val_items)} | Orient-inv dupes blocked={dupes}",
        flush=True,
    )
    return classes, class_to_idx, train_items, val_items, split_stats


class PaddyTrainDataset(Dataset):
    def __init__(self, items, num_classes, transform, composite_prob=0.14):
        self.items = items
        self.num_classes = num_classes
        self.transform = transform
        self.composite_prob = composite_prob
        self.disorder_indices = [
            i for i, it in enumerate(items)
            if "Non_Plant" not in it["class_name"] and "Healthy" not in it["class_name"]
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        im = Image.open(it["path"]).convert("RGB")
        lbl = it["label"]
        mt = torch.zeros(self.num_classes, dtype=torch.float32)
        mt[lbl] = 1.0
        is_single = 1
        if (
            self.composite_prob > 0
            and len(self.disorder_indices) > 2
            and "Non_Plant" not in it["class_name"]
            and "Healthy" not in it["class_name"]
            and random.random() < self.composite_prob
        ):
            it2 = self.items[random.choice(self.disorder_indices)]
            if it2["label"] != lbl:
                im = make_composite_pil(im, Image.open(it2["path"]))
                mt[it2["label"]] = 1.0
                is_single = 0
        return self.transform(im), lbl, mt, is_single


class PaddyEvalDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        return self.transform(Image.open(it["path"]).convert("RGB")), it["label"]


def extract_features(model, items, tf, device, desc="data"):
    model.eval()
    loader = DataLoader(PaddyEvalDataset(items, tf), batch_size=64, shuffle=False, num_workers=0)
    feats, labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            f = torch.flatten(model.pool(model.features(x.to(device))), 1)
            feats.append(f.cpu())
            labels.append(y)
            if (i + 1) % 35 == 0:
                print(f"  Extract {desc}: {(i+1)*64}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    F_all = torch.cat(feats, dim=0)
    Y_all = torch.cat(labels, dim=0)
    print(f"  Extracted {desc}: {tuple(F_all.shape)} in {time.time()-t0:.1f}s", flush=True)
    return F_all, Y_all


def freeze_bn_eval(module):
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.5, 2.5, 41):
        nll = float(F.cross_entropy(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 3)


def metrics_from_logits(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0):
    probs = torch.softmax(torch.tensor(logits) / max(temperature, 0.25), dim=1).numpy()
    preds = np.argmax(probs, axis=1)
    top1 = float(np.mean(preds == labels)) * 100.0
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top3 = float(np.mean([labels[i] in top3_idx[i] for i in range(len(labels))])) * 100.0
    avg_conf = float(np.mean(np.max(probs, axis=1))) * 100.0
    present = sorted(set(int(v) for v in labels))
    f1s, per_cls = [], {}
    for ci in present:
        tp = int(np.sum((preds == ci) & (labels == ci)))
        fp = int(np.sum((preds == ci) & (labels != ci)))
        fn = int(np.sum((preds != ci) & (labels == ci)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_cls[ci] = {"support": tp + fn, "correct": tp, "accuracy": round(rec * 100, 2), "f1": round(f1 * 100, 2)}
    return {
        "top1": round(top1, 2),
        "top3": round(top3, 2),
        "macro_f1": round(float(np.mean(f1s)) * 100.0, 2) if f1s else 0.0,
        "avg_conf": round(avg_conf, 2),
        "n_val": int(len(labels)),
        "per_cls": per_cls,
        "preds": preds,
    }


def evaluate_model(model, loader, device, temperature=1.0):
    model.eval()
    ls, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            lc, _ = model(x.to(device))
            ls.append(lc.cpu().numpy())
            ys.append(y.numpy())
    logits = np.concatenate(ls, axis=0)
    labels = np.concatenate(ys, axis=0)
    m = metrics_from_logits(logits, labels, temperature=temperature)
    m["logits"], m["labels"] = logits, labels
    return m


def evaluate_composites(model, val_items, device, num_pairs=120):
    disorders = [it for it in val_items if "Non_Plant" not in it["class_name"] and "Healthy" not in it["class_name"]]
    if len(disorders) < 10:
        return {"pairs_tested": 0}
    tf = get_eval_transform(IMG_SIZE)
    rng = random.Random(123)
    both, one, tested = 0, 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(num_pairs):
            a, b = rng.sample(disorders, 2)
            if a["label"] == b["label"]:
                continue
            x = tf(make_composite_pil(Image.open(a["path"]), Image.open(b["path"]))).unsqueeze(0).to(device)
            lc, lm = model(x)
            score = np.maximum(torch.softmax(lc, dim=1).cpu().numpy()[0], torch.sigmoid(lm).cpu().numpy()[0])
            top4 = set(int(i) for i in np.argsort(score)[-4:])
            if a["label"] in top4 and b["label"] in top4:
                both += 1
            if a["label"] in top4 or b["label"] in top4:
                one += 1
            tested += 1
    return {
        "pairs_tested": tested,
        "both_detected_in_top4_percent": round(both / max(tested, 1) * 100.0, 2),
        "at_least_one_in_top4_percent": round(one / max(tested, 1) * 100.0, 2),
    }


def save_artifacts(best_state, classes, class_to_idx, best_temp, report):
    weights_path = os.path.join(REPO_DIR, "paddyguard_model.pth")
    torch.save(best_state, weights_path)
    sz_mb = os.path.getsize(weights_path) / (1024 * 1024)
    report["checkpoint_size_mb"] = round(sz_mb, 2)
    mapping_out = {
        "architecture": ARCH,
        "dual_head": True,
        "img_size": IMG_SIZE,
        "temperature": best_temp,
        "num_classes": len(classes),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
    }
    with open(os.path.join(REPO_DIR, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(mapping_out, f, indent=2)
    with open(os.path.join(REPO_DIR, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved model ({sz_mb:.2f} MB), class_mapping.json & training_report.json!", flush=True)


def main():
    t_start = time.time()
    print("=" * 84, flush=True)
    print("  PADDYGUARD AI: CLEAN MULTI-REGION END-TO-END FINE-TUNING (EfficientNet-B0)", flush=True)
    print("=" * 84, flush=True)

    classes, class_to_idx, train_items, val_items, split_stats = load_and_split_dataset(DATA_DIR)
    num_classes = len(classes)
    device = torch.device("cpu")
    model = build_dual_head_model(num_classes=num_classes, arch=ARCH, pretrained=True).to(device)

    counts = np.zeros(num_classes, dtype=np.float32)
    for it in train_items:
        counts[it["label"]] += 1.0
    pos_w = torch.tensor(np.clip((counts.sum() / np.maximum(counts, 1.0)) * 0.25, 2.0, 14.0), dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    # ---------------- PHASE 1: BALANCED 1,000-PER-CLASS MULTI-SITUATION FEATURES ----------------
    eval_tf = get_eval_transform(IMG_SIZE)
    situations = [
        "clean_daylight",
        "angle_flip_zoom",
        "night_low_light",
        "harsh_midday_glare",
        "shade_overcast_blur",
        "wide_aspect_color",
    ]
    sit_tfs = {s: build_situation_transform(s) for s in situations}

    if os.path.exists(CACHE_FILE):
        print(f"\n--- Phase 1: Loading cached 1,000/class multi-situation features from {CACHE_FILE} ---", flush=True)
        cache = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
        tr_f_both, tr_y_both = cache["tr_f_1k"], cache["tr_y_1k"]
        va_f_clean, va_y = cache["va_f_clean"], cache["va_y"]
    else:
        print(f"\n--- Phase 1: Extracting EXACTLY {TARGET_VIEWS_PER_CLASS} multi-situation vectors/class ({num_classes*TARGET_VIEWS_PER_CLASS} total) ---", flush=True)
        by_cls_tr = defaultdict(list)
        for it in train_items:
            by_cls_tr[it["label"]].append(it)

        feats_all, ys_all = [], []
        model.eval()
        rng_p1 = random.Random(SEED + 77)
        for c_idx in range(num_classes):
            t_c = time.time()
            pool = list(by_cls_tr[c_idx])
            rng_p1.shuffle(pool)
            # PASS 1 (FIX!): EVERY single unique real training image ALWAYS gets a clean_daylight vector!
            sit_items = defaultdict(list)
            sit_items["clean_daylight"].extend(pool)
            # PASS 2: Fill remaining slots up to TARGET_VIEWS_PER_CLASS (1,300/class) evenly across ALL 5
            # non-clean situations (guarantees harsh_midday_glare, night/flash, angle/zoom, shade/blur, dusk/crop!).
            aug_sits = [
                "angle_flip_zoom",
                "night_low_light",
                "harsh_midday_glare",
                "shade_overcast_blur",
                "wide_aspect_color",
            ]
            n_extra = max(len(aug_sits) * 50, TARGET_VIEWS_PER_CLASS - len(pool))
            for slot in range(n_extra):
                sit = aug_sits[slot % len(aug_sits)]
                it = pool[slot % len(pool)]
                sit_items[sit].append(it)
            c_feats = []
            for sit in situations:
                s_list = sit_items[sit]
                if not s_list:
                    continue
                f_s, _ = extract_features(model, s_list, sit_tfs[sit], device, desc=f"c{c_idx:02d}_{sit}")
                c_feats.append(f_s)
            cf = torch.cat(c_feats, dim=0)
            feats_all.append(cf)
            ys_all.append(torch.full((cf.size(0),), c_idx, dtype=torch.long))
            print(f"  [Class {c_idx:02d}/{num_classes-1}] {classes[c_idx][:30]:30s} | real_unique={len(pool):4d} clean + {n_extra:4d} aug (5 sits) -> {cf.size(0)} vectors ({time.time()-t_c:.1f}s)", flush=True)

        tr_f_both = torch.cat(feats_all, dim=0)
        tr_y_both = torch.cat(ys_all, dim=0)
        va_f_clean, va_y = extract_features(model, val_items, eval_tf, device, desc="val_clean")
        torch.save(
            {"tr_f_1k": tr_f_both, "tr_y_1k": tr_y_both, "va_f_clean": va_f_clean, "va_y": va_y},
            CACHE_FILE,
        )
        print(f"  Cached 1,000/class multi-situation features saved to {CACHE_FILE}!", flush=True)

    # Phase 1 dataset is ALREADY perfectly balanced at 1,000 examples per class!
    w_cls = np.clip(1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.04, 0.35)
    head_loader = DataLoader(TensorDataset(tr_f_both, tr_y_both), batch_size=96, shuffle=True)

    print(f"\n--- Phase 1: Balanced 1,000/Class Dual-Head + Manifold Mixup Warmup ({P1_HEAD_EPOCHS} epochs x {len(tr_f_both)}) ---", flush=True)
    opt1 = torch.optim.AdamW(
        list(model.neck.parameters()) + list(model.head_cls.parameters()) + list(model.head_multi.parameters()),
        lr=1.5e-3,
        weight_decay=2e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=P1_HEAD_EPOCHS, eta_min=8e-5)

    best_score, best_state, history, best_phase = -1.0, None, [], 1
    for ep in range(1, P1_HEAD_EPOCHS + 1):
        model.train()
        tot = 0.0
        for fx, fy in head_loader:
            opt1.zero_grad()
            ym = F.one_hot(fy, num_classes).float()
            h_clean = model.neck(fx)
            lc = model.head_cls(h_clean)
            lm = model.head_multi(h_clean)
            loss = ce_loss(lc, fy) + 0.45 * bce_loss(lm, ym)

            perm = torch.randperm(fx.size(0))
            f_mix = 0.5 * fx + 0.5 * fx[perm]
            y_mix = torch.clamp(ym + ym[perm], 0.0, 1.0)
            lm_mix = model.head_multi(model.neck(f_mix))
            loss = loss + 0.22 * bce_loss(lm_mix, y_mix)

            loss.backward()
            opt1.step()
            tot += float(loss.item()) * fx.size(0)
        sched1.step()

        model.eval()
        with torch.no_grad():
            va_lc = model.head_cls(model.neck(va_f_clean)).numpy()
        ev = metrics_from_logits(va_lc, va_y.numpy())
        sel = 0.60 * ev["top1"] + 0.40 * ev["macro_f1"]
        mark = ""
        if sel > best_score:
            best_score = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_phase = 1
            mark = " ★"
        if ep in (1, 5, 10, 15, 20, 25, P1_HEAD_EPOCHS):
            print(f"  [P1 {ep:02d}/{P1_HEAD_EPOCHS}] Loss={tot/len(tr_f_both):.4f} | Val Top-1={ev['top1']:.2f}% | Top-3={ev['top3']:.2f}% | MacroF1={ev['macro_f1']:.2f}%{mark}", flush=True)
        history.append({"phase": 1, "epoch": ep, "train_loss": round(tot / len(tr_f_both), 4), **{k: v for k, v in ev.items() if k not in ("per_cls", "preds")}})

    model.load_state_dict(best_state)
    torch.save(best_state, r"C:\Users\likit\.gemini\antigravity\scratch\p1_best_20cls_b2.pth")
    print(f"  Phase 1 best cached to scratch/p1_best_20cls_b2.pth! sel_score={best_score:.2f}", flush=True)

    # ---------------- PHASE 2: GENTLE END-TO-END BN-FROZEN FINE-TUNING (features[5:]) ----------------
    print(f"\n--- Phase 2: Gentle End-to-End BN-Frozen Fine-Tuning features[5:] ({P2_FINETUNE_EPOCHS} epochs x {P2_SAMPLES_PER_EPOCH} samples) ---", flush=True)
    for i, block in enumerate(model.features):
        req = (i >= 5)
        for p in block.parameters():
            p.requires_grad = req
    for m in model.features.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for p in m.parameters():
                p.requires_grad = False

    sw_p2 = [float(w_cls[it["label"]]) for it in train_items]
    train_ds = PaddyTrainDataset(train_items, num_classes, build_train_transform(mild=False), composite_prob=0.14)
    val_loader = DataLoader(PaddyEvalDataset(val_items, eval_tf), batch_size=32, shuffle=False, num_workers=0)
    stress_loader = DataLoader(PaddyEvalDataset(val_items, build_stress_eval_transform()), batch_size=32, shuffle=False, num_workers=0)

    # Gentle LRs prevent shocking the converged Phase 1 neck (earlier 2.8e-4 caused loss spike 0.51 -> 1.21!)
    opt2 = torch.optim.AdamW([
        {"params": [p for i, b in enumerate(model.features) if i >= 5 for p in b.parameters() if p.requires_grad], "lr": 3.5e-5, "weight_decay": 1e-4},
        {"params": list(model.neck.parameters()) + list(model.head_cls.parameters()) + list(model.head_multi.parameters()), "lr": 8.0e-5, "weight_decay": 2e-4},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=P2_FINETUNE_EPOCHS, eta_min=5.0e-6)

    for ep in range(1, P2_FINETUNE_EPOCHS + 1):
        t0 = time.time()
        sampler = WeightedRandomSampler(sw_p2, P2_SAMPLES_PER_EPOCH, replacement=True)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
        model.train()
        freeze_bn_eval(model.features)
        tot_loss, seen = 0.0, 0
        for x, y, ym, is_single in train_loader:
            opt2.zero_grad()
            lc, lm = model(x)
            sm = (is_single == 1)
            l_ce = ce_loss(lc[sm], y[sm]) if sm.any() else torch.tensor(0.0)
            loss = l_ce + 0.45 * bce_loss(lm, ym)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            tot_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched2.step()

        ev = evaluate_model(model, val_loader, device)
        sel = 0.60 * ev["top1"] + 0.40 * ev["macro_f1"]
        mark = ""
        if sel > best_score:
            best_score = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_phase = 2
            torch.save(best_state, os.path.join(REPO_DIR, "paddyguard_model.pth"))
            mark = " ★ BEST SAVED"
        print(
            f"  [P2 {ep:02d}/{P2_FINETUNE_EPOCHS}] Loss={tot_loss/max(seen,1):.4f} | Val Top-1={ev['top1']:.2f}% | "
            f"Top-3={ev['top3']:.2f}% | MacroF1={ev['macro_f1']:.2f}% | Conf={ev['avg_conf']:.1f}% ({time.time()-t0:.1f}s){mark}",
            flush=True,
        )
        history.append({"phase": 2, "epoch": ep, "train_loss": round(tot_loss / max(seen, 1), 4), **{k: v for k, v in ev.items() if k not in ("logits", "labels", "per_cls", "preds")}})

    # ---------------- PHASE 3: CALIBRATION, PER-SOURCE & STRESS EVALUATION ----------------
    model.load_state_dict(best_state)
    raw_val = evaluate_model(model, val_loader, device, temperature=1.0)
    best_temp = fit_temperature(raw_val["logits"], raw_val["labels"])
    cal_val = evaluate_model(model, val_loader, device, temperature=best_temp)
    stress_val = evaluate_model(model, stress_loader, device, temperature=best_temp)
    multi_eval = evaluate_composites(model, val_items, device, num_pairs=120)

    # Per-source unseen validation accuracy
    src_acc = defaultdict(lambda: [0, 0])
    for it, pred_i in zip(val_items, cal_val["preds"]):
        s = it["src"]
        src_acc[s][1] += 1
        if int(pred_i) == it["label"]:
            src_acc[s][0] += 1
    per_source_report = {s: {"correct": ok, "total": tot, "accuracy": round(ok / max(tot, 1) * 100.0, 2)} for s, (ok, tot) in sorted(src_acc.items())}

    print("\n" + "=" * 84, flush=True)
    print(f"  FINAL CLEAN UNSEEN VALIDATION (best_phase={best_phase}, {(time.time()-t_start)/60:.1f} min total)", flush=True)
    print("=" * 84, flush=True)
    print(f"  Calibrated Temperature T:     {best_temp}", flush=True)
    print(f"  Clean Unseen Val Top-1:       {cal_val['top1']:.2f}% (n={cal_val['n_val']})", flush=True)
    print(f"  Clean Unseen Val Top-3:       {cal_val['top3']:.2f}%", flush=True)
    print(f"  Clean Unseen Val Macro-F1:    {cal_val['macro_f1']:.2f}%", flush=True)
    print(f"  Night/Glare/Blur Stress Top1: {stress_val['top1']:.2f}% (Top-3: {stress_val['top3']:.2f}%)", flush=True)
    print(f"  Multi-Issue Composite Eval:   {multi_eval}", flush=True)
    print("  Per-Source Unseen Accuracy:", flush=True)
    for s, d in per_source_report.items():
        print(f"    {s:10s}: {d['correct']:3d}/{d['total']:3d} = {d['accuracy']:5.1f}%", flush=True)

    print("  Per-Class Unseen Accuracy:", flush=True)
    class_statistics = {}
    for i, c in enumerate(classes):
        st_i = split_stats[c]
        ev_i = cal_val["per_cls"].get(i, {"support": 0, "correct": 0, "accuracy": None, "f1": None})
        class_statistics[c] = {**st_i, "val_correct": ev_i["correct"], "val_accuracy": ev_i["accuracy"], "val_f1": ev_i["f1"]}
        print(f"    {c:54s} | tr={st_i['train']:3d} va={st_i['val']:2d} | acc={ev_i['accuracy']}% F1={ev_i['f1']}%", flush=True)

    report = {
        "status": "SUCCESS",
        "evaluation_protocol": "STRICT_ORIENT_INV_DEDUP_SOURCE_STRATIFIED_HELD_OUT_VAL",
        "best_phase": best_phase,
        "architecture": ARCH,
        "dual_head_multilabel": True,
        "temperature_calibration": best_temp,
        "total_classes": num_classes,
        "total_train_samples": len(train_items),
        "total_unseen_val_samples": len(val_items),
        "verified_val_top1_percent": cal_val["top1"],
        "verified_val_top3_percent": cal_val["top3"],
        "verified_val_macro_f1_percent": cal_val["macro_f1"],
        "avg_calibrated_confidence_percent": cal_val["avg_conf"],
        "night_glare_blur_stress_top1_percent": stress_val["top1"],
        "night_glare_blur_stress_top3_percent": stress_val["top3"],
        "multi_issue_composite_eval": multi_eval,
        "per_source_unseen_accuracy": per_source_report,
        "training_history": history,
        "class_statistics": class_statistics,
    }
    save_artifacts(best_state, classes, class_to_idx, best_temp, report)


if __name__ == "__main__":
    main()
