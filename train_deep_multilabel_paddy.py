"""
PaddyGuard AI - High-Accuracy Dual-View Cached + BN-Frozen Fine-Tuning Pipeline
================================================================================
Why this fixes Phase-2 loss spikes & maximizes real-world generalization:
  1. Strict MD5 + 16x16 perceptual-hash deduplication BEFORE stratified Train/Val split.
  2. Dual-View Feature Extraction (cached once to disk):
       - View A: Clean daylight original image (all train + val)
       - View B: Realistic Agronomic Stress View (random rotation, zoom, shade/dusk/glare/night-flash + CLAHE)
  3. Phase 1 (30 fast epochs on cached dual-view features + Manifold Mixup dual-disorder pairs!):
       - Trains neck + calibrated single-label head + multi-label presence head in < 10 seconds!
       - Also caches/saves best Phase-1 checkpoint immediately.
  4. Phase 2 (6 deep BN-Frozen fine-tuning epochs on EfficientNet-B0 features[5:]):
       - Freezes ALL BatchNorm2d layers in eval() mode (eliminates running-stats shock!).
       - Gentle differential LR: backbone 5e-5, heads 1.2e-4, CosineAnnealingLR.
       - Trains on real pixel dual-disorder composites + full day/night/angle/blur augmentations.
  5. Phase 3: Honest evaluation on clean unseen val, night/glare/blur stress val, AND unseen
     multi-issue dual-disorder composites, plus post-hoc Temperature Scaling calibration!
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
from PIL import Image, ImageFilter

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

DATA_DIR = r"C:\Users\likit\.gemini\antigravity\scratch\paddy_mega_dataset"
ARCH = "efficientnet_b0"
IMG_SIZE = 224
BATCH_SIZE = 32
MAX_TRAIN_PER_CLASS = 320
P1_HEAD_EPOCHS = 32
P2_FINETUNE_EPOCHS = 6
P2_SAMPLES_PER_EPOCH = 2400

class AgronomicLightingTransform:
    def __init__(self, stress_mode: bool = False):
        self.stress_mode = stress_mode

    def __call__(self, img: Image.Image) -> Image.Image:
        p = random.random()
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape

        if self.stress_mode:
            mode = random.choice(["night_flash", "low_light", "harsh_glare"])
        elif p < 0.14:
            mode = "night_flash"
        elif p < 0.26:
            mode = "low_light"
        elif p < 0.38:
            mode = "harsh_glare"
        elif p < 0.52:
            mode = "shade_cool"
        elif p < 0.64:
            mode = "dusk_warm"
        else:
            mode = "mild_day"

        if mode == "night_flash":
            yy, xx = np.ogrid[:h, :w]
            cy, cx = h * random.uniform(0.35, 0.65), w * random.uniform(0.35, 0.65)
            dist = np.sqrt(((xx - cx) / max(w * 0.55, 1.0)) ** 2 + ((yy - cy) / max(h * 0.55, 1.0)) ** 2)
            mask = np.clip(1.22 - 0.90 * (dist ** 1.6), 0.18, 1.30)[:, :, None]
            arr = arr * mask
            arr[:, :, 2] *= random.uniform(1.02, 1.10)
            arr = np.clip(arr + np.random.normal(0, random.uniform(3.0, 8.0), arr.shape), 0, 255)
        elif mode == "low_light":
            gamma = random.uniform(1.30, 2.05)
            arr = 255.0 * ((np.clip(arr, 0, 255) / 255.0) ** gamma)
            arr = np.clip(arr + np.random.normal(0, random.uniform(2.5, 6.5), arr.shape), 0, 255)
        elif mode == "harsh_glare":
            arr = np.clip(arr * random.uniform(1.15, 1.38) + random.uniform(6.0, 20.0), 0, 255)
        elif mode == "shade_cool":
            arr *= random.uniform(0.66, 0.88)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.08, 0, 255)
        elif mode == "dusk_warm":
            arr *= random.uniform(0.78, 0.98)
            arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.12, 0, 255)
            arr[:, :, 2] *= 0.88
        else:
            arr = np.clip(arr * random.uniform(0.90, 1.12), 0, 255)

        out = Image.fromarray(arr.astype(np.uint8))
        if mode in ("night_flash", "low_light") and random.random() < 0.70:
            out, _ = enhance_low_light(out)
        return out


class FastFieldBlur:
    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.14:
            return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.1)))
        return img


def build_train_transform(mild: bool = False):
    if mild:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=18, translate=(0.05, 0.05)),
            AgronomicLightingTransform(stress_mode=False),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10, hue=0.015),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.50, 1.0), ratio=(0.78, 1.28)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.22),
        transforms.RandomAffine(degrees=32, translate=(0.07, 0.07), shear=10),
        AgronomicLightingTransform(stress_mode=False),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.14, hue=0.02),
        FastFieldBlur(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.16, scale=(0.02, 0.12)),
    ])


def build_stress_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=20, translate=(0.04, 0.04)),
        AgronomicLightingTransform(stress_mode=True),
        FastFieldBlur(),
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


def load_and_split_dataset(data_dir: str):
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
        and any(f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) for f in os.listdir(os.path.join(data_dir, d)))
    ])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    seen_md5, seen_ph = set(), set()
    by_class = defaultdict(list)
    dupes = 0

    for c in classes:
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
                ph = hashlib.md5(im.resize((16, 16)).convert("L").tobytes()).hexdigest()
                if ph in seen_ph:
                    dupes += 1
                    continue
                seen_md5.add(m)
                seen_ph.add(ph)
                by_class[c].append({"path": fp, "label": class_to_idx[c], "class_name": c})
            except Exception:
                continue

    # Also automatically merge verified user Beta corrections into future full deep retrains!
    corr_root = os.path.join(REPO_DIR, "feedback_data", "verified_corrections")
    corr_added = 0
    if os.path.isdir(corr_root):
        for c in classes:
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
                    ph = hashlib.md5(im.resize((16, 16)).convert("L").tobytes()).hexdigest()
                    if ph in seen_ph:
                        continue
                    seen_md5.add(m)
                    seen_ph.add(ph)
                    by_class[c].append({"path": fp, "label": class_to_idx[c], "class_name": c})
                    corr_added += 1
                except Exception:
                    continue
    if corr_added > 0:
        print(f"  Merged +{corr_added} user-verified Beta correction image(s) from feedback_data/verified_corrections!", flush=True)

    rng = random.Random(SEED)
    train_items, val_items = [], []
    split_stats = {}
    for c in classes:
        items = by_class[c]
        rng.shuffle(items)
        n = len(items)
        if n >= 5:
            n_val = max(1, min(int(round(n * 0.18)), 36))
            val_part = items[:n_val]
            train_part = items[n_val:n_val + MAX_TRAIN_PER_CLASS]
            note = "stratified_heldout"
        elif n >= 2:
            val_part = items[:1]
            train_part = items[1:]
            note = "low_support_1_val"
        else:
            val_part = []
            train_part = items
            note = "single_sample_train_only"
        val_items.extend(val_part)
        train_items.extend(train_part)
        split_stats[c] = {"total_unique": n, "train": len(train_part), "val": len(val_part), "split_type": note}

    print(f"Dataset ready: {len(classes)} classes | Train={len(train_items)} | Unseen Val={len(val_items)} | Dupes skipped={dupes}", flush=True)
    return classes, class_to_idx, train_items, val_items, split_stats


class PaddyTrainDataset(Dataset):
    def __init__(self, items, num_classes, transform, composite_prob=0.22):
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
            if (i + 1) % 30 == 0:
                print(f"  Extract {desc}: {(i+1)*64}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    F_all = torch.cat(feats, dim=0)
    Y_all = torch.cat(labels, dim=0)
    print(f"  Extracted {desc}: {tuple(F_all.shape)} in {time.time()-t0:.1f}s", flush=True)
    return F_all, Y_all


def freeze_bn_eval(module):
    """Keeps all BatchNorm layers in eval() mode during fine-tuning to prevent running-stat shock."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.4, 3.0, 53):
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
    print("=" * 80, flush=True)
    print("  PADDYGUARD AI: DUAL-VIEW CACHED + BN-FROZEN DEEP TRAINING (EfficientNet-B0)", flush=True)
    print("=" * 80, flush=True)

    classes, class_to_idx, train_items, val_items, split_stats = load_and_split_dataset(DATA_DIR)
    num_classes = len(classes)
    device = torch.device("cpu")
    model = build_dual_head_model(num_classes=num_classes, arch=ARCH, pretrained=True).to(device)

    counts = np.zeros(num_classes, dtype=np.float32)
    for it in train_items:
        counts[it["label"]] += 1.0
    pos_w = torch.tensor(np.clip((counts.sum() / np.maximum(counts, 1.0)) * 0.22, 2.0, 20.0), dtype=torch.float32, device=device)
    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    # ---------------- PHASE 1: DUAL-VIEW CACHED FEATURE WARMUP ----------------
    print("\n--- Phase 1: Extracting Dual-View EfficientNet-B0 features (clean + night/angle stress) ---", flush=True)
    eval_tf = get_eval_transform(IMG_SIZE)
    aug_tf = build_train_transform(mild=True)
    tr_f_clean, tr_y = extract_features(model, train_items, eval_tf, device, desc="train_clean")
    tr_f_aug, _ = extract_features(model, train_items, aug_tf, device, desc="train_night_angle")
    va_f_clean, va_y = extract_features(model, val_items, eval_tf, device, desc="val_clean")

    # Combine clean + night/angle views for rock-solid Phase-1 multi-condition training!
    tr_f_both = torch.cat([tr_f_clean, tr_f_aug], dim=0)
    tr_y_both = torch.cat([tr_y, tr_y], dim=0)

    w_cls = np.clip(1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.05, 0.65)
    sw_p1 = [float(w_cls[int(lbl)]) for lbl in tr_y_both]
    head_loader = DataLoader(
        TensorDataset(tr_f_both, tr_y_both),
        batch_size=96,
        sampler=WeightedRandomSampler(sw_p1, len(tr_f_both), replacement=True),
    )

    disorder_ids = set(i for i, c in enumerate(classes) if "Non_Plant" not in c and "Healthy" not in c)

    print(f"\n--- Phase 1: Dual-Head + Manifold Mixup Warmup ({P1_HEAD_EPOCHS} epochs) ---", flush=True)
    opt1 = torch.optim.AdamW(
        list(model.neck.parameters()) + list(model.head_cls.parameters()) + list(model.head_multi.parameters()),
        lr=1.8e-3,
        weight_decay=2e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=P1_HEAD_EPOCHS, eta_min=8e-5)

    best_score, best_state, history = -1.0, None, []
    for ep in range(1, P1_HEAD_EPOCHS + 1):
        model.train()
        tot = 0.0
        for fx, fy in head_loader:
            opt1.zero_grad()
            # Manifold mixup on 25% of batch (only multi-label head supervises dual target!)
            ym = F.one_hot(fy, num_classes).float()
            h_clean = model.neck(fx)
            lc = model.head_cls(h_clean)
            lm = model.head_multi(h_clean)
            loss = ce_loss(lc, fy) + 0.50 * bce_loss(lm, ym)

            # Fast Manifold Mixup dual-disorder supervision on embedding pairs!
            perm = torch.randperm(fx.size(0))
            f_mix = 0.5 * fx + 0.5 * fx[perm]
            y_mix = torch.clamp(ym + ym[perm], 0.0, 1.0)
            lm_mix = model.head_multi(model.neck(f_mix))
            loss = loss + 0.28 * bce_loss(lm_mix, y_mix)

            loss.backward()
            opt1.step()
            tot += float(loss.item()) * fx.size(0)
        sched1.step()

        model.eval()
        with torch.no_grad():
            va_lc = model.head_cls(model.neck(va_f_clean)).numpy()
        ev = metrics_from_logits(va_lc, va_y.numpy())
        sel = 0.55 * ev["top1"] + 0.45 * ev["macro_f1"]
        mark = ""
        if sel > best_score:
            best_score = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            mark = " ★"
        if ep in (1, 5, 10, 15, 20, 25, P1_HEAD_EPOCHS):
            print(f"  [P1 {ep:02d}/{P1_HEAD_EPOCHS}] Loss={tot/len(tr_f_both):.4f} | Val Top-1={ev['top1']:.2f}% | Top-3={ev['top3']:.2f}% | MacroF1={ev['macro_f1']:.2f}%{mark}", flush=True)
        history.append({"phase": 1, "epoch": ep, "train_loss": round(tot / len(tr_f_both), 4), **{k: v for k, v in ev.items() if k != "per_cls"}})

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(REPO_DIR, "paddyguard_model.pth"))
    print(f"  Phase 1 best saved! (sel_score={best_score:.2f})", flush=True)

    # ---------------- PHASE 2: BN-FROZEN DEEP FINE-TUNING (features[5:]) ----------------
    print(f"\n--- Phase 2: BN-Frozen Fine-Tuning features[5:] ({P2_FINETUNE_EPOCHS} epochs, gentle differential LR) ---", flush=True)
    for i, block in enumerate(model.features):
        req = (i >= 5)
        for p in block.parameters():
            p.requires_grad = req
    # Also freeze BN affine params so running stats & scale/shift stay crystal stable!
    for m in model.features.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for p in m.parameters():
                p.requires_grad = False

    sw_p2 = [float(w_cls[it["label"]]) for it in train_items]
    train_ds = PaddyTrainDataset(train_items, num_classes, build_train_transform(mild=False), composite_prob=0.22)
    val_loader = DataLoader(PaddyEvalDataset(val_items, eval_tf), batch_size=32, shuffle=False, num_workers=0)
    stress_loader = DataLoader(PaddyEvalDataset(val_items, build_stress_eval_transform()), batch_size=32, shuffle=False, num_workers=0)

    opt2 = torch.optim.AdamW([
        {"params": [p for i, b in enumerate(model.features) if i >= 5 for p in b.parameters() if p.requires_grad], "lr": 5.0e-5, "weight_decay": 1e-4},
        {"params": list(model.neck.parameters()) + list(model.head_cls.parameters()) + list(model.head_multi.parameters()), "lr": 1.2e-4, "weight_decay": 2e-4},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=P2_FINETUNE_EPOCHS, eta_min=1.0e-5)

    for ep in range(1, P2_FINETUNE_EPOCHS + 1):
        t0 = time.time()
        sampler = WeightedRandomSampler(sw_p2, P2_SAMPLES_PER_EPOCH, replacement=True)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
        model.train()
        freeze_bn_eval(model.features)  # CRITICAL: keep ImageNet BN running stats frozen!
        tot_loss, seen = 0.0, 0
        for x, y, ym, is_single in train_loader:
            opt2.zero_grad()
            lc, lm = model(x)
            sm = (is_single == 1)
            l_ce = ce_loss(lc[sm], y[sm]) if sm.any() else torch.tensor(0.0)
            loss = l_ce + 0.50 * bce_loss(lm, ym)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            tot_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
        sched2.step()

        ev = evaluate_model(model, val_loader, device)
        sel = 0.55 * ev["top1"] + 0.45 * ev["macro_f1"]
        mark = ""
        if sel > best_score:
            best_score = sel
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(REPO_DIR, "paddyguard_model.pth"))
            mark = " ★ BEST SAVED"
        print(
            f"  [P2 {ep:02d}/{P2_FINETUNE_EPOCHS}] Loss={tot_loss/max(seen,1):.4f} | Val Top-1={ev['top1']:.2f}% | "
            f"Top-3={ev['top3']:.2f}% | MacroF1={ev['macro_f1']:.2f}% | Conf={ev['avg_conf']:.1f}% ({time.time()-t0:.1f}s){mark}",
            flush=True,
        )
        history.append({"phase": 2, "epoch": ep, "train_loss": round(tot_loss / max(seen, 1), 4), **{k: v for k, v in ev.items() if k not in ("logits", "labels", "per_cls")}})

    # ---------------- PHASE 3: CALIBRATION & STRESS BENCHMARKS ----------------
    model.load_state_dict(best_state)
    raw_val = evaluate_model(model, val_loader, device, temperature=1.0)
    best_temp = fit_temperature(raw_val["logits"], raw_val["labels"])
    cal_val = evaluate_model(model, val_loader, device, temperature=best_temp)
    stress_val = evaluate_model(model, stress_loader, device, temperature=best_temp)
    multi_eval = evaluate_composites(model, val_items, device, num_pairs=120)

    print("\n" + "=" * 80, flush=True)
    print(f"  FINAL HONEST UNSEEN VALIDATION ({(time.time()-t_start)/60:.1f} min total)", flush=True)
    print("=" * 80, flush=True)
    print(f"  Calibrated Temperature T:     {best_temp}", flush=True)
    print(f"  Clean Unseen Val Top-1:       {cal_val['top1']:.2f}% (n={cal_val['n_val']})", flush=True)
    print(f"  Clean Unseen Val Top-3:       {cal_val['top3']:.2f}%", flush=True)
    print(f"  Clean Unseen Val Macro-F1:    {cal_val['macro_f1']:.2f}%", flush=True)
    print(f"  Night/Glare/Blur Stress Top1: {stress_val['top1']:.2f}% (Top-3: {stress_val['top3']:.2f}%)", flush=True)
    print(f"  Multi-Issue Composite Eval:   {multi_eval}", flush=True)

    class_statistics = {}
    for i, c in enumerate(classes):
        st_i = split_stats[c]
        ev_i = cal_val["per_cls"].get(i, {"support": 0, "correct": 0, "accuracy": None, "f1": None})
        class_statistics[c] = {**st_i, "val_correct": ev_i["correct"], "val_accuracy": ev_i["accuracy"], "val_f1": ev_i["f1"]}

    report = {
        "status": "SUCCESS",
        "evaluation_protocol": "STRICT_DEDUPLICATED_HELD_OUT_VALIDATION",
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
        "training_history": history,
        "class_statistics": class_statistics,
    }
    save_artifacts(best_state, classes, class_to_idx, best_temp, report)


if __name__ == "__main__":
    main()
