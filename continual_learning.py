"""
PaddyGuard AI - Safe Online Continual Learning Adapter
======================================================
Takes user-verified corrections (only AFTER strict canonical validation!) and safely
updates a lightweight continual head adapter (`feedback_data/continual_adapter.pth`, ~220 KB)
without destroying or overwriting the verified base `paddyguard_model.pth` checkpoint!

Key safety protections:
1. L2 Anchor Regularization toward base head weights -> prevents catastrophic forgetting
   across the other 53 classes.
2. Replay Buffer (`feedback_data/correction_replay.pt`) -> replays accumulated verified
   user-correction embeddings (original + flip + lighting-enhanced = 3 views each).
3. Non-destructive adapter -> base checkpoint stays untouched; 1-click Rollback available.
4. Full verified image capture (`feedback_data/verified_corrections/<class_folder>/`) ->
   automatically picked up by `train_deep_multilabel_paddy.py` on future full deep retrains!
"""
import os
import io
import json
import hashlib
from datetime import datetime, timezone
from PIL import Image, ImageOps

from paddy_ml_utils import enhance_low_light, get_eval_transform

MAX_REPLAY_ENTRIES = 450


def get_feedback_dir(base_dir: str = None) -> str:
    root = base_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(root, "feedback_data")


def get_adapter_path(base_dir: str = None) -> str:
    return os.path.join(get_feedback_dir(base_dir), "continual_adapter.pth")


def get_replay_path(base_dir: str = None) -> str:
    return os.path.join(get_feedback_dir(base_dir), "correction_replay.pt")


def get_history_path(base_dir: str = None) -> str:
    return os.path.join(get_feedback_dir(base_dir), "continual_history.jsonl")


def get_adapter_status(base_dir: str = None) -> dict:
    """Returns count & last update info for the continual learning adapter."""
    ap = get_adapter_path(base_dir)
    if not os.path.exists(ap):
        return {"active": False, "samples_trained": 0, "updates": 0, "last_updated": None}
    try:
        import torch
        ckpt = torch.load(ap, map_location="cpu", weights_only=False)
        return {
            "active": True,
            "samples_trained": int(ckpt.get("samples_trained", 0)),
            "updates": int(ckpt.get("updates", 0)),
            "last_updated": ckpt.get("last_updated"),
        }
    except Exception:
        return {"active": False, "samples_trained": 0, "updates": 0, "last_updated": None}


def apply_continual_adapter(model, num_classes: int, base_dir: str = None) -> dict:
    """Applies continual head adapter weights onto a loaded dual-head model if compatible."""
    ap = get_adapter_path(base_dir)
    if not os.path.exists(ap):
        return {"active": False, "samples_trained": 0}
    try:
        import torch
        ckpt = torch.load(ap, map_location="cpu", weights_only=False)
        if int(ckpt.get("num_classes", -1)) != int(num_classes):
            return {"active": False, "samples_trained": 0}
        if not hasattr(model, "head_cls") or not hasattr(model, "head_multi"):
            return {"active": False, "samples_trained": 0}
        model.head_cls.load_state_dict(ckpt["head_cls"])
        model.head_multi.load_state_dict(ckpt["head_multi"])
        return {
            "active": True,
            "samples_trained": int(ckpt.get("samples_trained", 0)),
            "updates": int(ckpt.get("updates", 0)),
            "last_updated": ckpt.get("last_updated"),
        }
    except Exception:
        return {"active": False, "samples_trained": 0}


def rollback_continual_adapter(base_dir: str = None) -> bool:
    """Removes the continual adapter & replay buffer, cleanly reverting to the base model."""
    removed = False
    for p in (get_adapter_path(base_dir), get_replay_path(base_dir)):
        try:
            if os.path.exists(p):
                os.remove(p)
                removed = True
        except Exception:
            pass
    return removed


def _resolve_folder_for_key(d_key: str, kb: dict, classes: list) -> tuple[str | None, int | None]:
    folder = kb.get(d_key, {}).get("folder")
    if d_key == "healthy":
        folder = "00_Healthy_Paddy"
    elif d_key == "invalid_specimen":
        folder = "99_Invalid_Non_Plant"
    if folder and folder in classes:
        return folder, classes.index(folder)
    for i, cname in enumerate(classes):
        if d_key in cname.lower():
            return cname, i
    return None, None


def save_verified_image_and_train(
    image_bytes: bytes,
    true_keys: list[str],
    raw_user_text: str,
    kb: dict,
    base_dir: str = None,
    meta_extra: dict = None,
) -> dict:
    """
    1. Saves the user-corrected image into `feedback_data/verified_corrections/<class_folder>/`
    2. Extracts 3-view EfficientNet-B0 embeddings (original, mirror, lighting-enhanced)
    3. Appends to replay buffer (`correction_replay.pt`)
    4. Safely fine-tunes ONLY `head_cls` & `head_multi` with L2 anchor regularization toward
       the frozen base checkpoint (`paddyguard_model.pth`) to prevent catastrophic forgetting!
    5. Saves updated `continual_adapter.pth` (~220 KB) & returns before/after confidence report.
    """
    root = base_dir or os.path.dirname(os.path.abspath(__file__))
    fdir = get_feedback_dir(root)
    os.makedirs(fdir, exist_ok=True)

    # Load model metadata + base weights
    mapping_path = os.path.join(root, "class_mapping.json")
    weights_path = os.path.join(root, "paddyguard_model.pth")
    if not os.path.exists(mapping_path) or not os.path.exists(weights_path):
        return {"trained": False, "reason": "Base model weights or class_mapping.json not found."}

    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if min(pil_img.size) < 32:
            return {"trained": False, "reason": "Image is too small or corrupted for training."}
    except Exception:
        return {"trained": False, "reason": "Could not decode scanned image bytes."}

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    classes = mapping["classes"]
    arch = mapping.get("architecture", "efficientnet_b0")
    is_dual = bool(mapping.get("dual_head", False))
    img_size = int(mapping.get("img_size", 224))
    temperature = float(mapping.get("temperature", 1.0))
    num_classes = len(classes)

    if not is_dual:
        return {"trained": False, "reason": "Continual dual-head adapter requires the EfficientNet-B0 dual-head model."}

    # Resolve validated class keys -> class indices & folder names
    target_indices = []
    saved_paths = []
    img_hash = hashlib.md5(image_bytes).hexdigest()[:12]
    for dk in true_keys:
        folder, idx = _resolve_folder_for_key(dk, kb, classes)
        save_folder = folder or (kb.get(dk, {}) or {}).get("folder")
        if save_folder:
            cls_dir = os.path.join(fdir, "verified_corrections", save_folder)
            try:
                os.makedirs(cls_dir, exist_ok=True)
                im_save = pil_img.copy()
                if max(im_save.size) > 640:
                    im_save.thumbnail((640, 640), Image.Resampling.LANCZOS)
                out_fp = os.path.join(cls_dir, f"usercorr_{img_hash}.jpg")
                if not os.path.exists(out_fp):
                    im_save.save(out_fp, "JPEG", quality=92)
                saved_paths.append(out_fp)
            except Exception:
                pass
        if idx is not None and idx not in target_indices:
            target_indices.append(idx)

    if not target_indices:
        return {
            "trained": False,
            "saved_for_future_retrain": bool(saved_paths),
            "saved_paths": saved_paths,
            "reason": (
                "Verified image saved for future full model retraining! "
                "This rare disorder is currently handled by Online Gemini Mode until enough real field photos are collected for Offline Mode."
            ),
        }

    # Perform fast safe continual head adaptation with L2 anchor regularization
    try:
        import torch
        import torch.nn.functional as F
        from paddy_ml_utils import build_dual_head_model

        torch.set_num_threads(min(4, os.cpu_count() or 2))

        base_model = build_dual_head_model(num_classes, arch=arch, pretrained=False)
        base_model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        base_model.eval()

        # Freeze snapshot of base head parameters for L2 anchor regularization
        base_cls_params = {k: v.detach().clone() for k, v in base_model.head_cls.named_parameters()}
        base_mul_params = {k: v.detach().clone() for k, v in base_model.head_multi.named_parameters()}

        # Apply existing adapter before measuring "before" probability (if present)
        prev_status = apply_continual_adapter(base_model, num_classes, base_dir=root)

        # Extract 3-view neck embeddings (original, mirror, low-light enhanced)
        tf = get_eval_transform(img_size)
        enh_img, lighting = enhance_low_light(pil_img)
        views = [pil_img, ImageOps.mirror(pil_img), enh_img]
        batch = torch.stack([tf(v) for v in views])
        with torch.no_grad():
            feats = torch.flatten(base_model.pool(base_model.features(batch)), 1)
            emb = base_model.neck(feats)  # (3, 512)
            before_lc = base_model.head_cls(emb[0:1])
            before_lm = base_model.head_multi(emb[0:1])
            before_cls_p = torch.softmax(before_lc / max(temperature, 0.25), dim=1)[0]
            before_mul_p = torch.sigmoid(before_lm)[0]
            primary_idx = target_indices[0]
            before_prob = round(float(max(before_cls_p[primary_idx], before_mul_p[primary_idx])) * 100.0, 2)

        # Load & append to replay buffer
        rp = get_replay_path(root)
        replay = []
        if os.path.exists(rp):
            try:
                replay = torch.load(rp, map_location="cpu", weights_only=False)
            except Exception:
                replay = []

        multi_vec = torch.zeros(num_classes, dtype=torch.float32)
        for ti in target_indices:
            multi_vec[ti] = 1.0

        # Avoid duplicate exact hash replay bloat
        existing_hashes = {r.get("hash") for r in replay if isinstance(r, dict)}
        if img_hash not in existing_hashes:
            for vi in range(emb.size(0)):
                replay.append({
                    "hash": img_hash,
                    "view": vi,
                    "emb": emb[vi].detach().cpu().clone(),
                    "primary_idx": primary_idx,
                    "is_single": (len(target_indices) == 1),
                    "multi_target": multi_vec.clone(),
                })
        if len(replay) > MAX_REPLAY_ENTRIES:
            replay = replay[-MAX_REPLAY_ENTRIES:]

        # Build replay tensors
        R_emb = torch.stack([r["emb"] for r in replay])
        R_lbl = torch.tensor([r["primary_idx"] for r in replay], dtype=torch.long)
        R_mul = torch.stack([r["multi_target"] for r in replay])
        R_sng = torch.tensor([1 if r["is_single"] else 0 for r in replay], dtype=torch.long)

        # Fine-tune ONLY head_cls & head_multi with gentle LR + L2 anchor to base weights
        base_model.head_cls.train()
        base_model.head_multi.train()
        opt = torch.optim.AdamW(
            list(base_model.head_cls.parameters()) + list(base_model.head_multi.parameters()),
            lr=1.5e-3,
            weight_decay=1e-3,
        )
        anchor_lambda = 0.06  # Strong anchor keeps the other 53 classes undisturbed!

        for _ in range(14):
            opt.zero_grad()
            lc = base_model.head_cls(R_emb)
            lm = base_model.head_multi(R_emb)
            s_mask = (R_sng == 1)
            l_ce = F.cross_entropy(lc[s_mask], R_lbl[s_mask], label_smoothing=0.04) if s_mask.any() else torch.tensor(0.0)
            l_bce = F.binary_cross_entropy_with_logits(lm, R_mul)
            # L2 Anchor Regularization toward base verified weights
            l_anchor = torch.tensor(0.0)
            for k, p in base_model.head_cls.named_parameters():
                l_anchor = l_anchor + torch.sum((p - base_cls_params[k]) ** 2)
            for k, p in base_model.head_multi.named_parameters():
                l_anchor = l_anchor + torch.sum((p - base_mul_params[k]) ** 2)
            loss = l_ce + 0.85 * l_bce + anchor_lambda * l_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(base_model.head_cls.parameters()) + list(base_model.head_multi.parameters()),
                max_norm=2.0,
            )
            opt.step()

        # Measure "after" probability on original view
        base_model.eval()
        with torch.no_grad():
            after_lc = base_model.head_cls(emb[0:1])
            after_lm = base_model.head_multi(emb[0:1])
            after_cls_p = torch.softmax(after_lc / max(temperature, 0.25), dim=1)[0]
            after_mul_p = torch.sigmoid(after_lm)[0]
            after_prob = round(float(max(after_cls_p[primary_idx], after_mul_p[primary_idx])) * 100.0, 2)

        unique_samples = len({r.get("hash") for r in replay})
        updates_count = int(prev_status.get("updates", 0)) + 1
        now_iso = datetime.now(timezone.utc).isoformat()

        # Save lightweight continual adapter + replay buffer
        torch.save(replay, rp)
        torch.save({
            "num_classes": num_classes,
            "architecture": arch,
            "head_cls": {k: v.detach().cpu().clone() for k, v in base_model.head_cls.state_dict().items()},
            "head_multi": {k: v.detach().cpu().clone() for k, v in base_model.head_multi.state_dict().items()},
            "samples_trained": unique_samples,
            "updates": updates_count,
            "last_updated": now_iso,
        }, get_adapter_path(root))

        # Audit log entry
        audit = {
            "timestamp": now_iso,
            "raw_user_text": raw_user_text,
            "true_keys": true_keys,
            "target_folders": [classes[i] for i in target_indices],
            "image_hash": img_hash,
            "lighting_detected": lighting,
            "before_prob_percent": before_prob,
            "after_prob_percent": after_prob,
            "unique_corrections_in_adapter": unique_samples,
            "updates_total": updates_count,
            "saved_files": [os.path.relpath(sp, root) for sp in saved_paths],
            **(meta_extra or {}),
        }
        with open(get_history_path(root), "a", encoding="utf-8") as hf:
            hf.write(json.dumps(audit, ensure_ascii=False) + "\n")

        return {
            "trained": True,
            "before_prob": before_prob,
            "after_prob": after_prob,
            "samples_trained": unique_samples,
            "updates": updates_count,
            "target_keys": true_keys,
            "saved_files": saved_paths,
        }
    except Exception as e:
        return {"trained": False, "reason": f"Adapter training error: {str(e)[:120]}"}
