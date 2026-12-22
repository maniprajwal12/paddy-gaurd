"""
PaddyGuard AI - Trilingual Beta Testing Feedback Popup + Autocorrect + Safe Continual Learning
================================================================================================
When a user scans a crop and says the result is WRONG (100% sure):
  1. A clear text input bar pops up in the selected language (Telugu, Kannada, or English)
     asking them to type the TRUE infection / nutrient deficiency name.
  2. Automatically validates & auto-corrects typos (EN / TE / KN / scientific names / aliases).
  3. STRICTLY REJECTS unknown / fake / non-paddy names — never saves or trains on garbage!
  4. For valid 54-class labels, saves the verified image and runs safe continual head-adapter
     training (`continual_learning.py`) with L2 anchor regularization (zero catastrophic forgetting!),
     clears model cache immediately so the very next scan uses the improved model!
"""
import os
import json
import hashlib
from datetime import datetime, timezone
import streamlit as st

from label_validator import validate_and_autocorrect_input
from continual_learning import (
    get_feedback_dir,
    get_adapter_status,
    rollback_continual_adapter,
    save_verified_image_and_train,
)

FEEDBACK_TEXTS = {
    "en": {
        "beta_badge": "🧪 Beta Testing Feedback",
        "popup_title": "Verify This Result (Beta)",
        "popup_body": (
            "PaddyGuard AI is in its **Beta testing stage**. "
            "Is the displayed infection / deficiency result correct?"
        ),
        "detected_label": "Displayed result",
        "btn_correct": "✅ Yes, Result is Correct",
        "btn_wrong": "❌ No, 100% Sure It's Wrong",
        "btn_skip": "⏭️ Not Sure / Skip",
        "wrong_header": "Enter the CORRECT paddy infection or nutrient deficiency name:",
        "text_input_label": "Correct Infection / Deficiency Name (auto-correct enabled)",
        "text_input_placeholder": "e.g. Rice Blast, Brown Spot, Zinc Deficiency, BLB, Khaira, Tungro, Salinity, Healthy...",
        "text_input_help": "Supports English, Telugu, Kannada, scientific names, typos, and multiple comma-separated issues (e.g. 'rice blst, nitrogen def').",
        "btn_check_train": "🔎 Verify, Auto-Correct & Train Model",
        "autocorrect_banner": "✨ Auto-corrected from your input:",
        "exact_banner": "✅ Verified paddy condition:",
        "btn_confirm_train": "🧠 Confirm & Train Model with This Image",
        "btn_retype": "✏️ Edit Name",
        "reject_title": "🚫 Not Accepted — No Known Paddy Infection / Deficiency Found",
        "reject_body": "We could not match **{raw}** to any known paddy infection, pest, or nutrient deficiency. Invalid or unknown names are **NOT saved** and **NOT used to train the model**.",
        "suggest_label": "Did you mean one of these valid names? (Tap to select)",
        "outside_title": "ℹ️ Valid Paddy Pest/Issue — Outside 54-Class Offline Model",
        "outside_body": "**{raw}** is a real paddy issue, but it is not yet in our 54-class offline model. We logged it as a note for future expansion and did NOT train it into the wrong class.",
        "dropdown_expander": "📋 Or select from all 54 verified names",
        "dropdown_label": "Choose true condition(s)",
        "dropdown_use_btn": "Use Selected & Train Model",
        "stage_label": "Growth Stage (optional)",
        "light_label": "Lighting / Time (optional)",
        "region_label": "District / State (optional)",
        "notes_label": "Notes (optional)",
        "training_spinner": "Safely updating continual AI adapter with this verified image...",
        "trained_ok": "🧠 **Model Updated Safely!** Confidence on **{label}** for this image moved from **{before}% → {after}%** *(Continual adapter #{updates}, {samples} verified correction(s) — base checkpoint preserved!)*",
        "train_fallback": "✅ Verified correction saved to `feedback_data/verified_corrections/` for future full retraining. ({reason})",
        "thanks_correct": "🙏 Thank you! Confirmed diagnosis logged for Beta accuracy tracking.",
        "reopen_btn": "🧪 Confirm / Report Result (Beta)",
        "already_submitted": "✅ Feedback recorded for this scan — thank you for improving PaddyGuard AI!",
        "empty_warn": "Please type an infection or deficiency name first.",
        "stages": ["Not sure", "Seedling / Nursery", "Tillering", "Panicle Initiation / Booting", "Flowering", "Grain Filling / Maturity"],
        "lights": ["Daylight (Sunny)", "Cloudy / Shade", "Evening / Dusk", "Night (Camera Flash)", "Low Light (No Flash)"],
        "opt_healthy": "Healthy Paddy Crop (No issue)",
        "opt_non_plant": "Not a Paddy Crop / Invalid Object",
    },
    "te": {
        "beta_badge": "🧪 బీటా పరీక్ష దశ (Beta Testing)",
        "popup_title": "ఈ ఫలితం సరైనదా? (బీటా)",
        "popup_body": (
            "ప్యాడీగార్డ్ AI ప్రస్తుతం **పరీక్ష దశ (Beta)** లో ఉంది. "
            "చూపిన తెగులు / పోషక లోపం ఫలితం సరైనదేనా?"
        ),
        "detected_label": "చూపిన ఫలితం",
        "btn_correct": "✅ అవును, సరైనదే",
        "btn_wrong": "❌ కాదు, 100% తప్పే",
        "btn_skip": "⏭️ తెలియదు / దాటవేయండి",
        "wrong_header": "సరైన వరి తెగులు లేదా పోషక లోపం పేరును నమోదు చేయండి:",
        "text_input_label": "సరైన తెగులు / లోపం పేరు (ఆటో-కరెక్ట్ ఉంది)",
        "text_input_placeholder": "ఉదా: Rice Blast, అగ్గి తెగులు, Zinc Deficiency, Khaira, BLB, Tungro, నత్రజని లోపం...",
        "text_input_help": "తెలుగు, ఇంగ్లీష్, కన్నడ లేదా చిన్న అక్షర దోషాలతో కూడా రాయవచ్చు (ఒకటి కంటే ఎక్కువ ఉంటే కామాతో వేరు చేయండి).",
        "btn_check_train": "🔎 తనిఖీ చేసి, సరిదిద్ది మోడల్‌కు నేర్పండి",
        "autocorrect_banner": "✨ మీరు రాసిన పేరు ఆటో-కరెక్ట్ చేయబడింది:",
        "exact_banner": "✅ గుర్తించబడిన వరి సమస్య:",
        "btn_confirm_train": "🧠 నిర్ధారించి ఈ చిత్రంతో మోడల్‌కు శిక్షణ ఇవ్వండి",
        "btn_retype": "✏️ పేరును మార్చండి",
        "reject_title": "🚫 ఆమోదించబడలేదు — తెలియని తెగులు / లోపం పేరు",
        "reject_body": "**{raw}** అనే పేరుతో ఏ వరి తెగులు లేదా పోషక లోపం కనుగొనబడలేదు. తప్పుడు లేదా తెలియని పేర్లు **తీసుకోబడవు** మరియు మోడల్‌కు శిక్షణ ఇవ్వబడదు.",
        "suggest_label": "మీ ఉద్దేశ్యం వీటిలో ఏదైనా? (ఎంచుకోవడానికి నొక్కండి)",
        "outside_title": "ℹ️ నిజమైన వరి సమస్య — కానీ ప్రస్తుత 54-తరగతుల ఆఫ్‌లైన్ మోడల్‌లో ఇంకా లేదు",
        "outside_body": "**{raw}** భవిష్యత్ విస్తరణ కోసం నోట్ చేయబడింది, తప్పుడు తరగతిలో శిక్షణ ఇవ్వబడలేదు.",
        "dropdown_expander": "📋 లేదా జాబితా నుండి ఎంచుకోండి (54 పేర్లు)",
        "dropdown_label": "సరైన తెగులు / లోపం ఎంచుకోండి",
        "dropdown_use_btn": "ఎంచుకున్న దానితో మోడల్‌కు శిక్షణ ఇవ్వండి",
        "stage_label": "పంట దశ (ఐచ్ఛికం)",
        "light_label": "వెలుతురు / సమయం (ఐచ్ఛికం)",
        "region_label": "జిల్లా / రాష్ట్రం (ఐచ్ఛికం)",
        "notes_label": "అదనపు వివరాలు (ఐచ్ఛికం)",
        "training_spinner": "ఈ సరైన చిత్రంతో మోడల్‌ను సురక్షితంగా అప్‌డేట్ చేస్తోంది...",
        "trained_ok": "🧠 **మోడల్ అప్‌డేట్ అయింది!** **{label}** పై ఈ చిత్రం విశ్వాసం **{before}% → {after}%** కి పెరిగింది *(అడాప్టర్ #{updates}, {samples} నిర్ధారిత చిత్రాలు)*",
        "train_fallback": "✅ తదుపరి పూర్తి శిక్షణ కోసం ఈ చిత్రం సేవ్ చేయబడింది. ({reason})",
        "thanks_correct": "🙏 ధన్యవాదాలు! మీ నిర్ధారణ నమోదు చేయబడింది.",
        "reopen_btn": "🧪 ఫలితం సరైనదా? (బీటా ఫీడ్‌బ్యాక్)",
        "already_submitted": "✅ ఈ స్కాన్‌కు మీ ఫీడ్‌బ్యాక్ మరియు శిక్షణ పూర్తయింది — ధన్యవాదాలు!",
        "empty_warn": "దయచేసి ముందుగా తెగులు లేదా పోషక లోపం పేరు రాయండి.",
        "stages": ["తెలియదు", "నారుమడి దశ", "పిలకల దశ", "పొట్ట / కంకి దశ", "పూత దశ", "గింజ పక్వ దశ"],
        "lights": ["పగలు / ఎండ", "మబ్బు / నీడ", "సాయంత్రం", "రాత్రి (ఫ్లాష్)", "తక్కువ వెలుతురు"],
        "opt_healthy": "ఆరోగ్యకరమైన వరి పైరు (తెగులు లేదు)",
        "opt_non_plant": "వరి ఆకు కాదు / ఇతర వస్తువు",
    },
    "kn": {
        "beta_badge": "🧪 ಬೀಟಾ ಪರೀಕ್ಷಾ ಹಂತ (Beta Testing)",
        "popup_title": "ಈ ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ? (ಬೀಟಾ)",
        "popup_body": (
            "ಪ್ಯಾಡಿಗಾರ್ಡ್ AI ಪ್ರಸ್ತುತ **ಪರೀಕ್ಷಾ ಹಂತದಲ್ಲಿ (Beta)** ಇದೆ. "
            "ತೋರಿಸಿದ ರೋಗ / ಪೋಷಕಾಂಶ ಕೊರತೆಯ ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ?"
        ),
        "detected_label": "ತೋರಿಸಿದ ಫಲಿತಾಂಶ",
        "btn_correct": "✅ ಹೌದು, ಸರಿಯಾಗಿದೆ",
        "btn_wrong": "❌ ಇಲ್ಲ, 100% ತಪ್ಪಾಗಿದೆ",
        "btn_skip": "⏭️ ಗೊತ್ತಿಲ್ಲ / ಬಿಟ್ಟುಬಿಡಿ",
        "wrong_header": "ಸರಿಯಾದ ಭತ್ತದ ರೋಗ ಅಥವಾ ಪೋಷಕಾಂಶ ಕೊರತೆಯ ಹೆಸರನ್ನು ಬರೆಯಿರಿ:",
        "text_input_label": "ಸರಿಯಾದ ರೋಗ / ಕೊರತೆಯ ಹೆಸರು (ಆಟೋ-ಕರೆಕ್ಟ್ ಇದೆ)",
        "text_input_placeholder": "ಉದಾ: Rice Blast, ಬೆಂಕಿ ರೋಗ, Zinc Deficiency, Khaira, BLB, Tungro, ಸಾರಜನಕ ಕೊರತೆ...",
        "text_input_help": "ಕನ್ನಡ, ಇಂಗ್ಲಿಷ್, ತೆಲುಗು ಅಥವಾ ಸಣ್ಣ ಕಾಗುಣಿತ ದೋಷಗಳೊಂದಿಗೆ ಬರೆಯಬಹುದು (ಹಲವು ಇದ್ದರೆ ಕಾಮಾದಿಂದ ಬೇರ್ಪಡಿಸಿ).",
        "btn_check_train": "🔎 ಪರಿಶೀಲಿಸಿ, ಸರಿಪಡಿಸಿ ಮತ್ತು ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಿ",
        "autocorrect_banner": "✨ ನೀವು ಬರೆದ ಹೆಸರು ಆಟೋ-ಕರೆಕ್ಟ್ ಆಗಿದೆ:",
        "exact_banner": "✅ ದೃಢೀಕರಿಸಿದ ಭತ್ತದ ಸಮಸ್ಯೆ:",
        "btn_confirm_train": "🧠 ಖಚಿತಪಡಿಸಿ ಈ ಚಿತ್ರದೊಂದಿಗೆ ತರಬೇತಿ ನೀಡಿ",
        "btn_retype": "✏️ ಹೆಸರನ್ನು ಬದಲಿಸಿ",
        "reject_title": "🚫 ಸ್ವೀಕರಿಸಲಾಗಿಲ್ಲ — ತಿಳಿಯದ ರೋಗ / ಕೊರತೆ ಹೆಸರು",
        "reject_body": "**{raw}** ಎಂಬ ಹೆಸರಿನ ಯಾವುದೇ ಭತ್ತದ ರೋಗ ಅಥವಾ ಪೋಷಕಾಂಶ ಕೊರತೆ ಕಂಡುಬಂದಿಲ್ಲ. ತಪ್ಪು ಅಥವಾ ತಿಳಿಯದ ಹೆಸರುಗಳನ್ನು **ಸ್ವೀಕರಿಸುವುದಿಲ್ಲ** ಮತ್ತು ತರಬೇತಿಗೆ ಬಳಸುವುದಿಲ್ಲ.",
        "suggest_label": "ನೀವು ಈ ಕೆಳಗಿನವುಗಳಲ್ಲಿ ಒಂದನ್ನು ಅರ್ಥೈಸಿದ್ದೀರಾ? (ಆರಿಸಿ)",
        "outside_title": "ℹ️ ನಿಜವಾದ ಭತ್ತದ ಸಮಸ್ಯೆ — ಆದರೆ 54-ವರ್ಗಗಳ ಆಫ್‌ಲೈನ್ ಮಾದರಿಯಲ್ಲಿ ಇನ್ನೂ ಇಲ್ಲ",
        "outside_body": "**{raw}** ಅನ್ನು ಮುಂದಿನ ವಿಸ್ತರಣೆಗಾಗಿ ದಾಖಲಿಸಲಾಗಿದೆ, ತಪ್ಪು ವರ್ಗದಲ್ಲಿ ತರಬೇತಿ ನೀಡಲಾಗಿಲ್ಲ.",
        "dropdown_expander": "📋 ಅಥವಾ ಪಟ್ಟಿಯಿಂದ ಆರಿಸಿ (54 ಹೆಸರುಗಳು)",
        "dropdown_label": "ಸರಿಯಾದ ರೋಗ / ಕೊರತೆ ಆರಿಸಿ",
        "dropdown_use_btn": "ಆರಿಸಿದ ಹೆಸರಿನೊಂದಿಗೆ ತರಬೇತಿ ನೀಡಿ",
        "stage_label": "ಬೆಳೆಯ ಹಂತ (ಐಚ್ಛಿಕ)",
        "light_label": "ಬೆಳಕು / ಸಮಯ (ಐಚ್ಛಿಕ)",
        "region_label": "ಜಿಲ್ಲೆ / ರಾಜ್ಯ (ಐಚ್ಛಿಕ)",
        "notes_label": "ಹೆಚ್ಚುವರಿ ಟಿಪ್ಪಣಿ (ಐಚ್ಛಿಕ)",
        "training_spinner": "ಈ ಸರಿಯಾದ ಚಿತ್ರದೊಂದಿಗೆ ಮಾದರಿಯನ್ನು ಸುರಕ್ಷಿತವಾಗಿ ನವೀಕರಿಸಲಾಗುತ್ತಿದೆ...",
        "trained_ok": "🧠 **ಮಾದರಿ ನವೀಕರಿಸಲಾಗಿದೆ!** **{label}** ಮೇಲಿನ ಈ ಚಿತ್ರದ ವಿಶ್ವಾಸ **{before}% → {after}%** ಆಗಿದೆ *(ಅಡಾಪ್ಟರ್ #{updates}, {samples} ಚಿತ್ರಗಳು)*",
        "train_fallback": "✅ ಮುಂದಿನ ಪೂರ್ಣ ತರಬೇತಿಗಾಗಿ ಚಿತ್ರವನ್ನು ಉಳಿಸಲಾಗಿದೆ. ({reason})",
        "thanks_correct": "🙏 ಧನ್ಯವಾದಗಳು! ನಿಮ್ಮ ದೃಢೀಕರಣವನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ.",
        "reopen_btn": "🧪 ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ? (ಬೀಟಾ ಪ್ರತಿಕ್ರಿಯೆ)",
        "already_submitted": "✅ ಈ ಸ್ಕ್ಯಾನ್‌ಗೆ ಪ್ರತಿಕ್ರಿಯೆ ಮತ್ತು ತರಬೇತಿ ಪೂರ್ಣವಾಗಿದೆ — ಧನ್ಯವಾದಗಳು!",
        "empty_warn": "ದಯವಿಟ್ಟು ಮೊದಲು ರೋಗ ಅಥವಾ ಕೊರತೆಯ ಹೆಸರನ್ನು ಬರೆಯಿರಿ.",
        "stages": ["ಗೊತ್ತಿಲ್ಲ", "ಸಸಿ ಮಡಿ", "ಕವಲು ಹಂತ", "ತೆನೆ ಮೂಡುವ ಹಂತ", "ಹೂವಿನ ಹಂತ", "ಕಾಳು ತುಂಬುವ ಹಂತ"],
        "lights": ["ಹಗಲು / ಬಿಸಿಲು", "ಮೋಡ / ನೆರಳು", "ಸಂಜೆ", "ರಾತ್ರಿ (ಫ್ಲ್ಯಾಶ್)", "ಕಡಿಮೆ ಬೆಳಕು"],
        "opt_healthy": "ಆರೋಗ್ಯಕರ ಭತ್ತದ ಬೆಳೆ (ರೋಗವಿಲ್ಲ)",
        "opt_non_plant": "ಭತ್ತದ ಎಲೆ ಅಲ್ಲ / ಇತರ ವಸ್ತು",
    },
}


def persist_feedback_record(record: dict) -> bool:
    if "beta_feedback_log" not in st.session_state:
        st.session_state["beta_feedback_log"] = []
    st.session_state["beta_feedback_log"].append(record)
    try:
        fdir = get_feedback_dir()
        os.makedirs(fdir, exist_ok=True)
        with open(os.path.join(fdir, "beta_feedback.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False


def build_label_options(kb: dict, cur_lang: str) -> tuple[list[str], dict[str, str]]:
    ft = FEEDBACK_TEXTS.get(cur_lang, FEEDBACK_TEXTS["en"])
    lang_field = "telugu" if cur_lang == "te" else ("kannada" if cur_lang == "kn" else "english")
    options = [ft["opt_healthy"], ft["opt_non_plant"]]
    label_to_key = {
        ft["opt_healthy"]: "healthy",
        ft["opt_non_plant"]: "invalid_specimen",
    }
    for k, v in kb.items():
        if k in ("invalid_specimen", "healthy", "uncertain"):
            continue
        disp = v.get(lang_field) or v.get("english") or k
        if cur_lang != "en" and v.get("english"):
            disp = f"{disp} — {v.get('english')}"
        options.append(disp)
        label_to_key[disp] = k
    return options, label_to_key


def _format_key_name(key: str, kb: dict, cur_lang: str) -> str:
    lang_field = "telugu" if cur_lang == "te" else ("kannada" if cur_lang == "kn" else "english")
    entry = kb.get(key, {})
    return entry.get(lang_field) or entry.get("english") or key


def _execute_verified_training(
    scan_id: str,
    result: dict,
    true_keys: list[str],
    raw_user_text: str,
    kb: dict,
    cur_lang: str,
    image_bytes: bytes | None,
    stage: str,
    light: str,
    region: str,
    notes: str,
    on_model_updated=None,
):
    ft = FEEDBACK_TEXTS.get(cur_lang, FEEDBACK_TEXTS["en"])
    train_summary = {"trained": False, "reason": "No image attached."}
    if image_bytes:
        with st.spinner(ft["training_spinner"]):
            train_summary = save_verified_image_and_train(
                image_bytes=image_bytes,
                true_keys=true_keys,
                raw_user_text=raw_user_text,
                kb=kb,
                meta_extra={
                    "scan_id": scan_id,
                    "predicted_key": result.get("disease_key", ""),
                    "growth_stage": stage,
                    "lighting_reported": light,
                    "region": region.strip(),
                    "notes": notes.strip(),
                    "language": cur_lang,
                },
            )
    if train_summary.get("trained") and on_model_updated:
        try:
            on_model_updated()
        except Exception:
            pass

    rec = {
        "scan_id": scan_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "language": cur_lang,
        "verdict": "wrong_100pct_sure_trained" if train_summary.get("trained") else "wrong_100pct_sure_logged",
        "predicted_key": result.get("disease_key", ""),
        "predicted_multi_keys": [m.get("disease_key") for m in result.get("multi_detections", [])],
        "raw_user_text": raw_user_text,
        "true_keys": true_keys,
        "growth_stage": stage,
        "lighting_reported": light,
        "lighting_detected": result.get("lighting_condition", ""),
        "region": region.strip(),
        "notes": notes.strip(),
        "confidence": result.get("confidence", 0),
        "engine": result.get("source", ""),
        "continual_trained": bool(train_summary.get("trained")),
        "before_prob": train_summary.get("before_prob"),
        "after_prob": train_summary.get("after_prob"),
    }
    persist_feedback_record(rec)

    names_str = " + ".join(_format_key_name(k, kb, cur_lang) for k in true_keys)
    if train_summary.get("trained"):
        msg = ft["trained_ok"].format(
            label=names_str,
            before=train_summary.get("before_prob", 0),
            after=train_summary.get("after_prob", 0),
            updates=train_summary.get("updates", 1),
            samples=train_summary.get("samples_trained", 1),
        )
    else:
        msg = ft["train_fallback"].format(reason=train_summary.get("reason", "read-only"))

    st.session_state["fb_last_message"][scan_id] = msg
    st.session_state["fb_submitted_ids"].add(scan_id)
    st.session_state["fb_dismissed_ids"].add(scan_id)
    st.session_state.pop(f"fb_pending_val_{scan_id}", None)
    st.toast(f"🧠 {names_str}", icon="✅")
    st.rerun()


def _render_feedback_form_body(
    scan_id: str,
    result: dict,
    kb: dict,
    cur_lang: str,
    image_bytes: bytes | None,
    api_key: str = None,
    use_online_verifier: bool = False,
    on_model_updated=None,
):
    ft = FEEDBACK_TEXTS.get(cur_lang, FEEDBACK_TEXTS["en"])
    dk = result.get("disease_key", "unknown")
    info = result.get("data", {})
    lang_field = "telugu" if cur_lang == "te" else ("kannada" if cur_lang == "kn" else "english")
    display_name = info.get(lang_field) or info.get("english") or dk
    multi_names = []
    for md in result.get("multi_detections", []):
        mk = md.get("disease_key")
        if mk and mk in kb:
            multi_names.append(kb[mk].get(lang_field) or kb[mk].get("english") or mk)
    shown_summary = " + ".join(multi_names) if len(multi_names) > 1 else display_name

    st.caption(ft["beta_badge"])
    st.markdown(ft["popup_body"])
    st.info(f"**{ft['detected_label']}:** {shown_summary} ({result.get('confidence', 0)}%)")

    mode_key = f"fb_mode_{scan_id}"
    pending_key = f"fb_pending_val_{scan_id}"
    if mode_key not in st.session_state:
        st.session_state[mode_key] = "ask"

    # ---------------- STEP A: ASK CORRECT / WRONG / SKIP ----------------
    if st.session_state[mode_key] == "ask":
        c1, c2 = st.columns(2)
        with c1:
            if st.button(ft["btn_correct"], key=f"fb_yes_{scan_id}", use_container_width=True, type="primary"):
                persist_feedback_record({
                    "scan_id": scan_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "language": cur_lang,
                    "verdict": "correct",
                    "predicted_key": dk,
                    "predicted_multi_keys": [m.get("disease_key") for m in result.get("multi_detections", [])],
                    "confidence": result.get("confidence", 0),
                    "engine": result.get("source", ""),
                    "lighting": result.get("lighting_condition", ""),
                })
                st.session_state["fb_submitted_ids"].add(scan_id)
                st.session_state["fb_dismissed_ids"].add(scan_id)
                st.toast(ft["thanks_correct"], icon="✅")
                st.rerun()
        with c2:
            if st.button(ft["btn_wrong"], key=f"fb_no_{scan_id}", use_container_width=True, type="secondary"):
                st.session_state[mode_key] = "wrong"
                st.rerun()

        if st.button(ft["btn_skip"], key=f"fb_skip_{scan_id}", use_container_width=True):
            st.session_state["fb_dismissed_ids"].add(scan_id)
            st.rerun()
        return

    # ---------------- STEP B: TEXT INPUT BAR + AUTOCORRECT + SAFE TRAINING ----------------
    st.warning(ft["wrong_header"])

    typed_key = f"fb_typed_{scan_id}"
    typed_val = st.text_input(
        ft["text_input_label"],
        placeholder=ft["text_input_placeholder"],
        help=ft["text_input_help"],
        key=typed_key,
    )

    mc1, mc2 = st.columns(2)
    with mc1:
        stage = st.selectbox(ft["stage_label"], options=ft["stages"], key=f"fb_stage_{scan_id}")
    with mc2:
        default_light_idx = 0
        lc = result.get("lighting_condition", "")
        if lc == "low_light_night":
            default_light_idx = 3
        elif lc == "moderate_shade":
            default_light_idx = 1
        light = st.selectbox(ft["light_label"], options=ft["lights"], index=default_light_idx, key=f"fb_light_{scan_id}")

    region = st.text_input(ft["region_label"], key=f"fb_region_{scan_id}")
    notes = st.text_input(ft["notes_label"], key=f"fb_notes_{scan_id}")

    # Primary Verify / Auto-correct / Train action
    if st.button(ft["btn_check_train"], key=f"fb_verify_{scan_id}", use_container_width=True, type="primary"):
        if not (typed_val or "").strip():
            st.warning(ft["empty_warn"])
        else:
            val_res = validate_and_autocorrect_input(
                typed_val,
                kb,
                api_key=api_key,
                use_online_verifier=use_online_verifier,
            )
            st.session_state[pending_key] = val_res
            # If 100% exact match across all entered terms (no typo correction needed!), train immediately!
            if val_res["accepted"] and all(m["status"] == "exact" for m in val_res["matched_items"]) and not val_res["outside_vocab_terms"]:
                _execute_verified_training(
                    scan_id, result, val_res["true_keys"], typed_val, kb, cur_lang,
                    image_bytes, stage, light, region, notes, on_model_updated=on_model_updated,
                )

    # Render validation result if user just checked a typed name
    pending = st.session_state.get(pending_key)
    if pending:
        # Case 1: Accepted with typo auto-correction -> show explicit confirm before training!
        if pending["accepted"]:
            has_autocorr = any(m["status"] == "autocorrected" for m in pending["matched_items"])
            banner = ft["autocorrect_banner"] if has_autocorr else ft["exact_banner"]
            st.success(banner)
            for m in pending["matched_items"]:
                disp_k = _format_key_name(m["key"], kb, cur_lang)
                if m["status"] == "autocorrected":
                    st.markdown(f"- `{m['raw']}` → **{disp_k}** *({int(m['score']*100)}% match)*")
                else:
                    st.markdown(f"- **{disp_k}**")
            cc1, cc2 = st.columns(2)
            with cc1:
                if st.button(ft["btn_confirm_train"], key=f"fb_conf_train_{scan_id}", use_container_width=True, type="primary"):
                    _execute_verified_training(
                        scan_id, result, pending["true_keys"], typed_val, kb, cur_lang,
                        image_bytes, stage, light, region, notes, on_model_updated=on_model_updated,
                    )
            with cc2:
                if st.button(ft["btn_retype"], key=f"fb_retype_{scan_id}", use_container_width=True):
                    st.session_state.pop(pending_key, None)
                    st.rerun()

        # Case 2: Valid paddy pest outside 54-class offline model (do NOT corrupt offline classes)
        elif pending.get("outside_vocab_terms") and not pending.get("rejected_terms"):
            out_names = ", ".join(o["raw"] for o in pending["outside_vocab_terms"])
            st.info(f"**{ft['outside_title']}**\n\n{ft['outside_body'].format(raw=out_names)}")
            persist_feedback_record({
                "scan_id": scan_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "language": cur_lang,
                "verdict": "outside_54_vocab_note",
                "predicted_key": dk,
                "raw_user_text": out_names,
            })

        # Case 3: UNKNOWN / INVALID / GARBAGE -> STRICTLY REJECT! Do NOT save image or train model!
        else:
            bad_raw = ", ".join(r["raw"] for r in pending.get("rejected_terms", []) if r.get("raw")) or typed_val
            st.error(f"**{ft['reject_title']}**\n\n{ft['reject_body'].format(raw=bad_raw)}")
            # Collect unique weak suggestions (score >= 0.48) so user can tap if they meant a real condition
            sugg_map = {}
            for r in pending.get("rejected_terms", []):
                for sg in r.get("suggestions", []):
                    sugg_map[sg["key"]] = sg
            if sugg_map:
                st.caption(ft["suggest_label"])
                s_cols = st.columns(min(3, len(sugg_map)))
                for idx_s, (sk, sg) in enumerate(list(sugg_map.items())[:3]):
                    with s_cols[idx_s]:
                        s_disp = _format_key_name(sk, kb, cur_lang)
                        if st.button(f"✅ {s_disp[:28]}", key=f"fb_sugg_{scan_id}_{sk}", use_container_width=True):
                            _execute_verified_training(
                                scan_id, result, [sk], f"{typed_val} -> {sk}", kb, cur_lang,
                                image_bytes, stage, light, region, notes, on_model_updated=on_model_updated,
                            )

    # Optional fallback picker for farmers who prefer tapping instead of typing
    with st.expander(ft["dropdown_expander"]):
        options, label_to_key = build_label_options(kb, cur_lang)
        chosen = st.multiselect(ft["dropdown_label"], options=options, key=f"fb_dd_{scan_id}")
        if st.button(ft["dropdown_use_btn"], key=f"fb_dd_btn_{scan_id}", use_container_width=True):
            if chosen:
                t_keys = [label_to_key[x] for x in chosen if x in label_to_key]
                _execute_verified_training(
                    scan_id, result, t_keys, ", ".join(chosen), kb, cur_lang,
                    image_bytes, stage, light, region, notes, on_model_updated=on_model_updated,
                )
            else:
                st.warning(ft["empty_warn"])

    if st.button(ft["btn_skip"], key=f"fb_cancel_{scan_id}", use_container_width=True):
        st.session_state.pop(pending_key, None)
        st.session_state["fb_dismissed_ids"].add(scan_id)
        st.rerun()


def render_beta_feedback_popup(
    scan_id: str,
    result: dict,
    kb: dict,
    cur_lang: str,
    image_bytes: bytes | None = None,
    api_key: str = None,
    use_online_verifier: bool = False,
    on_model_updated=None,
):
    """
    Shows a compact popup (`st.dialog`) in the selected language after a new crop scan,
    plus a reopen button & continual-training confirmation message!
    """
    for k, default in [
        ("fb_submitted_ids", set()),
        ("fb_dismissed_ids", set()),
        ("fb_force_open_id", None),
        ("fb_last_message", {}),
    ]:
        if k not in st.session_state:
            st.session_state[k] = default

    ft = FEEDBACK_TEXTS.get(cur_lang, FEEDBACK_TEXTS["en"])

    if scan_id in st.session_state["fb_submitted_ids"]:
        custom_msg = st.session_state["fb_last_message"].get(scan_id)
        st.success(custom_msg or ft["already_submitted"])
        return

    if st.button(ft["reopen_btn"], key=f"fb_reopen_{scan_id}", type="secondary"):
        st.session_state["fb_force_open_id"] = scan_id
        st.session_state["fb_dismissed_ids"].discard(scan_id)
        st.rerun()

    should_open = (
        scan_id not in st.session_state["fb_dismissed_ids"]
        or st.session_state.get("fb_force_open_id") == scan_id
    )
    if not should_open:
        return

    st.session_state["fb_force_open_id"] = None

    if hasattr(st, "dialog"):
        @st.dialog(ft["popup_title"], width="small")
        def _feedback_modal():
            _render_feedback_form_body(
                scan_id, result, kb, cur_lang, image_bytes,
                api_key=api_key,
                use_online_verifier=use_online_verifier,
                on_model_updated=on_model_updated,
            )
        _feedback_modal()
    else:
        with st.container(border=True):
            st.markdown(f"#### {ft['popup_title']}")
            _render_feedback_form_body(
                scan_id, result, kb, cur_lang, image_bytes,
                api_key=api_key,
                use_online_verifier=use_online_verifier,
                on_model_updated=on_model_updated,
            )


def render_feedback_sidebar_summary(on_model_updated=None):
    """Displays Beta feedback count, continual-adapter status, rollback button & JSONL export."""
    adapter = get_adapter_status()
    if adapter.get("active"):
        st.success(
            f"🧠 Continual Learning Active: **{adapter['samples_trained']}** verified user correction(s) "
            f"(`{adapter['updates']}` update(s))"
        )
        if st.button("↩️ Rollback to Base Verified Model", key="btn_rollback_adapter", use_container_width=True):
            rollback_continual_adapter()
            if on_model_updated:
                try:
                    on_model_updated()
                except Exception:
                    pass
            st.toast("Reverted cleanly to base 54-class EfficientNet-B0 checkpoint.", icon="↩️")
            st.rerun()

    mem_logs = st.session_state.get("beta_feedback_log", [])
    disk_logs = []
    try:
        log_path = os.path.join(get_feedback_dir(), "beta_feedback.jsonl")
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        disk_logs.append(json.loads(line))
    except Exception:
        pass

    seen, all_logs = set(), []
    for rec in disk_logs + mem_logs:
        k = (rec.get("scan_id"), rec.get("timestamp"))
        if k not in seen:
            seen.add(k)
            all_logs.append(rec)

    if all_logs:
        ok_cnt = sum(1 for r in all_logs if r.get("verdict") == "correct")
        bad_cnt = sum(1 for r in all_logs if "wrong" in str(r.get("verdict", "")))
        st.caption(f"🧪 Beta Feedback: **{len(all_logs)}** reviews ({ok_cnt} ✅ / {bad_cnt} ❌)")
        jsonl_data = "\n".join(json.dumps(r, ensure_ascii=False) for r in all_logs)
        st.download_button(
            "📥 Export Beta Feedback (.jsonl)",
            data=jsonl_data.encode("utf-8"),
            file_name="paddyguard_beta_feedback.jsonl",
            mime="application/jsonl",
            use_container_width=True,
        )
