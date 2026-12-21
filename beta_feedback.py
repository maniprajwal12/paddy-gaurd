"""
PaddyGuard AI - Trilingual Beta Testing Feedback Popup & Correction Logging
Displays a compact popup after a crop scan asking the user (in Telugu, Kannada, or English)
whether the detected infection/deficiency is correct, noting the app is in Beta testing stage.
If the user is 100% sure the displayed result is wrong, captures the true class(es), growth stage,
lighting/time-of-day, and region to continuously improve the AI model!
"""
import os
import io
import json
import time
import hashlib
from datetime import datetime, timezone
import streamlit as st

FEEDBACK_TEXTS = {
    "en": {
        "beta_badge": "🧪 Beta Testing Feedback",
        "popup_title": "Help Us Verify This Result (Beta)",
        "popup_body": (
            "PaddyGuard AI is currently in its **Beta testing stage**. "
            "Based on what you see in the field, is the displayed result correct?"
        ),
        "detected_label": "Displayed result",
        "btn_correct": "✅ Yes, Result is Correct",
        "btn_wrong": "❌ No, 100% Sure It's Wrong",
        "btn_skip": "⏭️ Not Sure / Skip",
        "wrong_header": "Please help correct our AI (only if 100% sure):",
        "correct_select_label": "What is the TRUE condition(s)? (You can select multiple)",
        "stage_label": "Crop Growth Stage",
        "light_label": "Lighting / Time of Scan",
        "region_label": "District / State / Region (optional)",
        "notes_label": "Extra symptoms or notes (optional)",
        "save_img_label": "Save this image privately for future Beta retraining",
        "submit_correction": "💾 Submit Verified Correction",
        "thanks_correct": "🙏 Thank you! Confirmed diagnosis recorded for Beta accuracy tracking.",
        "thanks_wrong": "🙏 Thank you for catching this mistake! Your correction has been logged to improve our model.",
        "need_selection": "Please select at least one true condition before submitting.",
        "reopen_btn": "🧪 Confirm / Report Result (Beta)",
        "already_submitted": "✅ Feedback submitted for this scan — thank you!",
        "stages": ["Not sure", "Seedling / Nursery", "Tillering", "Panicle Initiation / Booting", "Flowering", "Grain Filling / Maturity"],
        "lights": ["Daylight (Sunny)", "Cloudy / Shade", "Evening / Dusk", "Night (Camera Flash)", "Low Light (No Flash)"],
        "opt_healthy": "Healthy Paddy Crop (No issue)",
        "opt_non_plant": "Not a Paddy Crop / Invalid Object",
        "opt_other": "Other / Unknown Crop or Disorder",
    },
    "te": {
        "beta_badge": "🧪 బీటా పరీక్ష దశ (Beta Testing)",
        "popup_title": "ఈ ఫలితం సరైనదా? దయచేసి తెలపండి (బీటా)",
        "popup_body": (
            "ప్యాడీగార్డ్ AI ప్రస్తుతం **పరీక్ష దశ (Beta)** లో ఉంది. "
            "మీ పొలంలో కనిపిస్తున్న లక్షణాల ప్రకారం, పై ఫలితం సరైనదేనా?"
        ),
        "detected_label": "చూపిన ఫలితం",
        "btn_correct": "✅ అవును, సరైనదే",
        "btn_wrong": "❌ కాదు, 100% తప్పే అని తెలుసు",
        "btn_skip": "⏭️ తెలియదు / దాటవేయండి",
        "wrong_header": "100% ఖచ్చితంగా తెలిస్తేనే సరైన తెగులు/లోపాన్ని ఎంచుకోండి:",
        "correct_select_label": "నిజమైన తెగులు / పోషక లోపం ఏది? (ఒకటి కంటే ఎక్కువ ఎంచుకోవచ్చు)",
        "stage_label": "పంట ఎదుగుదల దశ",
        "light_label": "ఫోటో తీసిన సమయం / వెలుతురు",
        "region_label": "జిల్లా / రాష్ట్రం / ప్రాంతం (ఐచ్ఛికం)",
        "notes_label": "అదనపు లక్షణాలు / వివరాలు (ఐచ్ఛికం)",
        "save_img_label": "మోడల్ మెరుగుదలకు ఈ చిత్రాన్ని నమోదు చేయడానికి అనుమతించండి",
        "submit_correction": "💾 సరైన సమాచారాన్ని పంపండి",
        "thanks_correct": "🙏 ధన్యవాదాలు! మీ నిర్ధారణ నమోదు చేయబడింది.",
        "thanks_wrong": "🙏 ధన్యవాదాలు! AI తప్పును గుర్తించి మాకు తెలిపినందుకు కృతజ్ఞతలు. తదుపరి శిక్షణలో ఇది సరిదిద్దబడుతుంది.",
        "need_selection": "దయచేసి కనీసం ఒక సరైన సమస్యను ఎంచుకోండి.",
        "reopen_btn": "🧪 ఫలితం సరైనదా? (బీటా ఫీడ్‌బ్యాక్)",
        "already_submitted": "✅ ఈ స్కాన్‌కు మీ ఫీడ్‌బ్యాక్ నమోదైంది — ధన్యవాదాలు!",
        "stages": ["తెలియదు", "నారుమడి దశ (Seedling)", "పిలకల దశ (Tillering)", "పొట్ట / కంకి దశ (Booting)", "పూత దశ (Flowering)", "గింజ పాలు/పక్వ దశ (Grain Filling)"],
        "lights": ["పగలు / ఎండ (Daylight)", "మబ్బు / నీడ (Shade)", "సాయంత్రం (Dusk)", "రాత్రి ఫ్లాష్‌తో (Night Flash)", "తక్కువ వెలుతురు (Low Light)"],
        "opt_healthy": "ఆరోగ్యకరమైన వరి పైరు (తెగులు లేదు)",
        "opt_non_plant": "వరి ఆకు కాదు / ఇతర వస్తువు",
        "opt_other": "ఇతర / తెలియని తెగులు లేదా లోపం",
    },
    "kn": {
        "beta_badge": "🧪 ಬೀಟಾ ಪರೀಕ್ಷಾ ಹಂತ (Beta Testing)",
        "popup_title": "ಈ ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ? ದಯವಿಟ್ಟು ತಿಳಿಸಿ (ಬೀಟಾ)",
        "popup_body": (
            "ಪ್ಯಾಡಿಗಾರ್ಡ್ AI ಪ್ರಸ್ತುತ **ಪರೀಕ್ಷಾ ಹಂತದಲ್ಲಿ (Beta)** ಇದೆ. "
            "ನಿಮ್ಮ ಹೊಲದಲ್ಲಿ ಕಂಡುಬರುವ ಲಕ್ಷಣಗಳ ಪ್ರಕಾರ ತೋರಿಸಿದ ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ?"
        ),
        "detected_label": "ತೋರಿಸಿದ ಫಲಿತಾಂಶ",
        "btn_correct": "✅ ಹೌದು, ಸರಿಯಾಗಿದೆ",
        "btn_wrong": "❌ ಇಲ್ಲ, 100% ತಪ್ಪಾಗಿದೆ",
        "btn_skip": "⏭️ ಗೊತ್ತಿಲ್ಲ / ಬಿಟ್ಟುಬಿಡಿ",
        "wrong_header": "100% ಖಚಿತವಾಗಿದ್ದರೆ ಮಾತ್ರ ಸರಿಯಾದ ರೋಗ/ಕೊರತೆಯನ್ನು ಆರಿಸಿ:",
        "correct_select_label": "ನಿಜವಾದ ರೋಗ / ಪೋಷಕಾಂಶ ಕೊರತೆ ಯಾವುದು? (ಒಂದಕ್ಕಿಂತ ಹೆಚ್ಚು ಆರಿಸಬಹುದು)",
        "stage_label": "ಬೆಳೆಯ ಬೆಳವಣಿಗೆಯ ಹಂತ",
        "light_label": "ಫೋಟೋ ತೆಗೆದ ಸಮಯ / ಬೆಳಕು",
        "region_label": "ಜಿಲ್ಲೆ / ರಾಜ್ಯ / ಪ್ರದೇಶ (ಐಚ್ಛಿಕ)",
        "notes_label": "ಹೆಚ್ಚುವರಿ ಲಕ್ಷಣಗಳು / ಟಿಪ್ಪಣಿ (ಐಚ್ಛಿಕ)",
        "save_img_label": "AI ಮಾದರಿಯನ್ನು ಸುಧಾರಿಸಲು ಈ ಚಿತ್ರವನ್ನು ಉಳಿಸಲು ಅನುಮತಿಸಿ",
        "submit_correction": "💾 ಸರಿಯಾದ ಮಾಹಿತಿಯನ್ನು ಸಲ್ಲಿಸಿ",
        "thanks_correct": "🙏 ಧನ್ಯವಾದಗಳು! ನಿಮ್ಮ ದೃಢೀಕರಣವನ್ನು ದಾಖಲಿಸಲಾಗಿದೆ.",
        "thanks_wrong": "🙏 ಧನ್ಯವಾದಗಳು! ತಪ್ಪನ್ನು ತೋರಿಸಿದ್ದಕ್ಕಾಗಿ ಕೃತಜ್ಞತೆಗಳು. ಮುಂದಿನ ತರಬೇತಿಯಲ್ಲಿ ಇದನ್ನು ಸುಧಾರಿಸಲಾಗುತ್ತದೆ.",
        "need_selection": "ದಯವಿಟ್ಟು ಕನಿಷ್ಠ ಒಂದು ಸರಿಯಾದ ಆಯ್ಕೆಯನ್ನು ಮಾಡಿ.",
        "reopen_btn": "🧪 ಫಲಿತಾಂಶ ಸರಿಯಿದೆಯೇ? (ಬೀಟಾ ಪ್ರತಿಕ್ರಿಯೆ)",
        "already_submitted": "✅ ಈ ಸ್ಕ್ಯಾನ್‌ಗೆ ನಿಮ್ಮ ಪ್ರತಿಕ್ರಿಯೆ ಸಲ್ಲಿಕೆಯಾಗಿದೆ — ಧನ್ಯವಾದಗಳು!",
        "stages": ["ಗೊತ್ತಿಲ್ಲ", "ಸಸಿ ಮಡಿ (Seedling)", "ಕವಲು ಹಂತ (Tillering)", "ತೆನೆ ಮೂಡುವ ಹಂತ (Booting)", "ಹೂವಿನ ಹಂತ (Flowering)", "ಕಾಳು ತುಂಬುವ ಹಂತ (Grain Filling)"],
        "lights": ["ಹಗಲು / ಬಿಸಿಲು (Daylight)", "ಮೋಡ / ನೆರಳು (Shade)", "ಸಂಜೆ (Dusk)", "ರಾತ್ರಿ ಫ್ಲ್ಯಾಶ್ (Night Flash)", "ಕಡಿಮೆ ಬೆಳಕು (Low Light)"],
        "opt_healthy": "ಆರೋಗ್ಯಕರ ಭತ್ತದ ಬೆಳೆ (ರೋಗವಿಲ್ಲ)",
        "opt_non_plant": "ಭತ್ತದ ಎಲೆ ಅಲ್ಲ / ಇತರ ವಸ್ತು",
        "opt_other": "ಇತರ / ತಿಳಿಯದ ರೋಗ ಅಥವಾ ಕೊರತೆ",
    },
}


def get_feedback_dir() -> str:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_dir, "feedback_data")


def persist_feedback_record(record: dict, image_bytes: bytes | None = None) -> tuple[bool, str]:
    """
    Saves feedback record in session_state (always works on Streamlit Cloud)
    and also appends to feedback_data/beta_feedback.jsonl if filesystem is writable.
    """
    if "beta_feedback_log" not in st.session_state:
        st.session_state["beta_feedback_log"] = []
    st.session_state["beta_feedback_log"].append(record)

    saved_disk = False
    img_path_saved = ""
    try:
        fdir = get_feedback_dir()
        os.makedirs(fdir, exist_ok=True)
        if image_bytes and record.get("save_image_consent"):
            img_dir = os.path.join(fdir, "correction_images")
            os.makedirs(img_dir, exist_ok=True)
            img_hash = hashlib.md5(image_bytes).hexdigest()[:12]
            fname = f"{record['scan_id'][:8]}_{img_hash}.jpg"
            img_path_saved = os.path.join(img_dir, fname)
            if not os.path.exists(img_path_saved):
                with open(img_path_saved, "wb") as imf:
                    imf.write(image_bytes)
            record["saved_image"] = os.path.join("correction_images", fname)

        log_path = os.path.join(fdir, "beta_feedback.jsonl")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        saved_disk = True
    except Exception:
        saved_disk = False

    return saved_disk, img_path_saved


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
    options.append(ft["opt_other"])
    label_to_key[ft["opt_other"]] = "other_unknown"
    return options, label_to_key


def _render_feedback_form_body(
    scan_id: str,
    result: dict,
    kb: dict,
    cur_lang: str,
    image_bytes: bytes | None,
    in_dialog: bool = True,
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
    if mode_key not in st.session_state:
        st.session_state[mode_key] = "ask"

    if st.session_state[mode_key] == "ask":
        c1, c2 = st.columns(2)
        with c1:
            if st.button(ft["btn_correct"], key=f"fb_yes_{scan_id}", use_container_width=True, type="primary"):
                rec = {
                    "scan_id": scan_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "language": cur_lang,
                    "verdict": "correct",
                    "predicted_key": dk,
                    "predicted_multi_keys": [m.get("disease_key") for m in result.get("multi_detections", [])],
                    "confidence": result.get("confidence", 0),
                    "engine": result.get("source", ""),
                    "lighting": result.get("lighting_condition", ""),
                    "save_image_consent": False,
                }
                persist_feedback_record(rec, None)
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

    else:
        st.warning(ft["wrong_header"])
        options, label_to_key = build_label_options(kb, cur_lang)
        chosen = st.multiselect(
            ft["correct_select_label"],
            options=options,
            key=f"fb_true_{scan_id}",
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
        notes = st.text_area(ft["notes_label"], height=68, key=f"fb_notes_{scan_id}")
        save_consent = st.checkbox(ft["save_img_label"], value=True, key=f"fb_consent_{scan_id}")

        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button(ft["submit_correction"], key=f"fb_submit_{scan_id}", use_container_width=True, type="primary"):
                if not chosen:
                    st.error(ft["need_selection"])
                else:
                    true_keys = [label_to_key.get(x, x) for x in chosen]
                    rec = {
                        "scan_id": scan_id,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "language": cur_lang,
                        "verdict": "wrong_100pct_sure",
                        "predicted_key": dk,
                        "predicted_multi_keys": [m.get("disease_key") for m in result.get("multi_detections", [])],
                        "true_keys": true_keys,
                        "growth_stage": stage,
                        "lighting_reported": light,
                        "lighting_detected": result.get("lighting_condition", ""),
                        "region": region.strip(),
                        "notes": notes.strip(),
                        "confidence": result.get("confidence", 0),
                        "engine": result.get("source", ""),
                        "save_image_consent": bool(save_consent),
                    }
                    persist_feedback_record(rec, image_bytes if save_consent else None)
                    st.session_state["fb_submitted_ids"].add(scan_id)
                    st.session_state["fb_dismissed_ids"].add(scan_id)
                    st.toast(ft["thanks_wrong"], icon="🙏")
                    st.rerun()
        with sc2:
            if st.button(ft["btn_skip"], key=f"fb_cancel_{scan_id}", use_container_width=True):
                st.session_state["fb_dismissed_ids"].add(scan_id)
                st.rerun()


def render_beta_feedback_popup(scan_id: str, result: dict, kb: dict, cur_lang: str, image_bytes: bytes | None = None):
    """
    Shows a small popup modal (`st.dialog`) in the selected language after a new crop scan,
    plus a compact reopen button if already dismissed.
    """
    if "fb_submitted_ids" not in st.session_state:
        st.session_state["fb_submitted_ids"] = set()
    if "fb_dismissed_ids" not in st.session_state:
        st.session_state["fb_dismissed_ids"] = set()
    if "fb_force_open_id" not in st.session_state:
        st.session_state["fb_force_open_id"] = None

    ft = FEEDBACK_TEXTS.get(cur_lang, FEEDBACK_TEXTS["en"])

    # Compact inline status / reopen bar
    if scan_id in st.session_state["fb_submitted_ids"]:
        st.success(ft["already_submitted"])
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
            _render_feedback_form_body(scan_id, result, kb, cur_lang, image_bytes, in_dialog=True)
        _feedback_modal()
    else:
        with st.container(border=True):
            st.markdown(f"#### {ft['popup_title']}")
            _render_feedback_form_body(scan_id, result, kb, cur_lang, image_bytes, in_dialog=False)


def render_feedback_sidebar_summary():
    """Displays Beta feedback count & JSONL download button in sidebar."""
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

    # Merge deduplicated by (scan_id, timestamp)
    seen = set()
    all_logs = []
    for rec in disk_logs + mem_logs:
        k = (rec.get("scan_id"), rec.get("timestamp"))
        if k not in seen:
            seen.add(k)
            all_logs.append(rec)

    if all_logs:
        ok_cnt = sum(1 for r in all_logs if r.get("verdict") == "correct")
        bad_cnt = sum(1 for r in all_logs if r.get("verdict") == "wrong_100pct_sure")
        st.caption(f"🧪 Beta Feedback: **{len(all_logs)}** reviews ({ok_cnt} ✅ / {bad_cnt} ❌)")
        jsonl_data = "\n".join(json.dumps(r, ensure_ascii=False) for r in all_logs)
        st.download_button(
            "📥 Export Beta Feedback (.jsonl)",
            data=jsonl_data.encode("utf-8"),
            file_name="paddyguard_beta_feedback.jsonl",
            mime="application/jsonl",
            use_container_width=True,
        )
