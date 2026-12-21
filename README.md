# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-87.86%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-95.08%25-blue.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers supporting **54 classes** (27 infections + 21 nutrient deficiencies/toxicities + 4 high-frequency lookalike conditions + Healthy + Non-Plant guard), **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** that lets farmers report mistakes directly in their language.

---

## 🎯 Model Performance & Honest Validation

Trained with **EfficientNet-B0 (Dual-Head: calibrated single-label + multi-label presence)** on **strictly deduplicated** multi-region datasets (MD5 + 16×16 perceptual hash dedup **before** splitting):

* **Dataset:** **5,797 unique deduplicated images** across **54 classes** (**5,146** train / **651** strictly unseen held-out validation photos from **India, Bangladesh, Vietnam, IRRI, EuropePMC Open Access**, plus everyday non-plant photos).
* **Clean Unseen Validation Top-1:** **87.86%** (`n=651`)
* **Clean Unseen Validation Top-3:** **95.08%**
* **Clean Unseen Validation Macro-F1:** **77.90%**
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **72.04%** (Top-3: **88.48%**)
* **Temperature Calibration:** `T = 0.85` (average calibrated confidence **83.6%**)
* **Model Checkpoint Size:** `paddyguard_model.pth` (**18.28 MB**)

### Per-Class Transparency (High-Data vs. Low-Sample Beta Classes)
* **High-Data Verified Classes (`val = 36` unseen images each):**
  - *Non-Plant Guard*: **100.0%** | *Potassium Deficiency*: **100.0%** | *Bacterial Leaf Streak*: **100.0%**
  - *Narrow Brown Spot*: **97.2%** | *Dead Heart (Stem Borer)*: **97.2%**
  - *Nitrogen Deficiency*: **94.4%** | *Leaf Scald*: **94.4%** | *Downy Mildew*: **94.4%**
  - *Phosphorus Deficiency*: **91.7%** | *Bacterial Panicle Blight*: **91.7%**
  - *Healthy Paddy*: **86.1%** | *Rice Tungro*: **86.1%** | *Rice Hispa*: **83.3%**
  - *Brown Spot*: **75.0%** | *Rice Blast*: **72.2%** | *Bacterial Leaf Blight*: **72.2%**
* **Low-Sample Beta Classes (2–17 real public images available):** Rare viral/nematode diseases and several micronutrient/soil-toxicity disorders currently have fewer unique open-access photos. **Online Mode** (Google Gemini Cloud Vision) helps cover these while our **Beta Feedback Popup** collects real field corrections for future retraining.

---

## 🚀 New Beta Features

1. **🧪 Trilingual Beta Testing Feedback Popup (`beta_feedback.py`):**
   - Pops up automatically in **Telugu (`తెలుగు`), Kannada (`ಕನ್ನಡ`), or English** after every scan.
   - Explains the app is in **Beta testing stage** and asks whether the displayed result is **correct**, **100% wrong** (with multi-label true condition picker, growth stage, lighting/time, region, and notes), or **skip/not sure**.
   - Logs reviews privately to `feedback_data/` (gitignored) and provides an **Export Beta Feedback (`.jsonl`)** download button in the sidebar.
2. **🔎 Multi-Issue Scanning (Co-occurring Infections & Deficiencies):**
   - Dual-head **EfficientNet-B0** trained with **Manifold Mixup** + **dual-disorder pixel composites**.
   - Runtime **5-View Test-Time Augmentation (TTA)** + **4-quadrant multi-region patch scan** detects co-occurring conditions on a single scan.
3. **🎥 Multi-Angle Field Video Scanning:**
   - Upload a short `.mp4 / .mov / .webm` walkthrough clip; OpenCV extracts up to 8 sharp, diverse keyframes across angles/plants and aggregates all detected diseases and nutrient disorders.
4. **🌙 Day & Night / Low-Light Auto-Enhancement:**
   - LAB-space CLAHE + adaptive gamma correction recovers dark/night/shade/harsh-glare captures before both botanical gating and neural classification.
5. **🔄 Instant Clear & Reset:**
   - One-tap Clear button resets camera, photo, video, diagnosis, triage, and popup state without refreshing the page.

---

## 💻 How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Retrain with New Collected Images
```bash
python train_deep_multilabel_paddy.py
```

---

## 🛡️ ICAR-CRRI & CIBRC Compliance
All chemical active ingredients, micronutrient formulations, and fertilizer schedules align with ICAR-NRRI/CRRI and CIBRC guidelines. Always verify with your local KVK / RBK agronomist before large-scale application during Beta testing.
