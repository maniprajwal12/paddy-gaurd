# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-88.61%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-96.72%25-blue.svg)](#model-performance--honest-validation)
[![Macro-F1](https://img.shields.io/badge/Macro--F1-88.23%25-teal.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers combining a **clean, real-field 18-class local EfficientNet-B0 Dual-Head model** (15 diseases/pests/Healthy/Non-Plant + **real unwarped Nitrogen, Phosphorus & Potassium deficiencies**) with the **54-class Google Gemini API** (`gemini-flash-lite-latest` / `gemini-3.5-flash-lite` enhanced with the **IRRI differential nutrient rubric**), **Auto / Online / Offline connectivity modes**, **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** with autocorrect and safe continual learning.

---

## 🎯 Model Performance & Honest Validation

Following a forensic dataset audit that purged paper figures/charts, non-plant web noise, Petri dishes, PDFs, palm-background LCC images, and fixed 12:1 aspect-ratio NPK strip cropping (restoring all **1,156** unique real Vietnam NPK photos!), the **Offline EfficientNet-B0 Dual-Head** classifier was trained exclusively on visually verified real-field paddy imagery (orientation-invariant deduplication **before** source-stratified splitting):

* **Clean Offline Dataset:** **8,236 unique images** in split (**7,200** train / **1,036** strictly unseen held-out val across **18 verified classes** from **India [Paddy Doctor, AgML India, UCI Gujarat], Bangladesh [AgML BD, Dhan-Shomadhan], Vietnam [diseases + unwarped NPK], RLD, IRRI, and everyday non-plant photos**; `MIN_CLASS_SAMPLES=30` & `MAX_TRAIN_PER_CLASS=650`).
* **Clean Unseen Validation Top-1:** **88.61%** (`n=1,036`)
* **Clean Unseen Validation Top-3:** **96.72%**
* **Clean Unseen Validation Macro-F1:** **88.23%**
* **Primary Macronutrient (NPK) Unseen Accuracy (`vnnpk`, `n=96`):** **90.6%** overall — **Nitrogen `96.88%`** (`F1 93.94%`), **Potassium `90.91%`** (`F1 89.55%`), **Phosphorus `81.25%`** (`F1 86.67%`).
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **75.00%** (Top-3: **92.08%**)
* **Multi-Issue Composite Eval (111 unseen pairs):** **93.69%** ≥1 in Top-4, **45.95%** both in Top-4
* **Temperature Calibration:** `T = 0.85`
* **Model Checkpoint Size:** `paddyguard_model.pth` (**18.14 MB**)

### Per-Class Unseen Validation (All 18 Verified Offline Classes)
* *Non-Plant Guard*: **100.0%** (F1 **100.0%**) | *Narrow Brown Spot*: **98.0%** (F1 **91.6%**)
* *Nitrogen Deficiency*: **96.9%** (F1 **93.9%**) | *Dead Heart (Stem Borer)*: **96.9%** (F1 **95.4%**)
* *Bacterial Leaf Streak*: **96.9%** (F1 **95.4%**) | *Bacterial Panicle Blight*: **96.9%** (F1 **93.9%**)
* *Downy Mildew*: **96.9%** (F1 **93.9%**) | *Healthy Paddy*: **93.8%** (F1 **94.4%**)
* *Potassium Deficiency*: **90.9%** (F1 **89.6%**) | *Rice Tungro*: **89.2%** (F1 **87.6%**)
* *Bacterial Leaf Blight*: **86.8%** (F1 **90.4%**) | *Brown Spot*: **84.0%** (F1 **88.0%**)
* *Rice Blast*: **83.8%** (F1 **80.7%**) | *Leaf Smut (UCI)*: **83.3%** (F1 **76.9%**)
* *Leaf Scald*: **81.7%** (F1 **85.9%**) | *Phosphorus Deficiency*: **81.3%** (F1 **86.7%**)
* *Rice Hispa*: **81.3%** (F1 **75.4%**) | *Sheath Blight*: **80.0%** (F1 **68.6%**)

### Per-Source Unseen Accuracy (Cross-Region Generalization)
* `rld` / `rld1`: **100.0% / 93.8%** | `ti` / `hfnp`: **100.0% / 100.0%** | `vn` / `vnnpk` (Vietnam): **93.8% / 90.6%**
* `agmlin` (India): **93.8%** | `uci` (Gujarat): **88.9%** | `pdoc` (Tamil Nadu): **86.6%** | `agmlbd` / `dhan` (Bangladesh): **84.9% / 69.7%**

> **Secondary/Micronutrients & Soil Toxicities (S, Ca, Mg, Zn, Fe, B, Mn, Cu, Mo, Cl, Ni, Si + Toxicities):** Open-access datasets for these rare disorders currently contain mostly charts/diagrams rather than real field photos. They remain covered by **Online/Auto Mode (Google Gemini API)** equipped with the **IRRI differential nutrient rubric** (improving live IRRI benchmark accuracy from `2/8` → `5/8`–`6/8`, catching *N*, *Zn*, *Fe def*, *Fe toxicity*, and *Salinity*), and verified farmer photos submitted via the Beta popup are automatically saved to `feedback_data/verified_corrections/` for future full retraining.

---

## 🚀 New Beta Features

1. **🧪 Trilingual Beta Feedback Popup + Autocorrect + Safe Continual Learning (`beta_feedback.py`, `label_validator.py`, `continual_learning.py`):**
   - Pops up automatically in **Telugu (`తెలుగు`), Kannada (`ಕನ್ನಡ`), or English** after every scan.
   - When a user selects **❌ No, 100% Sure It's Wrong**, a **text input bar** pops up asking for the true infection/deficiency name (supports typos, English, Telugu, Kannada, scientific names, aliases, and comma-separated multiple issues such as `"rice blst, n and k deficiency"`).
   - **Auto-Correct & Strict Validation:** Typo inputs are auto-corrected and shown for confirmation; **unknown, fake, or wrong-crop names** (e.g., `"pizza"`, `"xyz123"`, `"tomato blight"`) are **strictly rejected** — never saved and never used to train the model.
   - **Safe Non-Destructive Training:** Verified corrections save to `feedback_data/verified_corrections/` (auto-merged by `train_deep_multilabel_paddy.py`) and immediately update a lightweight continual head adapter (`feedback_data/continual_adapter.pth`) using a replay buffer + L2 anchor regularization toward the frozen base checkpoint (with a 1-click **Rollback to Base Verified Model** button in the sidebar).
2. **🔎 Multi-Issue Scanning (Co-occurring Infections & Deficiencies):**
   - Dual-head **EfficientNet-B0** trained with **Manifold Mixup** + **dual-disorder pixel composites**.
   - Runtime **5-View Test-Time Augmentation (TTA)** + **4-quadrant multi-region patch scan** detects co-occurring conditions on a single scan.
3. **🎥 Multi-Angle Field Video Scanning:**
   - Upload a short `.mp4 / .mov / .webm` walkthrough clip; OpenCV extracts up to 8 sharp, diverse keyframes across angles/plants and aggregates all detected diseases and nutrient disorders.
4. **🌙 Day & Night / Low-Light Auto-Enhancement:**
   - LAB-space CLAHE + adaptive gamma correction recovers dark/night/shade/harsh-glare captures before both botanical gating and neural classification.
5. **🔄 Instant Clear & Reset:**
   - One-tap Clear button resets camera, photo, video, diagnosis, triage, and popup state without refreshing the page.
6. **📡 Three Connectivity Modes (Auto / Online / Offline):**
   - **Auto Mode (Recommended):** Tries the Google Gemini API first and automatically switches to Local Offline AI (`EfficientNet-B0 Dual-Head TTA`) if the API fails, with a clear fallback notice.
   - **Online Mode (Gemini API Only):** Uses the Google Gemini API exclusively without silent offline fallback; displays the exact error with 1-click **Switch to Auto** / **Switch to Offline** retry buttons.
   - **Offline Mode (Local Edge AI Only):** Runs purely on the local model with zero API calls.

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
