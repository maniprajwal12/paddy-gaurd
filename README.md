# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-90.59%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-97.38%25-blue.svg)](#model-performance--honest-validation)
[![Macro-F1](https://img.shields.io/badge/Macro--F1-90.70%25-teal.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers combining a **clean, real-field 18-class local EfficientNet-B0 Dual-Head model** (trained with **3-view multi-aspect feature training** across **`9,638` train images = `28,914` angle/zoom/lighting vectors**, incl. **Nitrogen, Phosphorus & Potassium deficiencies**) with the **54-class Google Gemini API** (`gemini-flash-lite-latest` / `gemini-3.5-flash-lite` enhanced with the **IRRI differential nutrient rubric**), **Auto / Online / Offline connectivity modes**, **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** with autocorrect and safe continual learning.

---

## 🎯 Model Performance & Honest Validation

Following a forensic dataset audit and multi-aspect expansion (`+3,378` unique real-field images across Paddy Doctor, AgML India, Vietnam diseases, `rld_shard0` *Sheath Blight*/*Blast*, Tiny-ImageNet non-plant, and train-only secondary-region NPK crops), the **Offline EfficientNet-B0 Dual-Head** classifier was retrained with **3-view multi-aspect features** (`clean` + `angle/zoom` + `night/glare/aspect`) and orientation-invariant deduplication **before** source-stratified splitting (`MIN_CLASS_SAMPLES=30`, `MAX_TRAIN_PER_CLASS=820`, `vnnpk2_` strictly train-only):

* **Clean Offline Dataset:** **11,052 unique images** in split (**9,638** train / **1,414** strictly unseen held-out val across **18 verified classes** from **India [Paddy Doctor, AgML India, UCI Gujarat], Bangladesh [AgML BD, Dhan-Shomadhan], Vietnam [diseases + unwarped NPK], RLD, IRRI, and everyday non-plant photos**; selected from **13,834** clean pooled images).
* **Clean Unseen Validation Top-1:** **90.59%** (`n=1,414`) *(+1.98% over previous 18-class model)*
* **Clean Unseen Validation Top-3:** **97.38%**
* **Clean Unseen Validation Macro-F1:** **90.70%** *(+2.47 points over previous 18-class model)*
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **78.85%** *(+3.85 points!)* (Top-3: **93.85%**)
* **Multi-Issue Composite Eval (109 unseen pairs):** **94.50%** ≥1 in Top-4, **44.04%** both in Top-4
* **Primary Macronutrient (NPK) Unseen Accuracy (`vnnpk`, `n=96`):** **87.5%** overall — **Phosphorus `96.88%`** (`31/32`, `F1 88.57%`), **Nitrogen `93.75%`** (`30/32`, `F1 93.75%`), **Potassium `71.88%`** (`23/32` `vnnpk`; `69.70%` / `23/33` incl. `1` wide-field `irrinut` image, `F1 79.31%`, minor confusion with marginal-burn P).
* **Temperature Calibration:** `T = 0.80`
* **Model Checkpoint Size:** `paddyguard_model.pth` (**18.14 MB**)

### Per-Class Unseen Validation (All 18 Verified Offline Classes)
* *Bacterial Panicle Blight*: **100.0%** (F1 **99.0%**) | *Bacterial Leaf Streak*: **100.0%** (F1 **97.1%**)
* *Leaf Smut (UCI)*: **100.0%** (F1 **85.7%**) | *Non-Plant Guard*: **98.1%** (F1 **99.1%**)
* *Healthy Paddy*: **97.0%** (F1 **93.3%**) | *Phosphorus Deficiency*: **96.9%** (F1 **88.6%**)
* *Dead Heart (Stem Borer)*: **96.1%** (F1 **98.0%**) | *Narrow Brown Spot*: **94.2%** (F1 **94.9%**)
* *Downy Mildew*: **94.1%** (F1 **85.0%**) | *Nitrogen Deficiency*: **93.8%** (F1 **93.8%**)
* *Sheath Blight*: **93.6%** (F1 **89.8%**) | *Brown Spot*: **91.4%** (F1 **90.0%**)
* *Bacterial Leaf Blight*: **90.7%** (F1 **92.8%**) | *Rice Tungro*: **88.7%** (F1 **87.9%**)
* *Leaf Scald*: **87.8%** (F1 **88.9%**) | *Rice Hispa*: **82.4%** (F1 **84.9%**)
* *Rice Blast*: **81.2%** (F1 **84.7%**) | *Potassium Deficiency*: **69.7%** (F1 **79.3%**)

### Per-Source Unseen Accuracy (Cross-Region Generalization)
* `hfnp` / `ti` / `ti2`: **100.0% / 100.0% / 92.3%** | `rld` / `rld0` / `rld1`: **98.4% / 95.5% / 92.3%**
* `agmlin` / `agmlin2` (India): **97.7% / 98.1%** | `vn` / `vndis2` / `vnnpk` (Vietnam): **96.9% / 96.5% / 87.5%**
* `pdoc` / `pdoc2` (Tamil Nadu): **90.3% / 87.9%** | `uci` (Gujarat): **88.9%** | `agmlbd` / `dhan` (Bangladesh): **80.7% / 75.3%**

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
