# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-88.45%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-97.58%25-blue.svg)](#model-performance--honest-validation)
[![Macro-F1](https://img.shields.io/badge/Macro--F1-88.96%25-teal.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers combining a **clean, real-field 18-class local EfficientNet-B0 Dual-Head model** (trained with **balanced `1,000` training examples per class = `18,000` multi-situation vectors** across **6 real-world lighting/angle/blur situations** on **`11,870` `dHash`-deduplicated real images**, incl. **Nitrogen, Phosphorus & Potassium deficiencies**) with **Smart Auto Escalation** to the **54-class Google Gemini API** (`gemini-flash-lite-latest` / `gemini-3.5-flash-lite` enhanced with the **balanced IRRI nutrient rubric**, scoring **`3/3`** on authentic IRRI nutrient checks), **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** with autocorrect and safe continual learning.

---

## 🎯 Model Performance & Honest Validation

Following a **strict 64-bit orientation-invariant `dHash` (`Hamming <= 3`) deduplication audit** that blocked **`2,818` near-duplicate copies** (eliminating re-encoded JPEG leakage across sources) and a **`+3,225` real-photo expansion** (`17,069` pooled across Paddy Doctor, AgML India/BD, Dhan-Shomadhan shards `0+1`, Vietnam diseases + unwarped NPK, RLD shards `0/1/2`, UCI Gujarat, IRRI, and Tiny-ImageNet), the **Offline EfficientNet-B0 Dual-Head** classifier was retrained with **exact `1,000` multi-situation training vectors per class (`18,000` balanced Phase 1 vectors)** followed by Phase 2 BN-frozen fine-tuning:

* **Clean Offline Dataset (`dHash`-Deduped):** **13,316 unique images** in split (**11,870** train / **1,446** strictly leak-free unseen val across **18 verified classes**; **`2,818` near-duplicates blocked**; `MIN_CLASS_SAMPLES=30`, `MAX_TRAIN_PER_CLASS=1000`, `vnnpk2_` strictly train-only).
* **Leak-Free Unseen Validation Top-1:** **88.45%** (`n=1,446`)
* **Leak-Free Unseen Validation Top-3:** **97.58%**
* **Leak-Free Unseen Validation Macro-F1:** **88.96%**
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **72.13%** (Top-3: **89.35%**)
* **Multi-Issue Composite Eval (113 unseen pairs):** **91.15%** ≥1 in Top-4, **46.02%** both in Top-4
* **Primary Macronutrient (NPK) Unseen Accuracy (`vnnpk`, `n=96`):** **82.3%** (`79/96`) — **Phosphorus `90.62%`** (`29/32`, `F1 84.06%`), **Nitrogen `78.12%`** (`25/32`, `F1 87.72%`), **Potassium `78.12%`** (`25/32` `vnnpk`; `75.76%` / `25/33` incl. `1` wide-field `irrinut` image, `F1 75.76%`).
* **Temperature Calibration:** `T = 0.80`
* **Model Checkpoint Size:** `paddyguard_model.pth` (**18.14 MB**)

### Per-Class Leak-Free Unseen Validation (All 18 Verified Offline Classes)
* *Leaf Smut (UCI)*: **100.0%** (F1 **92.3%**) | *Dead Heart (Stem Borer)*: **100.0%** (F1 **98.8%**)
* *Non-Plant Guard*: **98.8%** (F1 **99.4%**) | *Bacterial Panicle Blight*: **98.1%** (F1 **98.1%**)
* *Narrow Brown Spot*: **97.4%** (F1 **95.6%**) | *Bacterial Leaf Streak*: **96.1%** (F1 **96.1%**)
* *Downy Mildew*: **94.0%** (F1 **84.3%**) | *Sheath Blight*: **93.8%** (F1 **88.9%**)
* *Rice Hispa*: **92.8%** (F1 **83.2%**) | *Phosphorus Deficiency*: **90.6%** (F1 **84.1%**)
* *Leaf Scald*: **89.0%** (F1 **88.0%**) | *Bacterial Leaf Blight*: **87.0%** (F1 **90.9%**)
* *Healthy Paddy*: **86.9%** (F1 **88.7%**) | *Rice Tungro*: **86.3%** (F1 **87.3%**)
* *Nitrogen Deficiency*: **78.1%** (F1 **87.7%**) | *Brown Spot*: **77.1%** (F1 **81.8%**)
* *Rice Blast*: **76.7%** (F1 **80.4%**) | *Potassium Deficiency*: **75.8%** (F1 **75.8%**)

### Per-Source Leak-Free Unseen Accuracy (Cross-Region Generalization)
* `hfnp` / `ti3` / `ti2` / `ti`: **100.0% / 100.0% / 100.0% / 96.9%** | `rld` / `rld0` / `rld1`: **100.0% / 93.9% / 81.5%**
* `vndis3` / `vn` / `vndis2` / `vnnpk` (Vietnam): **100.0% / 98.2% / 94.4% / 82.3%** | `uci` (Gujarat): **94.4%**
* `agmlin2` / `agmlin` (India): **97.2% / 89.3%** | `pdoc` / `pdoc3` / `pdoc2` (Tamil Nadu): **89.5% / 88.2% / 83.5%**
* `dhan0` / `dhan` / `agmlbd` (Bangladesh): **90.6% / 78.3% / 79.3%**

> **Smart Auto + Online Mode (All 54 Disorders):** Hosted Google Gemini model weights cannot be retrained via a standard API key, so **Smart Auto** runs the verified local `1,000`/class specialist first (core diseases + NPK + Non-Plant) and escalates low-confidence / rare-disorder scans (`<60%`) to **Google Gemini API** with the balanced IRRI rubric — scoring **`11/11` (`9/9` Core+NonPlant + `2/2` rare IRRI `Zn` & `Fe Toxicity`)** end-to-end, while the standalone balanced IRRI Gemini prompt scores **`3/3`** on authentic IRRI nutrient checks (*K*, *Zn*, *Fe Toxicity*). The 36 rare disorders lacking 1,000 real field photos remain handled via Smart Auto escalation and Beta feedback saving (`feedback_data/verified_corrections/`).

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
