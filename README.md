# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B2%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-90.32%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-97.45%25-blue.svg)](#model-performance--honest-validation)
[![Macro-F1](https://img.shields.io/badge/Macro--F1-89.60%25-teal.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers combining a **clean, real-field 20-class local EfficientNet-B2 Dual-Head model (`260×260`, `9.1M` params)** (trained with **full-coverage `1,300` vectors/class = `26,000` multi-situation vectors** across **6 real-world lighting/angle/glare/blur situations** on **`12,269` `dHash`-deduplicated real images**, incl. **Sheath Blight, False Smut, Bakanae, Nitrogen, Phosphorus & Potassium deficiencies**) with **Smart Auto Escalation** to the **54-class Google Gemini API** (`gemini-flash-lite-latest` / `gemini-3.5-flash-lite` enhanced with the **balanced IRRI nutrient rubric**), **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** with autocorrect and safe continual learning.

---

## 🎯 Model Performance & Honest Validation

Following a **strict 64-bit orientation-invariant `dHash` (`Hamming <= 3`) deduplication audit** (`2,844` near-duplicate copies blocked) and adding **`+1,339` real-field photos** from `minhhungg/rice-disease-dataset` `diseases-00001` (`18,408` pooled across Paddy Doctor, AgML India/BD, Dhan-Shomadhan shards `0+1`, Vietnam diseases + unwarped NPK, RLD shards `0/1/2`, UCI Gujarat, IRRI, and Tiny-ImageNet; **10% stretch-border trim** applied to `vnd1_` folders), the **Offline EfficientNet-B2 Dual-Head (`260×260`)** classifier was trained with **100% clean daylight coverage of every real image + balanced 5-stress-situation augmentation (`26,000` Phase 1 vectors)** followed by gentle Phase 2 BN-frozen fine-tuning (`3.5e-5 / 8e-5`):

* **Clean Offline Dataset (`dHash`-Deduped):** **13,840 unique images** in split (**12,269** train / **1,571** strictly leak-free unseen val across **20 verified classes**; **`2,844` near-duplicates blocked**; `MIN_CLASS_SAMPLES=30`, `MAX_TRAIN_PER_CLASS=1000`, `vnnpk2_` strictly train-only).
* **Leak-Free Unseen Validation Top-1:** **90.32%** (`n=1,571`) *(+1.87 points over `B0` 18-class `dHash`-clean baseline)*
* **Leak-Free Unseen Validation Top-3:** **97.45%**
* **Leak-Free Unseen Validation Macro-F1:** **89.60%**
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **69.00%** (Top-3: **86.82%**)
* **Multi-Issue Composite Eval (118 unseen pairs):** **92.37%** ≥1 in Top-4, **50.00%** both in Top-4 *(+3.98 pts!)*
* **Primary Macronutrient (NPK) Unseen Accuracy (`vnnpk`, `n=96`):** **82.3%** (`79/96`) — **Phosphorus `87.50%`** (`28/32`, `F1 82.35%`), **Nitrogen `81.25%`** (`26/32`, `F1 86.67%`), **Potassium `78.12%`** (`25/32` `vnnpk`; `75.76%` / `25/33` incl. `1` wide-field `irrinut` image, `F1 75.76%`).
* **Temperature Calibration:** `T = 0.80`
* **Model Checkpoint Size:** `paddyguard_model.pth` (**32.63 MB**)

### Per-Class Leak-Free Unseen Validation (All 20 Verified Offline Classes)
* *Sheath Blight*: **100.0%** (`96/96`, F1 **95.5%**) | *Non-Plant Guard*: **100.0%** (`85/85`, F1 **100.0%**)
* *False Smut (NEW)*: **100.0%** (`7/7`, F1 **100.0%**) | *Bakanae (NEW)*: **100.0%** (`16/16`, F1 **100.0%**)
* *Bacterial Leaf Streak*: **98.0%** (F1 **98.0%**) | *Narrow Brown Spot*: **96.5%** (F1 **95.4%**)
* *Dead Heart (Stem Borer)*: **95.2%** (F1 **94.1%**) | *Rice Hispa*: **95.2%** (F1 **88.8%**)
* *Healthy Paddy*: **95.0%** (F1 **94.0%**) | *Rice Tungro*: **91.4%** (F1 **90.7%**)
* *Downy Mildew*: **90.4%** (F1 **87.7%**) | *Bacterial Leaf Blight*: **89.0%** (F1 **93.5%**)
* *Brown Spot*: **87.8%** (F1 **88.8%**) | *Phosphorus Deficiency*: **87.5%** (F1 **82.4%**)
* *Bacterial Panicle Blight*: **86.5%** (F1 **89.1%**) | *Leaf Scald*: **84.0%** (F1 **81.4%**)
* *Nitrogen Deficiency*: **81.3%** (F1 **86.7%**) | *Rice Blast*: **79.7%** (F1 **83.6%**)
* *Potassium Deficiency*: **75.8%** (F1 **75.8%**) | *Leaf Smut (UCI)*: **66.7%** (`4/6`, F1 **66.7%**)

### Per-Source Leak-Free Unseen Accuracy (Cross-Region Generalization)
* `hfnp` / `ti` / `ti2` / `ti3`: **100.0%** each | `vn` / `vndis2` / `vndis3` / `vnd1` / `vnnpk` (Vietnam): **100.0% / 100.0% / 100.0% / 96.8% / 82.3%**
* `rld` / `rld0` / `rld1`: **96.9% / 97.0% / 95.4%** | `pdoc3` / `pdoc` / `pdoc2` (Tamil Nadu): **92.6% / 90.8% / 87.2%**
* `agmlin` / `agmlin2` (India): **91.1% / 91.7%** | `uci` (Gujarat): **88.9%** | `dhan0` / `dhan` / `agmlbd` (Bangladesh): **96.9% / 66.7% / 77.6%**

> **Smart Auto + Online Mode (All 54 Disorders):** Hosted Google Gemini model weights cannot be retrained via a standard API key. Live benchmarking showed `gemini-2.5-flash/pro` return `404`, `gemini-pro-latest/3.1-pro-preview` return `429` (paid tier), and `gemini-3.6/3.7-flash` time out or underperform — so **Smart Auto** runs the verified **20-class `EfficientNet-B2` (`90.32%`)** first and escalates low-confidence / rare-disorder scans (`<60%`) to `gemini-flash-lite-latest → gemini-3.5-flash-lite` with the balanced IRRI rubric (scoring **`3/3`** on the standalone IRRI nutrient benchmark). The 34 rare disorders lacking sufficient clean real-field photos remain handled via Smart Auto escalation and Beta feedback saving (`feedback_data/verified_corrections/`).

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
