# 🌾 PaddyGuard AI (BETA) — Multi-Issue Paddy Disease & Nutrient Disorder Diagnostic Advisory

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0%20Dual--Head-orange.svg)](https://pytorch.org)
[![Held-Out Top-1](https://img.shields.io/badge/Unseen%20Val%20Top--1-88.90%25-brightgreen.svg)](#model-performance--honest-validation)
[![Held-Out Top-3](https://img.shields.io/badge/Unseen%20Val%20Top--3-97.70%25-blue.svg)](#model-performance--honest-validation)
[![Macro-F1](https://img.shields.io/badge/Macro--F1-88.79%25-teal.svg)](#model-performance--honest-validation)
[![Deploy with Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=maniprajwal12/paddy-gaurd&branch=main&mainModule=app.py)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**PaddyGuard AI (BETA)** is an offline-capable, multi-issue diagnostic advisory system for Indian paddy farmers combining a **clean, real-field 16-class local EfficientNet-B0 Dual-Head model** (zero paper charts, books, or augmented duplicate leakage) with **54-class Online Gemini Cloud Vision** (`gemini-3.5-flash` / `gemini-3.5-flash-lite`), **Auto / Online / Offline connectivity modes**, **field video keyframe scanning**, **day & night/low-light auto-enhancement**, **trilingual voice advisory (Telugu, Kannada, English)**, and a **Beta Testing Feedback Popup** with autocorrect and safe continual learning.

---

## 🎯 Model Performance & Honest Validation

Following a forensic dataset audit that purged paper figures/charts, non-plant web noise, Petri dishes, PDFs, palm-background LCC images, and mirrored/rotated duplicates, the **Offline EfficientNet-B0 Dual-Head** classifier was retrained exclusively on visually verified real-field paddy imagery (orientation-invariant deduplication **before** source-stratified splitting):

* **Clean Offline Dataset:** **7,169 unique images** in split (**6,214** train / **955** strictly unseen held-out val across **16 verified classes** from **India [Paddy Doctor, AgML India, UCI Gujarat], Bangladesh [AgML BD, Dhan-Shomadhan], Vietnam, RLD, and everyday non-plant photos**; selected from **9,411** clean pooled photos with `MIN_CLASS_SAMPLES=30` & `MAX_TRAIN_PER_CLASS=650`).
* **Clean Unseen Validation Top-1:** **88.90%** (`n=955`)
* **Clean Unseen Validation Top-3:** **97.70%**
* **Clean Unseen Validation Macro-F1:** **88.79%** *(+10.89 points vs. the old noisy 54-class model's 77.90%)*
* **Night / Flash / Glare / Blur Stress Unseen Top-1:** **74.45%** (Top-3: **92.36%**)
* **Multi-Issue Composite Eval (103 unseen pairs):** **94.17%** ≥1 in Top-4, **50.49%** both in Top-4
* **Temperature Calibration:** `T = 0.85`
* **Model Checkpoint Size:** `paddyguard_model.pth` (**18.13 MB**)

### Per-Class Unseen Validation (All 16 Verified Offline Classes)
* *Downy Mildew*: **100.0%** (F1 **95.5%**) | *Dead Heart (Stem Borer)*: **96.9%** (F1 **98.4%**)
* *Bacterial Leaf Streak*: **96.9%** (F1 **95.4%**) | *Bacterial Panicle Blight*: **96.9%** (F1 **95.4%**)
* *Non-Plant Guard*: **95.0%** (F1 **97.4%**) | *Narrow Brown Spot*: **94.0%** (F1 **91.3%**)
* *Potassium Deficiency*: **93.8%** (F1 **96.8%**) | *Healthy Paddy*: **91.4%** (F1 **90.8%**)
* *Leaf Scald*: **90.4%** (F1 **90.0%**) | *Rice Tungro*: **88.0%** (F1 **86.9%**)
* *Bacterial Leaf Blight*: **86.8%** (F1 **88.9%**) | *Sheath Blight*: **86.7%** (F1 **78.8%**)
* *Rice Blast*: **85.5%** (F1 **82.3%**) | *Leaf Smut (UCI)*: **83.3%** (F1 **66.7%**)
* *Brown Spot*: **83.2%** (F1 **87.6%**) | *Rice Hispa*: **75.0%** (F1 **78.7%**)

### Per-Source Unseen Accuracy (Cross-Region Generalization)
* `agmlin` (India): **96.1%** | `pdoc` (Tamil Nadu): **86.2%** | `uci` (Gujarat): **83.3%**
* `rld` / `rld1`: **98.4% / 90.8%** | `vn` / `vnnutc` (Vietnam): **97.9% / 100.0%** | `dhan` / `agmlbd` (Bangladesh): **82.0% / 78.2%** | `ti`: **100.0%**

> **Why rare classes (N, P, micronutrients, soil toxicities, rare viruses/nematodes) are handled by Online Mode:** Open-access web scraping for those classes yielded mostly paper charts, diagrams, or duplicates rather than real field leaves. Keeping all **54 disorders** in `knowledge_base.json`, `label_validator.py`, and **Online Gemini Vision Mode** prevents corrupted images from harming Offline accuracy. Verified farmer photos submitted via the Beta popup are automatically saved to `feedback_data/verified_corrections/` for future full retraining once enough real field photos exist.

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
   - **Auto Mode (Recommended):** Tries Google Gemini Vision API first and automatically switches to Local Offline AI (`EfficientNet-B0 Dual-Head TTA`) if the API fails, with a clear fallback notice.
   - **Online Mode (Cloud API Only):** Uses the Cloud Vision API exclusively without silent offline fallback; displays the exact error with 1-click **Switch to Auto** / **Switch to Offline** retry buttons.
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
