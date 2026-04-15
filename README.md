# EEG Motor Imagery Decoding

A Python pipeline for classifying **left-hand vs. right-hand motor imagery** from EEG signals using the PhysioNet Motor Movement/Imagery dataset. The project demonstrates a full BCI (Brain-Computer Interface) workflow — from raw EEG loading through signal preprocessing, feature extraction, machine learning classification, and visualization.

---

## Overview

Motor imagery BCI systems decode imagined movements directly from brain activity, enabling hands-free control for applications in assistive technology, rehabilitation, and neuroscience research. This project implements a classic EEG decoding pipeline:

```
Load EEG → Band-pass Filter → Epoch → Extract Band Power → Classify (LDA / SVM)
```

---

## Features

- **Automatic data loading** via MNE's PhysioNet integration (subjects 1–109)
- **Preprocessing** with mu + beta band-pass filtering (8–30 Hz)
- **Epoching** around stimulus onset with configurable time windows
- **Feature extraction** using Welch's PSD for mu (8–12 Hz) and beta (13–30 Hz) band power per channel
- **Dual classifier comparison**: Linear Discriminant Analysis (LDA) vs. SVM with RBF kernel
- **Stratified k-fold cross-validation** with accuracy reporting
- **Result visualization**: CV accuracy box plots + ERD/ERS time-course plots for C3 & C4

---

## Requirements

Python 3.10+ is recommended. Install all dependencies with:

```bash
pip install mne scikit-learn matplotlib numpy scipy
```

| Package | Purpose |
|---|---|
| `mne` | EEG data loading, preprocessing, and epoching |
| `scikit-learn` | LDA, SVM, cross-validation pipelines |
| `numpy` | Numerical computation |
| `scipy` | Welch PSD and Hilbert transform |
| `matplotlib` | Plotting results |

---

## Usage

Run the script directly:

```bash
python eeg_motor_imagery.py
```

By default it processes **Subject 1** with **5-fold cross-validation**. To change the subject or number of folds, edit the constants at the bottom of the file:

```python
if __name__ == "__main__":
    SUBJECT = 1    # any integer from 1 to 109
    CV_FOLDS = 5
```

The script will:
1. Download the PhysioNet data automatically (cached by MNE on first run)
2. Print epoch counts and per-classifier accuracy to the terminal
3. Save two plots to the working directory:
   - `eeg_results_subject01.png` — cross-validation accuracy box plot
   - `eeg_erds.png` — ERD/ERS amplitude envelope for C3 & C4

---

## Pipeline Details

### 1. Data Loading
PhysioNet EEG Motor Movement/Imagery runs are downloaded via `mne.datasets.eegbci`. Runs 6 and 10 correspond to **motor imagery** (left and right hand) rather than physical execution. Channel names are standardized to the 10-20 system with the `standard_1005` montage.

### 2. Preprocessing
A zero-phase FIR band-pass filter is applied over 8–30 Hz to isolate the **mu rhythm** (8–12 Hz) and **beta band** (13–30 Hz), which are the frequency ranges most sensitive to motor imagery.

### 3. Epoching
Continuous data is segmented into trials from **1 s to 4 s** after each stimulus annotation. `T1` annotations (label 1) correspond to left-hand imagery and `T2` (label 2) to right-hand imagery.

### 4. Feature Extraction
For each epoch and each EEG channel, Welch's method estimates the power spectral density. Mean power is computed separately in the mu and beta bands, producing a feature vector of length `n_channels × 2` per epoch.

### 5. Classification
Two `sklearn` pipelines (each with `StandardScaler` prepended) are evaluated:
- **LDA** — Linear Discriminant Analysis
- **SVM (RBF)** — Support Vector Machine with radial basis function kernel (`C=1.0`)

Both are scored with stratified 5-fold cross-validation and results are reported as `mean ± std` accuracy.

### 6. Visualization
- **Box plot** — displays the distribution of fold-wise accuracies for each classifier, with a 50% chance-level reference line.
- **ERD/ERS plot** — shows the squared analytic amplitude (Hilbert envelope) over time for C3 and C4 separately for each class, revealing event-related desynchronization and synchronization patterns.

---

## Example Output

```
📥 Loading PhysioNet data — Subject 01, runs [6, 10]
🔧 Band-pass filtering: 8.0–30.0 Hz
✅ Epochs created: 45 total (23 left / 22 right)
⚙️ Extracting band-power features (mu + beta) …
   Feature matrix: (45, 128)

🤖 Running 5-fold cross-validation …
   LDA          acc = 0.712 ± 0.071
   SVM (RBF)    acc = 0.756 ± 0.058

📊 Plot saved → eeg_results_subject01.png
📊 ERD/ERS plot saved → eeg_erds.png

✅ Done!
```

---

## Dataset

This project uses the **PhysioNet EEG Motor Movement/Imagery Dataset**:

> Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation. 2000;101(23):e215–e220.

The dataset contains 109 subjects performing real and imagined motor tasks. MNE downloads and caches it automatically; no manual download is required.

---

## Project Structure

```
EEG-decoding/
└── eeg_motor_imagery.py   # Full pipeline: load, preprocess, epoch, extract, classify, visualize
```
## Message

I had a lot fun switching the sessions, the one in the code is just 6 & 10. There are a total of 14 sessions where the patient was imagining to perform different actions. The current data is really noisy, I even noticed some irregular spikes -- would look for less noisy data. Later on, I would upgrade the model to deep learning models like EEGNet
---

## License

This project is open source. The PhysioNet dataset is publicly available under its own terms at [physionet.org](https://physionet.org/content/eegmmidb/1.0.0/).
