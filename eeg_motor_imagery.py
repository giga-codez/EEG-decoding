"""
EEG Motor Imagery Classification
==================================
Dataset : PhysioNet EEG Motor Movement/Imagery (via MNE)
Task    : Classify Left-hand vs Right-hand motor imagery
Pipeline: Load → Filter → Epoch → Extract Band Power → SVM Classify

Requirements:
    pip install mne scikit-learn matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf

from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

mne.set_log_level("WARNING")  # suppress verbose MNE output


# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────

def load_physionet(subject: int = 1, runs: list[int] = None) -> mne.io.Raw:
    """
    Download and load PhysioNet Motor Imagery runs for one subject.
    Runs 6 & 10 = left/right hand motor *imagery*.
    """
    if runs is None:
        runs = [6, 10]  # imagery tasks (not execution)

    print(f"\n📥 Loading PhysioNet data — Subject {subject:02d}, runs {runs}")
    raw_files = [read_raw_edf(f, preload=True, stim_channel="auto")
                 for f in eegbci.load_data(subject, runs)]
    raw = concatenate_raws(raw_files)

    # Standardise channel names to 10-20 system
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage)
    return raw


# ── 2. PREPROCESS ─────────────────────────────────────────────────────────────

def preprocess(raw: mne.io.Raw,
               l_freq: float = 8.0,
               h_freq: float = 30.0) -> mne.io.Raw:
    """Band-pass filter to mu + beta band (8–30 Hz)."""
    print(f"🔧 Band-pass filtering: {l_freq}–{h_freq} Hz")
    raw.filter(l_freq, h_freq, fir_design="firwin", skip_by_annotation="edge")
    return raw


# ── 3. EPOCH ──────────────────────────────────────────────────────────────────

def make_epochs(raw: mne.io.Raw,
                tmin: float = 1.0,
                tmax: float = 4.0) -> tuple[mne.Epochs, np.ndarray]:
    """
    Segment into epochs around stimulus onset.
    T1 = left hand, T2 = right hand imagery.
    Returns epochs and integer label array (0 = left, 1 = right).
    """
    event_id = {"T1": 1, "T2": 2}  # PhysioNet convention
    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)

    picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False)
    epochs = mne.Epochs(raw, events, event_id, tmin, tmax,
                        proj=True, picks=picks,
                        baseline=None, preload=True, verbose=False)

    labels = epochs.events[:, -1] - 1   # 0 = left, 1 = right
    print(f"✅ Epochs created: {len(labels)} total  "
          f"({(labels==0).sum()} left / {(labels==1).sum()} right)")
    return epochs, labels


# ── 4. FEATURE EXTRACTION ─────────────────────────────────────────────────────

def band_power(data: np.ndarray, sfreq: float,
               fmin: float, fmax: float) -> np.ndarray:
    """
    Estimate band power via Welch's PSD for a single epoch.
    data : (n_channels, n_times)
    Returns : (n_channels,) mean power in [fmin, fmax]
    """
    from scipy.signal import welch
    freqs, psd = welch(data, fs=sfreq, nperseg=int(sfreq * 1.0))
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psd[:, idx].mean(axis=-1)


def extract_features(epochs: mne.Epochs) -> np.ndarray:
    """
    Extract mu (8–12 Hz) and beta (13–30 Hz) band power per channel.
    Returns feature matrix of shape (n_epochs, n_channels * 2).
    """
    print("⚙️  Extracting band-power features (mu + beta) …")
    data   = epochs.get_data()           # (n_epochs, n_channels, n_times)
    sfreq  = epochs.info["sfreq"]
    n_epochs, n_ch, _ = data.shape

    features = np.zeros((n_epochs, n_ch * 2))
    for i, epoch in enumerate(data):
        mu   = band_power(epoch, sfreq, 8,  12)
        beta = band_power(epoch, sfreq, 13, 30)
        features[i] = np.concatenate([mu, beta])

    print(f"   Feature matrix: {features.shape}")
    return features


# ── 5. CLASSIFY ───────────────────────────────────────────────────────────────

def classify(X: np.ndarray, y: np.ndarray, cv_folds: int = 5) -> dict:
    """
    Compare LDA and SVM classifiers using stratified k-fold CV.
    Returns dict with scores for each classifier.
    """
    print(f"\n🤖 Running {cv_folds}-fold cross-validation …")
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    classifiers = {
        "LDA": Pipeline([("scaler", StandardScaler()), ("clf", LDA())]),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()),
                               ("clf", SVC(kernel="rbf", C=1.0, gamma="scale"))]),
    }

    results = {}
    for name, pipe in classifiers.items():
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
        results[name] = scores
        print(f"   {name:12s}  acc = {scores.mean():.3f} ± {scores.std():.3f}")

    return results


# ── 6. VISUALISE ──────────────────────────────────────────────────────────────

def plot_results(results: dict, subject: int) -> None:
    """Box-plot of cross-validation accuracy for each classifier."""
    fig, ax = plt.subplots(figsize=(6, 4))

    names  = list(results.keys())
    scores = [results[n] for n in names]

    bp = ax.boxplot(scores, patch_artist=True, widths=0.4)
    colors = ["#4C72B0", "#DD8452"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticklabels(names, fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"Motor Imagery Classification — Subject {subject:02d}", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"eeg_results_subject{subject:02d}.png", dpi=150)
    print(f"\n📊 Plot saved → eeg_results_subject{subject:02d}.png")
    plt.show()


def plot_erds(epochs: mne.Epochs, labels: np.ndarray) -> None:
    """
    Quick ERD/ERS plot: mean band power over time for C3 & C4
    (canonical motor imagery channels).
    """
    sfreq = epochs.info["sfreq"]
    times = epochs.times
    data  = epochs.get_data()  # (n_epochs, n_ch, n_times)

    # Find C3 and C4 channel indices (if present)
    ch_names = [c.upper() for c in epochs.ch_names]
    target_ch = ["C3", "C4"]
    ch_idx = []
    for ch in target_ch:
        if ch in ch_names:
            ch_idx.append(ch_names.index(ch))

    if not ch_idx:
        print("⚠️  C3/C4 not found — skipping ERD/ERS plot.")
        return

    fig, axes = plt.subplots(1, len(ch_idx), figsize=(10, 4), sharey=True)
    if len(ch_idx) == 1:
        axes = [axes]

    from scipy.signal import welch
    window = int(sfreq * 0.5)

    for ax, idx in zip(axes, ch_idx):
        for cls, label, color in [(0, "Left hand", "#4C72B0"),
                                   (1, "Right hand", "#DD8452")]:
            subset = data[labels == cls, idx, :]   # (n_trials, n_times)
            # Running band power proxy: squared amplitude envelope
            from scipy.signal import hilbert
            analytic  = hilbert(subset, axis=-1)
            amplitude = np.abs(analytic) ** 2
            mean_amp  = amplitude.mean(axis=0)
            std_amp   = amplitude.std(axis=0) / np.sqrt(len(subset))
            ax.plot(times, mean_amp, label=label, color=color)
            ax.fill_between(times,
                            mean_amp - std_amp,
                            mean_amp + std_amp,
                            alpha=0.25, color=color)

        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.set_title(epochs.ch_names[idx])
        ax.set_xlabel("Time (s)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Signal power (a.u.)")
    fig.suptitle("ERD/ERS — Motor Imagery Channels", fontsize=13)
    plt.tight_layout()
    plt.savefig("eeg_erds.png", dpi=150)
    print("📊 ERD/ERS plot saved → eeg_erds.png")
    plt.show()


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SUBJECT   = 1     # change to any subject 1–109
    CV_FOLDS  = 5

    raw              = load_physionet(subject=SUBJECT)
    raw              = preprocess(raw)
    epochs, labels   = make_epochs(raw)
    X                = extract_features(epochs)
    results          = classify(X, labels, cv_folds=CV_FOLDS)

    plot_results(results, subject=SUBJECT)
    plot_erds(epochs, labels)

    print("\n✅ Done!")
