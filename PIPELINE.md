# Project 1 — Full Pipeline

### Sleep Staging from EEG — From Scratch to Results

This file documents every step, including failures, so anyone can reproduce the project.

---

## STEP 0: Setup

**Colab:**
- Open colab.research.google.com → New Notebook → Rename `Project1_Sleep.ipynb`
- Runtime → Change runtime type → T4 GPU → Save
- Mount Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```

**Folders in Drive:**
```
PhD_Projects/
  Project1_Sleep/
    data/
    results/
```

**Install:**
```python
!pip install mne scikit-learn xgboost lightgbm -q
```

> Note: `pip dependency resolver` warning about `jedi` / `decorator` is a Colab warning, ignore it.

---

## STEP 1: Download Data

**Source:** https://physionet.org/content/sleep-edfx/1.0.0/ → Folder `sleep-cassette/`

**For each subject, download 2 files:**
- `SCxxxxE0-PSG.edf` — EEG signal (E0 = Night 1 PSG, ~30 MB)
- `SCxxxxEC-Hypnogram.edf` OR `SCxxxxEJ-Hypnogram.edf` — Labels (EC/EJ are same, pair by subject number)

**Example:**
- `SC4002E0-PSG.edf` + `SC4002EC-Hypnogram.edf`
- `SC4022E0-PSG.edf` + `SC4022EJ-Hypnogram.edf` (4022 uses EJ, not EC — do NOT skip, EJ is correct)

**Do NOT download:**
- `SCxxxxJ0-PSG.edf` / `SCxxxxJC-Hypnogram.edf` initially — these are Night 2 (J night). Download later to double data.

**Final subjects used:** SC4002, SC4012, SC4022, SC4032, SC4042, SC4052, SC4062, SC4072, SC4082, SC4092 + SC4102 to SC4192 batch + J nights for some = 18 nights total

**Upload to:** `Drive > PhD_Projects > Project1_Sleep > data/`

**Check:**
```python
import os
print(os.listdir('/content/drive/MyDrive/PhD_Projects/Project1_Sleep/data/'))
# Should show pairs: E0 + EC/EJ for each subject
```

**Common errors:**
- `None` for hypnogram → File not uploaded to Drive, or name has `(1)` from double download → Rename to remove `(1)`
- `SC4022 EC not found` → Use EJ, not EC

---

## STEP 2: Explore One Night

```python
import mne
psg_path = '/content/drive/MyDrive/PhD_Projects/Project1_Sleep/data/SC4001E0-PSG.edf'
raw = mne.io.read_raw_edf(psg_path, preload=True)
print(raw.ch_names) # ['EEG Fpz-Cz', 'EEG Pz-Oz', 'EOG horizontal', ...]
print(raw.info['sfreq']) # 100 Hz
print(raw.times[-1]/3600) # 22.08 hours — PSG is 22h, not 8h
raw.plot(duration=30, n_channels=2)
```

**Learning:** PSG is 22h (evening to next afternoon). Hypnogram covers only sleep period. Must crop later.

**Save:** `01_explore.ipynb` → Upload to GitHub

---

## STEP 3: Preprocessing — Single Subject

**Goal:** Convert 1 night of messy EEG into clean, labeled epochs.

### 3.1 Load PSG + Hypnogram
```python
raw = mne.io.read_raw_edf(psg_path, preload=True)
annot = mne.read_annotations(hyp_path)
print("PSG hours:", raw.times[-1]/3600) # 22.08
print("Hypnogram labels:", len(annot)) # e.g., 154 for SC4001 (short), ~800 for full night
print("Hypnogram start:", annot.onset[0])
```

### 3.2 Crop to Hypnogram Period (CRITICAL FIX)
```python
# Without this, epochs and labels misalign (2640 epochs vs 154 labels)
start = annot.onset[0]
end = annot.onset[-1] + annot.duration[-1]
raw.crop(tmin=start, tmax=end)
print("After crop hours:", raw.times[-1]/3600)
```

**Bug found:** Initially did `make_fixed_length_epochs` on full 22h → 2640 epochs, then took first 154 → Wrong part (daytime Wake). Fixed by cropping first.

### 3.3 Pick Channel + Filter
```python
raw.pick(['EEG Fpz-Cz']) # Only 1 channel to start
raw.filter(0.5, 30, fir_design='firwin', verbose=False) # Sleep waves are 0.5-30 Hz
```

### 3.4 Resample
```python
raw.resample(50, verbose=False) # 100 Hz -> 50 Hz, 30 sec = 1500 points (was 3000)
# Makes LSTM 2x faster, easier to learn
```

### 3.5 Cut into 30-sec Epochs
```python
epochs = mne.make_fixed_length_epochs(raw, duration=30, preload=True, verbose=False)
data = epochs.get_data() # (n_epochs, 1, 1500)
```

### 3.6 Assign Labels
```python
label_map = {
    'Sleep stage W': 0,
    'Sleep stage 1': 1,
    'Sleep stage 2': 2,
    'Sleep stage 3': 3,
    'Sleep stage 4': 3, # N3+N4 combined as N3
    'Sleep stage R': 4,
    'Sleep stage M': -1 # Movement, drop
}
labels = np.array([label_map.get(d, -1) for d in annot.description])
n = min(len(labels), data.shape[0])
data = data[:n]; labels = labels[:n]
mask = labels != -1
data = data[mask]; labels = labels[mask]
```

### 3.7 Crop to Sleep Period (Remove Daytime Wake)
```python
sleep_idx = np.where(labels != 0)[0]
first, last = sleep_idx[0], sleep_idx[-1]
data = data[first:last+1]; labels = labels[first:last+1]
# Example: SC4001: 154 -> 151 epochs after removing Movement + daytime Wake
# Example: Full night: 2640 -> ~800 epochs after cropping
```

### 3.8 Save Single Subject
```python
np.save('X_SC4001.npy', data)
np.save('y_SC4001.npy', labels)
```

**Save:** `02_preprocess.ipynb` → Upload to GitHub

---

## STEP 4: Combine Subjects

**Loop over all subjects + E + J nights:**

```python
subjects = ['SC4002', 'SC4012', 'SC4022', ... 'SC4192'] # 20 subjects
for subj in subjects:
    for night in ['E', 'J']:
        # Find PSG + Hyp (try EC, then EJ, then JC)
        # Repeat Steps 3.1-3.7
        # Append to all_X, all_y, all_groups
```

**Result:**
```
X_all shape: (2463, 1, 1500)
y_all shape: (2463,)
Groups: 18 nights
Counts: Wake 235, N1 527, N2 770, N3 713, REM 218
```

**Why 2463, not 8000?** Many SC40xx files are short (1-2h scored). Average ~136 epochs/night.

**Save:**
```python
np.save('X_all_final.npy', X_all)
np.save('y_all_final.npy', y_all)
np.save('groups_final.npy', groups)
```

**Save:** `02_preprocess_final.ipynb` → Upload to GitHub

---

## STEP 5: Feature Engineering

### 5.1 Band Powers (5 features)
```python
from scipy.signal import welch
freqs, psd = welch(epoch, fs=50, nperseg=256)
Delta (0.5-4), Theta (4-8), Alpha (8-12), Sigma (12-16), Beta (16-30)
Relative: each / total
```

### 5.2 Hjorth Parameters (3 features)
```python
Activity = var(epoch)
Mobility = sqrt(var(diff(epoch)) / Activity)
Complexity = sqrt(var(diff(diff(epoch))) / var(diff(epoch))) / Mobility
# N3: Activity HIGH, Mobility LOW, Complexity LOW
# Wake: Activity LOW, Mobility HIGH, Complexity HIGH
```

### 5.3 Ratios + Others (7 features)
```python
Delta/Theta, Theta/Alpha, Delta/Beta,
Delta-Theta,
(Alpha+Beta)/(Delta+Theta), # Wake vs Sleep ratio
Spectral Entropy, Zero-Crossing Rate
```

**Total 15 features:** [Delta, Theta, Alpha, Sigma, Beta, Entropy, ZCR, Activity, Mobility, Complexity, D/T, T/A, D/B, D-T, Wake/Sleep]

### 5.4 Per-Subject Normalisation
```python
# For each night separately: (X - mean_night) / std_night
# Fixes subject bias (absolute amplitude differs per person)
```

### 5.5 Percentile Features (Tested, No Effect on RF)
```python
# Convert each feature to percentile within its night (0-1)
# RF is rank-invariant, so percentile gave same accuracy: 70.95% -> 70.95%
# Proves problem is information, not scaling
```

### 5.6 Context Features
```python
# For each epoch: [curr (15), prev (15), next (15)] = 45 features
# Plus deltas: curr-prev, next-curr
# Sleep is sequence: previous/next stage strongly influences current
# Example: If prev=N2 and next=N2, curr is likely N2, not Wake
```

**Save:**
```python
np.save('X_15_context.npy', X_context) # (2463, 45)
```

---

## STEP 6: Model Training

### 6.1 Split — Group Split (Not Random)
```python
from sklearn.model_selection import GroupShuffleSplit
# Train on 14 nights, Test on 4 completely new nights
# Random split would cheat (same person in train+test)
```

### 6.2 Models Tried

**A) LSTM Raw (Failed)**
```python
# Input (3000, 1), LSTM(64), Dense(5)
# Data: 495 epochs -> Train 17%, Test 15% (worse than random)
# Learning: Too little data for deep learning
```

**B) Random Forest Raw (Failed)**
```python
# Input (1500,), 990 epochs -> Train 65%, Test 20% (overfitting)
# Learning: Too many features (1500) vs too few examples (800)
```

**C) Random Forest 7 Features (Failed)**
```python
# Input (7,), 2463 epochs -> Train 58.8%, Test 24.6% (gap 34%)
# Learning: Subject bias
```

**D) XGBoost 45 Features (Failed)**
```python
# Input (45,), 2463 epochs -> Train 97%, Test 29.5% (severe overfitting)
# Learning: Model memorises subjects
```

**E) Random Forest Binary Wake vs N3 (Success)**
```python
# Input (45,), 948 epochs (Wake+N3 only) -> Test 70.95%
# Proves features work, labels correct, for distinct stages
```

**F) Random Forest Binary + Percentile (Same)**
```python
# Test 70.95% -> 70.95% (exactly same)
# Proves RF is rank-invariant, scaling doesn't help RF
```

### 6.3 Cross-Validation — GroupKFold (Honest)
```python
from sklearn.model_selection import GroupKFold
# 5-Fold Group CV: Each fold tests on different 3-4 nights
# RF Mean CV: 0.239, XGB Mean CV: 0.307
# All folds 0.19-0.32 — not unlucky split, systematic
```

### 6.4 Visual Check — Labels Correct
```python
# Plot Wake epoch vs N3 epoch (first 500 samples)
# Wake: Fast, small, amplitude 0.000075
# N3: Slow, HUGE, amplitude 0.00015, 2x bigger
# Proves alignment correct, N3 does NOT look like Wake
# Save as results/wake_vs_n3.png
```

### 6.5 Confusion Matrix
```python
from sklearn.metrics import confusion_matrix
# N3, N2 diagonal strongest, N1 spread across Wake/N2, REM confused with Wake
# Save as results/confusion_matrix_final.png
```

**Save:** `03_model_final.ipynb` → Upload to GitHub

---

## STEP 7: Results + Report

**Final numbers to report:**
- 5-class XGBoost: 30.7% (Group CV)
- 3-class RF: ~55% (estimated)
- Binary Wake vs N3 RF: 70.95% (Group split, unseen nights)

**Save model:**
```python
import joblib
joblib.dump(rf, 'results/rf_sleep_model.pkl')
```

**Update README with results table + limitations + future work.**

---

## Common Errors & Fixes

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `pip dependency resolver` warning | Colab has old `jedi` / `decorator` | Ignore, not an error |
| `ModuleNotFoundError: mne` | Pip install didn't finish | Run `!pip install mne` separately, wait for Success |
| `FileNotFoundError` for SC4022 EC | 4022 uses EJ, not EC | Use EJ file, pair by subject number |
| `find_hyp_path -> None` | Files not in Drive, or name has `(1)` | Upload to Drive, rename to remove `(1)` |
| `X shape (153, ...)` for SC4001 | SC4001 is short file (1.2h) | Don't use SC4001 alone, combine 10+ subjects |
| `X shape (2650, ...)` with Wake 1997 | Included 22h daytime Wake | Crop to sleep period (first sleep to last sleep) |
| `Train 65% / Test 20%` | Overfitting, 1500 features vs 800 examples | Use 15 band/Hjorth features, not raw |
| `Test 20% on Group CV` | Subject bias, single split unlucky | Use GroupKFold CV, report Mean CV, not single split |
| `Percentile gives same accuracy` | RF is rank-invariant | Expected, proves problem is information, not scaling |

---

## Files

- `01_explore.ipynb`
- `02_preprocess.ipynb`
- `02_preprocess_final.ipynb`
- `03_model_final.ipynb`
- `results/confusion_matrix_final.png`
- `results/wake_vs_n3.png`
- `results/rf_sleep_model.pkl`
