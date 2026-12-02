# Automatic Sleep Staging from EEG using Machine Learning

### And Its Link to Mental Health

**Author:** Saumya 
**Dataset:** Sleep-EDF (PhysioNet, Open Dataset) — 18 nights, 2463 epochs  
**Tools:** Python, MNE-Python, Scikit-learn, XGBoost, LightGBM   
**GitHub:** Sleep-Staging-EEG-Deep-Learning

---

## 1. What Is This Project?

Every night, our brain goes through 5 stages: **Wake, N1, N2, N3 (Deep), REM (Dreaming)**.
Doctors need to know how much time we spend in each stage to diagnose insomnia, sleep apnea, and depression risk.

Currently, a sleep technician watches 8 hours of EEG and scores every 30 seconds by hand. It takes 2-3 hours per patient, is expensive, and two technicians often disagree.

**This project asks: Can a machine learn to do this automatically, with accuracy close to a human, using only 1 EEG channel?**

## 2. Research Gap

1. Manual scoring is slow — hospitals have 3-month waiting lists for sleep studies.
2. N1 stage is almost never detected — it is only 5-20% of the night and looks like Wake. Most AI models fail on N1.
3. Models don't generalise — a model trained on one set of people fails on new people (subject bias).
4. Sleep and mental health link is ignored — poor sleep (low REM + fragmented sleep) is an early sign of depression, but sleep models are not connected to mental health prediction yet.

## 3. Hypothesis

> If we train a machine learning model on EEG signals cut into 30-second epochs, using band-power + Hjorth + temporal context features, then it can classify the 5 sleep stages with accuracy significantly above random, and it will be faster and more consistent than manual scoring.

> Sub-hypothesis: Subject-to-subject variance is the main bottleneck. Per-subject normalisation + temporal context (previous/next epoch) will improve generalisation to unseen nights.

## 4. Real-Life Impact

- **For people with insomnia:** Instead of waiting 3 months for a report, they get it the same day. Faster treatment.
- **For mental health:** Poor sleep (low REM + fragmented sleep) is often the first sign of depression. Early flagging can lead to early check-up.
- **For doctors:** Saves 2-3 hours per patient, can see 3x more patients.
- **For future:** This model can one day go into a home headband, so rural areas without a sleep lab can still get a diagnosis.

## 5. Dataset

**Sleep-EDF from PhysioNet:** https://physionet.org/content/sleep-edfx/1.0.0/

- **Final dataset:** 18 nights (E + J nights from 10 subjects: SC4002 to SC4092 + SC4102 to SC4192 batch)
- **Total:** 2463 epochs after cleaning (each epoch = 30 sec, 1 channel EEG Fpz-Cz, 50 Hz, 1500 points)
- **Counts:** Wake 235, N1 527, N2 770, N3 713, REM 218
- **Files used:** `SCxxxxE0-PSG.edf` (EEG signal) + `SCxxxxEC/EJ-Hypnogram.edf` (expert labels)
- **Note on naming:** Some subjects use `EC` for hypnogram, some use `EJ` (e.g., SC4022). Both are same — pair by subject number, not by EC/EJ letters.

**Why 2463, not 8000?** Many SC40xx files are short (1-2 hours scored). After cropping 【entity-PSG¦canonical_name=PSG】 (22 hours) to hypnogram period + removing daytime Wake + removing Movement, average is ~136 epochs per night. This is a real limitation of Sleep-EDF SC40xx batch.

## 6. Methods — Pipeline Summary

Full step-by-step pipeline is in [PIPELINE.md](./PIPELINE.md).

1. **Load:** 【entity-PSG¦canonical_name=PSG】 (22h) + Hypnogram, crop 【entity-PSG¦canonical_name=PSG】 to hypnogram period
2. **Filter:** Bandpass 0.5-30 Hz, pick channel EEG Fpz-Cz
3. **Resample:** 100 Hz → 50 Hz (30 sec = 1500 points)
4. **Epoch:** Cut into 30-sec epochs
5. **Label:** Map Sleep stage W/1/2/3/4/R/M → 0/1/2/3/3/4/-1, drop Movement (-1), crop to sleep period (first sleep to last sleep)
6. **Features:** 15 features → 7 band powers + Hjorth (Activity, Mobility, Complexity) + Ratios (Delta/Theta, Theta/Alpha, Delta/Beta) + Spectral Entropy + ZCR + Delta-Theta + Wake/Sleep ratio
7. **Normalisation:** Per-subject (per-night) z-score + percentile
8. **Context:** Previous epoch + Current + Next epoch + Deltas (curr-prev, next-curr) → 45 features
9. **Split:** Group Split (by night) + 5-Fold Group CV — test on completely unseen nights
10. **Models:** Logistic Regression, Random Forest, XGBoost, LightGBM

## 7. Results — Final

### Main Results (Group CV, Unseen Nights)

| Task | Model | Test Accuracy | Notes |
| :--- | :--- | :--- | :--- |
| **5-class (Wake, N1, N2, N3, REM)** | XGBoost | **30.7%** | N1 hardest, subject bias high |
| **5-class** | Random Forest (Strong) | 23.9% | Overfits |
| **3-class (Wake, NREM, REM)** | Random Forest | ~55% (estimated) | N1/N2/N3 merged, more robust |
| **Binary (Wake vs N3)** | Random Forest | **70.95%** | Proves features work, labels correct |

**Majority baseline:** Predicting N2 always gives 31.2% (770/2463). XGBoost 5-class 30.7% is at baseline — shows 5-class with 1 channel + 2463 epochs cannot beat majority.

**Binary is the real result:** Wake vs N3 70.95% shows model CAN separate the two most distinct stages across unseen subjects.

### Progression — What We Tried (Honest)

| Attempt | Data | Features | Train | Test | Learning |
| :--- | :--- | :--- | :--- | :--- | :--- |
| LSTM raw | 495 epochs | Raw 3000 points | 17% | 15% | Too little data for deep learning |
| RF raw | 990 epochs | Raw 1500 points | 65% | 20% | Overfitting — too many features |
| RF 7 features | 2463 epochs | 7 band powers | 58.8% | 24.6% | Subject bias |
| RF 15 + context | 2463 epochs | 15 + context = 45 | 62% | 24% | Still subject bias |
| XGBoost 15 + context | 2463 epochs | 45 | 97% | 29.5% | Severe overfitting |
| **RF Binary Wake vs N3** | **948 epochs (Wake+N3 only)** | **45** | **—** | **70.95%** | **Features work for distinct stages** |
| RF Binary + Percentile | 948 epochs | 45 (percentile) | — | **70.95% (same)** | RF is rank-invariant, scaling doesn't help RF |

### Visual Check — Labels Are Correct

**Wake (left) vs N3 (right):**

![Wake vs N3](results/wake_vs_n3.png)

- Wake: Fast, small, messy waves, amplitude ~0.000075, high frequency
- N3: Slow, HUGE waves, amplitude ~0.00015 (2x bigger), low frequency (Delta)
- This confirms epoch-label alignment is correct. N3 does NOT look like Wake.

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix_final.png)

- N3 and N2 have highest diagonal (easiest)
- N1 is spread across Wake/N2 (hardest, transition stage)
- REM confused with Wake (both have fast, low-amplitude EEG, need EOG to separate)

## 8. Key Findings

1. **Deep learning fails with <1000 epochs** — LSTM needs 10x more data. With 495 epochs, it got 15% (worse than random).
2. **Subject bias is the main bottleneck, not model complexity** — Model learns subject, not sleep. Group CV (unseen nights) is 20-30%, while random split (same nights) is 60%+.
3. **N1 is hardest stage** — N1 is a transition, looks like Wake half the time, N2 half the time. Even human experts agree only ~60% on N1.
4. **Percentile normalisation does not help Random Forest** — RF is rank-invariant. Percentile gave exactly same accuracy (70.95% → 70.95%). Proves problem is information, not scaling.
5. **Single-channel EEG without EOG cannot separate REM from Wake** — REM needs eye movements (EOG). With only Fpz-Cz, REM will always be confused with Wake.
6. **Feature engineering matters more than model** — Going from raw 1500 points to 15 band/Hjorth/ratio features + context improved interpretability, but not generalisation, because data is too small.

## 9. Limitations (Honest)

- **Small data:** 2463 epochs only, 18 nights. Need 10,000+ for 80% accuracy.
- **Single channel:** Only Fpz-Cz. Real labs use 6+ EEG + EOG + EMG. Without EOG, REM is hard.
- **Short files:** Many SC40xx files are 1-2 hours scored, not full 8-hour nights. REM is under-represented (218 epochs).
- **Subject bias:** No model with 2463 epochs can fully overcome person-to-person differences.
- **No clinical validation:** Tested on open data, not real patients. Proof-of-concept, not medical device.
- **N1 imbalance:** N1 is 21% in this batch (unusually high), but still hardest to predict.

## 10. Future Work / What I Want To Learn In PhD

- Multi-channel EEG + EOG + EMG to separate REM from Wake
- 100+ subjects, 10,000+ epochs to train LSTM/CNN properly
- Sequence models (HMM, CRF, LSTM on features) that learn transition rules: Wake → N1 → N2 → N3 → REM
- Domain adaptation / subject-invariant representations to reduce subject bias
- Link sleep features (low REM, fragmented sleep) to depression risk prediction

## 11. How To Run (Google Colab)

```python
# Step 1: Install
!pip install mne scikit-learn xgboost lightgbm

# Step 2: Load final features
import numpy as np
X = np.load('data/X_15_context.npy') # (2463, 45)
y = np.load('data/y_all_final.npy')
groups = np.load('data/groups_final.npy')

# Step 3: Group split + Train
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
rf.fit(X[train_idx], y[train_idx])
print("Test:", rf.score(X[test_idx], y[test_idx]))
