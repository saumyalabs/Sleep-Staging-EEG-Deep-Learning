# Sleep-Staging-EEG-Deep-Learning
Automatic sleep staging from EEG using deep learning (LSTM) — classifies Wake, N1, N2, N3, REM from Sleep-EDF. Explores link between poor sleep and mental health.
# Automatic Sleep Staging from EEG using Deep Learning

### And Its Link to Mental Health

**Author:** Saumya — MSc Bioinformatics
**Dataset:** Sleep-EDF, PhysioNet (Open Dataset)
**Tools:** Python, MNE-Python, Scikit-learn, LSTM (TensorFlow/Keras)
**Status:** In Progress — Day 1: Data Exploration Done

---

## 1. What Is This Project?

Every night, our brain goes through 5 stages: **Wake, N1, N2, N3 (Deep), REM (Dreaming)**.
Doctors need to know how much time we spend in each stage to diagnose insomnia, sleep apnea, and depression risk.

Currently, a sleep technician watches 8 hours of EEG and scores every 30 seconds by hand. It takes 2-3 hours per patient, is expensive, and two technicians often disagree.

**This project asks: Can a machine learn to do this automatically, in 2 minutes, with accuracy close to a human?**

## 2. Research Gap

1. Manual scoring is slow — hospitals have 3-month waiting lists for sleep studies.
2. N1 stage is almost never detected — it is only 5% of the night and looks like Wake. Most AI models fail on N1.
3. Models don't generalise — a model trained on one hospital fails on another hospital's data.
4. Sleep and mental health link is ignored — poor sleep is an early sign of depression, but sleep models are not connected to mental health prediction yet.

## 3. Hypothesis

> If we train a deep learning model (LSTM) on EEG signals cut into 30-second epochs, then it can classify the 5 sleep stages with accuracy close to a human expert, and it will be faster and more consistent.

LSTM is used because sleep is a sequence — what happened in the previous 30 seconds affects the next 30 seconds. LSTM remembers sequence.

## 4. Real-Life Impact

- **For people with insomnia:** Instead of waiting 3 months for a report, they get it the same day. Faster treatment.
- **For mental health:** Poor sleep (low REM + fragmented sleep) is often the first sign of depression. Early flagging can lead to early check-up.
- **For doctors:** Saves 2-3 hours per patient, can see 3x more patients.
- **For future:** This model can one day go into a home headband, so rural areas without a sleep lab can still get a diagnosis.

## 5. Dataset

**Sleep-EDF from PhysioNet:** https://physionet.org/content/sleep-edfx/1.0.0/

- Started with 2 subjects for exploration: `SC4001`, `SC4002`
- Will expand to 10-20 subjects for final model
- Each subject has: `PSG.edf` (EEG signals) + `Hypnogram.edf` (expert labels)
- Sleep scored in 30-sec epochs: Wake, 1, 2, 3, 4, R, M

## 6. How To Run (Google Colab)

```python
# Step 1: Install
!pip install mne

# Step 2: Load one night
import mne
raw = mne.io.read_raw_edf('SC4001E0-PSG.edf', preload=True)
raw.plot(duration=30, n_channels=2)

# Step 3: Preprocessing
raw.filter(0.5, 30) # Bandpass filter
# Cut into 30-sec epochs, assign label from hypnogram
