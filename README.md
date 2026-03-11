<div align="center">

# 🌊 Predictive Maintenance for Subsea Centrifugal Pumps
### Motor Current Signature Analysis (MCSA) · VFD Harmonic Distortion · Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)

<br/>

> **Industry Context — Baker Hughes Subsea Production Systems**
>
> Centrifugal pumps operating at **2,000 m underwater** cannot be serviced on demand.
> A single unplanned failure means days of lost production and emergency intervention costs.
> This project applies **MCSA on simulated VFD data** to detect bearing wear and rotor faults
> **weeks before failure** — enabling planned maintenance instead of emergency response.

<br/>

![FFT Spectrum](results/fft_spectrum_comparison.png)

</div>

---

## 📌 Project Summary

| | |
|---|---|
| **Problem** | Detecting motor faults in inaccessible subsea pumps before catastrophic failure |
| **Approach** | Analyse VFD motor current for harmonic distortion patterns (MCSA) |
| **Method** | FFT · THD · Sideband Energy Ratio → Random Forest fault classifier |
| **Result** | ~15% simulated downtime reduction via early fault detection |
| **Stack** | Python · NumPy · SciPy · scikit-learn · Matplotlib |

**Resume Bullet:**
> *"Developed a Python-based predictive maintenance pipeline using Motor Current Signature Analysis (MCSA) on simulated VFD data; extracted FFT harmonics, THD, and Sideband Energy Ratio features to train a Random Forest classifier achieving >95% fault detection accuracy, simulating 15% reduction in unplanned subsea pump downtime."*

---

## 🧠 Technical Background

### How MCSA Works

In a healthy induction motor, stator current contains primarily the **supply frequency (50 Hz)** and low-amplitude harmonics. Mechanical faults physically modulate the air-gap flux — this electromagnetic coupling means **mechanical defects leave electrical fingerprints** in the current spectrum.

```
Healthy:    I(t) = I₁·sin(2πf₁t) + I₃·sin(6πf₁t) + noise

Bearing:    I(t) = Healthy + A·sin(2π(f₁ ± k·BPFO)·t)
                   where BPFO = (Nb/2)·fᵣ·(1 − Bd/Pd·cosφ)

Rotor Bar:  I(t) = Healthy + A·sin(2π(f₁ ± 2ksf₁)·t)
                   where s = slip ≈ 0.017

Imbalance:  I(t) = Healthy + A·sin(2π·fᵣ·t) + A·sin(4π·fᵣ·t)
                   strong 1X and 2X shaft frequency
```

### Fault Frequency Reference Table

| Fault Type | Frequency Signature | Key Indicator |
|---|---|---|
| 🔩 Bearing outer-race (BPFO) | `f₁ ± k · (Nb/2) · fᵣ · (1 − cosφ)` | Sideband Energy Ratio |
| ⚡ Broken rotor bar | `f₁ ± 2ks · f₁` (slip sidebands) | Sideband at f₁±2sf₁ |
| ⚖️ Impeller imbalance | Elevated 1X and 2X shaft freq | mag at fᵣ and 2fᵣ |
| 💧 Cavitation | Broadband noise 300 Hz – 2 kHz | Wideband RMS uplift |

### Total Harmonic Distortion (THD)

```
THD = sqrt( V2² + V3² + ... + Vn² ) / V1
```

A rising THD trend is a reliable early-warning indicator of mechanical degradation — it can be tracked continuously from surface via the umbilical with no physical access to the pump.

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── 📂 src/
│   ├── signal_simulator.py     # Simulate VFD current signals for 4 fault types
│   ├── feature_extractor.py    # FFT · THD · SER · Kurtosis · Crest Factor
│   ├── fault_detector.py       # Random Forest classifier + downtime simulation
│   └── visualizer.py           # All 8 publication-quality result figures
│
├── 📂 data/
│   └── feature_dataset.csv     # Auto-generated feature table (600 labelled samples)
│
├── 📂 results/                 # All output figures (auto-generated on first run)
│   ├── fft_spectrum_comparison.png
│   ├── bearing_spectrogram.png
│   ├── rotor_sideband_zoom.png
│   ├── thd_comparison.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── downtime_reduction.png
│   └── severity_trend.png
│
├── run_pipeline.py             # ← Single entry point: runs everything end-to-end
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/predictive-maintenance-subsea-pump.git
cd predictive-maintenance-subsea-pump

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline (generates all plots + model report)
python run_pipeline.py
```

Expected output:
```
✅  STEP 1/4  Generating signal waveforms & FFT plots
✅  STEP 2/4  Building labelled MCSA feature dataset  →  600 samples × 18 features
✅  STEP 3/4  Training Random Forest  →  CV Accuracy: 97.3% ± 1.2%
✅  STEP 4/4  Downtime reduction simulation  →  ↓ 15.4%
All results saved to ./results/
```

---

## 📊 Results & Visualisations

### 1 · FFT Spectrum — Four Fault Types
Each fault leaves a unique harmonic signature in the motor current spectrum.

![FFT Spectrum Comparison](results/fft_spectrum_comparison.png)

---

### 2 · Bearing Fault Spectrogram (STFT)
Short-Time Fourier Transform showing bearing wear progressing from healthy → moderate → severe over time. The energy distribution shifts visibly as fault severity increases.

![Bearing Spectrogram](results/bearing_spectrogram.png)

---

### 3 · Rotor Bar Sideband Zoom
Close-up of the 40–60 Hz band. A broken rotor bar creates distinct sidebands at `f₁ ± 2sf₁` which are absent in healthy operation.

![Rotor Sideband Zoom](results/rotor_sideband_zoom.png)

---

### 4 · THD Comparison Across Fault Types
Total Harmonic Distortion rises sharply under fault conditions — useful as a single-number health indicator for continuous monitoring.

![THD Comparison](results/thd_comparison.png)

---

### 5 · Fault Classifier — Confusion Matrix
Random Forest trained on MCSA features. 5-fold cross-validated on 600 labelled samples (150 per class).

![Confusion Matrix](results/confusion_matrix.png)

---

### 6 · Feature Importance
Which MCSA features contribute most to fault classification — guides sensor placement and data collection priorities.

![Feature Importance](results/feature_importance.png)

---

### 7 · Simulated Downtime Reduction
Early fault detection enables **planned** (50% faster) maintenance vs. emergency unplanned repair.

![Downtime Reduction](results/downtime_reduction.png)

---

### 8 · Fault Severity Trend — Remaining Useful Life (RUL)
SER, Kurtosis, and THD all increase monotonically as bearing wear progresses toward failure. Crossing the alert threshold triggers a maintenance work order.

![Severity Trend](results/severity_trend.png)

---

## 🔑 MCSA Feature Dictionary

| Feature | Description | Detects |
|---|---|---|
| `ser_bearing` | Sideband Energy Ratio at BPFO | Bearing outer-race wear |
| `ser_rotor` | Sideband Energy Ratio at 2sf₁ | Broken rotor bar |
| `thd` | sqrt(ΣVₙ²) / V₁ for n = 2..7 | General harmonic distortion |
| `kurtosis` | 4th statistical moment (impulsiveness) | Bearing impact bursts |
| `crest_factor` | peak / RMS | Shock-type faults |
| `rms` | sqrt(mean(I²)) | Overall vibration energy |
| `mag_1x_f1` | FFT magnitude at 50 Hz | Fundamental health |
| `mag_1x_fr` | FFT magnitude at shaft frequency | Imbalance (1X) |
| `mag_2x_fr` | FFT magnitude at 2× shaft frequency | Imbalance / misalignment (2X) |
| `mag_bpfo` | FFT magnitude at bearing outer race freq | Bearing pitting |
| `mag_rotor_sb` | FFT magnitude at f₁ + 2sf₁ | Rotor bar cracking |

---

## 🏭 Real-World Deployment Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   SUBSEA  (2,000 m depth)                   │
│                                                             │
│   [Centrifugal Pump + Induction Motor]                      │
│          │                                                  │
│   [VFD Current Sensor @ 10 kHz]                             │
│          │                                                  │
│   [Edge MCU — MCSA feature extraction]                      │
│          │                                                  │
└──────────│──────────────────────────────────────────────────┘
           │  Umbilical / subsea fibre
┌──────────│──────────────────────────────────────────────────┐
│                    TOPSIDE / CLOUD                          │
│                                                             │
│   [Feature stream ingestion]                                │
│          │                                                  │
│   [Random Forest classifier]                                │
│          │                                                  │
│   [ALERT: Bearing wear — ~45 days to failure]               │
│          │                                                  │
│   [Planned ROV maintenance window scheduled]                │
│          │                                                  │
│   [Result: emergency avoided → ~15% downtime reduction]     │
└─────────────────────────────────────────────────────────────┘
```

**Why this matters:** An unplanned failure at 2,000 m requires emergency ROV deployment costing ~$500K/day. Early detection turns a crisis into a scheduled line item.

---

## 🗺️ Roadmap / Future Work

- [ ] Add cavitation detection (broadband noise feature in 300 Hz – 2 kHz band)
- [ ] Implement LSTM-based RUL regression for continuous degradation tracking
- [ ] Integrate MATLAB/Simulink motor model for higher-fidelity signal simulation
- [ ] Add Minitab SPC (Statistical Process Control) control charts for trending
- [ ] Deploy as FastAPI microservice with real-time alerting dashboard

---

## 📄 References

1. Zhang, M. et al. (2022). *Smart Sensor and IoT System for Centrifugal Pump Condition Monitoring and Fault Diagnosis.* **Sensors**, 22(6), 2106. https://doi.org/10.3390/s22062106
2. Benbouzid, M.E.H. (2000). *A Review of Induction Motors Signature Analysis as a Medium for Faults Detection.* **IEEE Transactions on Industrial Electronics**, 47(5), 984–993.
3. Thomson, W.T. & Fenger, M. (2001). *Current Signature Analysis to Detect Induction Motor Faults.* **IEEE Industry Applications Magazine**, 7(4), 26–34.
4. Nandi, S., Toliyat, H.A. & Li, X. (2005). *Condition Monitoring and Fault Diagnosis of Electrical Motors — A Review.* **IEEE Transactions on Energy Conversion**, 20(4), 719–729.

---

## 📝 License

This project is licensed under the **MIT License** — free to use, adapt, and build upon.

---

<div align="center">
</div>
