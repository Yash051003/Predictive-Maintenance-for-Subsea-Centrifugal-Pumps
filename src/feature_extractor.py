"""
feature_extractor.py
---------------------
Extracts frequency-domain and statistical features from motor current signals
for use in MCSA-based fault detection.

Features extracted:
  - FFT spectrum (frequency vs magnitude)
  - THD  – Total Harmonic Distortion
  - Sideband Energy Ratio (SER) – for bearing & rotor faults
  - RMS, Kurtosis, Crest Factor (time-domain)
  - Peak frequency magnitudes at known fault harmonics
"""

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.signal import welch
import pandas as pd


# ─────────────────────────────────────────────────────────
# 1.  FFT + Spectrum
# ─────────────────────────────────────────────────────────

def compute_fft(signal: np.ndarray, fs: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute single-sided FFT magnitude spectrum.

    Returns
    -------
    freqs : np.ndarray  – frequency bins (Hz)
    mags  : np.ndarray  – magnitude (normalised)
    """
    n     = len(signal)
    fft_c = np.fft.rfft(signal * np.hanning(n))     # Hanning window
    mags  = (2 / n) * np.abs(fft_c)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, mags


def get_magnitude_at(freqs: np.ndarray, mags: np.ndarray, target_hz: float,
                     tol_hz: float = 1.5) -> float:
    """Return the peak magnitude within ±tol_hz of target_hz."""
    mask = np.abs(freqs - target_hz) <= tol_hz
    return float(np.max(mags[mask])) if mask.any() else 0.0


# ─────────────────────────────────────────────────────────
# 2.  Total Harmonic Distortion (THD)
# ─────────────────────────────────────────────────────────

def compute_thd(freqs: np.ndarray, mags: np.ndarray,
                f1: float = 50.0, n_harmonics: int = 7) -> float:
    """
    THD = sqrt(sum(V_n^2)) / V1  for harmonics n = 2..N

    Parameters
    ----------
    freqs, mags : FFT output from compute_fft()
    f1          : fundamental frequency (Hz)
    n_harmonics : number of harmonics to include

    Returns
    -------
    thd : float  (0.0 = pure sine, >0.1 suggests distortion)
    """
    v1 = get_magnitude_at(freqs, mags, f1)
    if v1 == 0:
        return 0.0
    harmonic_power = sum(
        get_magnitude_at(freqs, mags, n * f1) ** 2
        for n in range(2, n_harmonics + 1)
    )
    return float(np.sqrt(harmonic_power) / v1)


# ─────────────────────────────────────────────────────────
# 3.  Sideband Energy Ratio (SER)
#     Used specifically for bearing and rotor bar faults
# ─────────────────────────────────────────────────────────

def compute_sideband_energy_ratio(freqs: np.ndarray, mags: np.ndarray,
                                   f_center: float, f_fault: float,
                                   n_sidebands: int = 3) -> float:
    """
    SER = sum of sideband magnitudes / fundamental magnitude.
    A rising SER over time indicates growing fault.

    Parameters
    ----------
    f_center  : carrier frequency (e.g. supply freq 50 Hz)
    f_fault   : fault frequency (e.g. BPFO)
    """
    center_mag = get_magnitude_at(freqs, mags, f_center)
    if center_mag == 0:
        return 0.0

    sideband_energy = 0.0
    for k in range(1, n_sidebands + 1):
        sideband_energy += get_magnitude_at(freqs, mags, f_center + k * f_fault)
        sideband_energy += get_magnitude_at(freqs, mags, f_center - k * f_fault)

    return float(sideband_energy / center_mag)


# ─────────────────────────────────────────────────────────
# 4.  Time-domain statistical features
# ─────────────────────────────────────────────────────────

def compute_time_features(signal: np.ndarray) -> dict:
    """
    Compute time-domain statistical indicators.

    Returns dict with:
      rms, peak, crest_factor, kurtosis, skewness, std
    """
    rms    = float(np.sqrt(np.mean(signal ** 2)))
    peak   = float(np.max(np.abs(signal)))
    cf     = peak / rms if rms > 0 else 0.0
    kurt   = float(scipy_kurtosis(signal, fisher=False))   # excess=False → =3 for Gaussian
    skew   = float(np.mean(((signal - signal.mean()) / signal.std()) ** 3))
    std    = float(np.std(signal))

    return {
        "rms":          rms,
        "peak":         peak,
        "crest_factor": cf,
        "kurtosis":     kurt,
        "skewness":     skew,
        "std":          std,
    }


# ─────────────────────────────────────────────────────────
# 5.  Power Spectral Density (Welch method)
# ─────────────────────────────────────────────────────────

def compute_psd(signal: np.ndarray, fs: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """Returns PSD using Welch's method (better for noisy signals)."""
    freqs, psd = welch(signal, fs=fs, nperseg=1024)
    return freqs, psd


# ─────────────────────────────────────────────────────────
# 6.  Master feature extraction pipeline
# ─────────────────────────────────────────────────────────

def extract_all_features(signal: np.ndarray,
                          label: str = "unknown",
                          fs: int = 10_000,
                          rpm: int = 2950,
                          f1: float = 50.0,
                          bearing_balls: int = 9) -> dict:
    """
    Run the full feature extraction pipeline on one signal.

    Returns a flat dict suitable for adding as one row in a DataFrame.
    """
    freqs, mags = compute_fft(signal, fs)
    f_r  = rpm / 60
    bpfo = (bearing_balls / 2) * f_r * (1 - 0.4)   # simplified BPFO
    slip = 0.017
    f_rb = f1 + 2 * slip * f1                       # first rotor sideband

    features = {"label": label}

    # --- FFT peaks at key frequencies ---
    for n in [1, 2, 3, 5]:
        features[f"mag_{n}x_f1"]  = get_magnitude_at(freqs, mags, n * f1)
    features["mag_1x_fr"]         = get_magnitude_at(freqs, mags, f_r)
    features["mag_2x_fr"]         = get_magnitude_at(freqs, mags, 2 * f_r)
    features["mag_bpfo"]          = get_magnitude_at(freqs, mags, bpfo)
    features["mag_rotor_sb"]      = get_magnitude_at(freqs, mags, f_rb)

    # --- Harmonic distortion ---
    features["thd"]               = compute_thd(freqs, mags, f1)

    # --- Sideband ratios ---
    features["ser_bearing"]       = compute_sideband_energy_ratio(freqs, mags, f1, bpfo)
    features["ser_rotor"]         = compute_sideband_energy_ratio(freqs, mags, f1, 2 * slip * f1)

    # --- Time-domain stats ---
    features.update(compute_time_features(signal))

    return features


def build_feature_dataset(signal_dict: dict, **kwargs) -> pd.DataFrame:
    """
    Build a labelled feature DataFrame from a dict of {label: signal}.

    Example
    -------
    >>> df = build_feature_dataset({
    ...     "healthy":  healthy_signal,
    ...     "bearing":  bearing_signal,
    ...     "rotor":    rotor_signal,
    ... })
    """
    rows = [extract_all_features(sig, label=lbl, **kwargs)
            for lbl, sig in signal_dict.items()]
    return pd.DataFrame(rows).set_index("label")


# ─────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    from signal_simulator import generate_healthy, generate_bearing_fault, \
                                  generate_rotor_fault, generate_imbalance_fault

    _, h  = generate_healthy()
    _, b  = generate_bearing_fault(0.20)
    _, r  = generate_rotor_fault(0.20)
    _, im = generate_imbalance_fault(0.18)

    df = build_feature_dataset({"healthy": h, "bearing": b,
                                 "rotor": r, "imbalance": im})
    print(df.T.to_string())
    df.T.to_csv("../results/feature_table.csv")
    print("✅  feature_extractor.py — feature table saved.")
