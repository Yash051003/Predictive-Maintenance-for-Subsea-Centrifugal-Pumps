"""
signal_simulator.py
--------------------
Simulates VFD motor current signals for a subsea centrifugal pump.
Injects bearing wear, rotor bar failure, and imbalance faults using
Motor Current Signature Analysis (MCSA) principles.

Reference: Bearing fault frequencies follow the BPFO/BPFI equations
based on geometry; rotor bar faults appear as sidebands at:
  f_rb = f_supply ± k * (f_supply / pole_pairs)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import butter, filtfilt


# ─────────────────────────────────────────────
# PUMP / MOTOR PARAMETERS  (Baker Hughes-style)
# ─────────────────────────────────────────────
PARAMS = {
    "fs": 10_000,          # Sampling frequency (Hz)
    "duration": 2.0,       # Signal duration (s)
    "supply_freq": 50,     # VFD supply frequency (Hz)
    "rpm": 2950,           # Motor speed (RPM)
    "pole_pairs": 1,       # Motor pole pairs
    "bearing_balls": 9,    # Number of rolling elements
    "bearing_angle": 0,    # Contact angle (degrees) – 0 = simplified
    "noise_level": 0.05,   # White noise amplitude
}


def _time_vector(params: dict) -> np.ndarray:
    """Return a time vector based on sampling parameters."""
    n_samples = int(params["fs"] * params["duration"])
    return np.linspace(0, params["duration"], n_samples, endpoint=False)


def _bearing_fault_freq(params: dict, fault: str = "outer") -> float:
    """
    Calculate bearing fault frequency (simplified BPFO / BPFI).
    BPFO = (Nb/2) * f_r * (1 - Bd/Pd * cos(phi))
    Here we use a simplified ratio for demonstration.
    """
    f_r = params["rpm"] / 60          # Shaft frequency (Hz)
    Nb  = params["bearing_balls"]
    ratio = 0.4                        # Bd/Pd * cos(phi) ≈ 0.4 typical
    if fault == "outer":
        return (Nb / 2) * f_r * (1 - ratio)   # BPFO
    else:
        return (Nb / 2) * f_r * (1 + ratio)   # BPFI


def generate_healthy(params: dict = PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """
    Healthy motor current: fundamental + low harmonics + noise.
    i(t) = I1*sin(2π*f1*t) + I3*sin(2π*3f1*t) + I5*sin(2π*5f1*t) + noise
    """
    t  = _time_vector(params)
    f1 = params["supply_freq"]

    current = (
        1.00 * np.sin(2 * np.pi * f1 * t)          # Fundamental
      + 0.05 * np.sin(2 * np.pi * 3 * f1 * t)      # 3rd harmonic
      + 0.03 * np.sin(2 * np.pi * 5 * f1 * t)      # 5th harmonic
      + params["noise_level"] * np.random.randn(len(t))
    )
    return t, current


def generate_bearing_fault(severity: float = 0.15,
                            params: dict = PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """
    Bearing outer-race wear: sidebands appear around fundamental
    at ±BPFO and its harmonics.
    severity: amplitude of fault sidebands (0 = healthy, 1 = severe)
    """
    t, current = generate_healthy(params)
    f1   = params["supply_freq"]
    bpfo = _bearing_fault_freq(params, "outer")

    # Add fault sidebands around 1st, 2nd, 3rd harmonic of supply freq
    for n in [1, 2, 3]:
        current += severity * np.sin(2 * np.pi * (n * f1 + bpfo) * t)
        current += severity * np.sin(2 * np.pi * (n * f1 - bpfo) * t)

    # High-frequency impact bursts (periodic impulses from pitting)
    impact_interval = int(params["fs"] / bpfo)
    for k in range(0, len(t), impact_interval):
        width = int(params["fs"] * 0.002)   # 2 ms impulse
        end   = min(k + width, len(t))
        current[k:end] += severity * 2 * np.exp(
            -np.linspace(0, 5, end - k)
        ) * np.sin(2 * np.pi * 1200 * t[k:end])

    return t, current


def generate_rotor_fault(severity: float = 0.20,
                          params: dict = PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """
    Broken rotor bar: sidebands at f1 ± 2*s*f1
    where slip s ≈ 0.017 for a typical induction motor at ~98% speed.
    """
    t, current = generate_healthy(params)
    f1   = params["supply_freq"]
    slip = 1 - (params["rpm"] / (60 * params["supply_freq"] / params["pole_pairs"]))
    slip = max(slip, 0.01)   # clamp

    for k in [1, 2]:
        f_sb = f1 + 2 * k * slip * f1
        f_sb2 = f1 - 2 * k * slip * f1
        current += severity * np.sin(2 * np.pi * f_sb  * t)
        current += severity * np.sin(2 * np.pi * f_sb2 * t)

    return t, current


def generate_imbalance_fault(severity: float = 0.18,
                              params: dict = PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """
    Impeller imbalance: strong component at shaft (1X) frequency
    and elevated 2X.
    """
    t, current = generate_healthy(params)
    f_r = params["rpm"] / 60

    current += severity       * np.sin(2 * np.pi * f_r       * t)   # 1X
    current += severity * 0.4 * np.sin(2 * np.pi * 2 * f_r   * t)   # 2X
    current += severity * 0.15* np.sin(2 * np.pi * 3 * f_r   * t)   # 3X

    return t, current


def add_progressive_degradation(t: np.ndarray,
                                 base_signal: np.ndarray,
                                 fault_fn,
                                 steps: int = 5) -> list[tuple]:
    """
    Simulate gradual fault progression from healthy → severe.
    Returns list of (severity, signal) tuples.
    """
    severities = np.linspace(0.0, 0.30, steps)
    degraded   = []
    for s in severities:
        if s == 0:
            degraded.append((s, base_signal.copy()))
        else:
            _, sig = fault_fn(severity=s)
            degraded.append((s, sig))
    return degraded


# ─────────────────────────────────────────────
# Quick smoke-test when run directly
# ─────────────────────────────────────────────
if __name__ == "__main__":
    t, healthy  = generate_healthy()
    _, bearing  = generate_bearing_fault(0.20)
    _, rotor    = generate_rotor_fault(0.20)
    _, imbalance= generate_imbalance_fault(0.18)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    labels   = ["Healthy", "Bearing Fault (BPFO)", "Rotor Bar Fault", "Imbalance Fault"]
    signals  = [healthy, bearing, rotor, imbalance]
    colors   = ["steelblue", "tomato", "darkorange", "mediumpurple"]

    for ax, sig, lbl, col in zip(axes, signals, labels, colors):
        ax.plot(t[:2000], sig[:2000], color=col, linewidth=0.8)
        ax.set_ylabel("Current (A)", fontsize=9)
        ax.set_title(lbl, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle("Simulated Motor Current Signals – Subsea Pump MCSA", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../results/time_domain_signals.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("✅  signal_simulator.py — all signals generated successfully.")
