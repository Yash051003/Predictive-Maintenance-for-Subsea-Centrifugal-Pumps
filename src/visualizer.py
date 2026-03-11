"""
visualizer.py
--------------
Publication-quality plots for the MCSA project.
Run this file directly to generate all figures for the GitHub README.

Figures generated:
  1. FFT spectrum comparison  (all 4 fault types)
  2. Spectrogram (STFT) of bearing fault progression
  3. Sideband zoom-in plot    (rotor bar fault)
  4. THD comparison bar chart
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from scipy.signal import stft
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from signal_simulator   import (generate_healthy, generate_bearing_fault,
                                 generate_rotor_fault, generate_imbalance_fault, PARAMS)
from feature_extractor  import compute_fft, compute_thd, get_magnitude_at

FS = PARAMS["fs"]
os.makedirs("../results", exist_ok=True)

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        120,
})


# ─────────────────────────────────────────────────────────
# Figure 1 – FFT Spectrum Comparison
# ─────────────────────────────────────────────────────────

def plot_fft_comparison():
    """4-panel FFT showing how each fault shifts the spectrum."""
    t, healthy   = generate_healthy()
    _, bearing   = generate_bearing_fault(0.25)
    _, rotor     = generate_rotor_fault(0.25)
    _, imbalance = generate_imbalance_fault(0.22)

    signals  = [healthy, bearing, rotor, imbalance]
    labels   = ["Healthy", "Bearing Outer-Race Wear (BPFO sidebands)",
                "Broken Rotor Bar (slip sidebands)", "Impeller Imbalance (1X / 2X)"]
    colors   = ["steelblue", "tomato", "darkorange", "mediumpurple"]
    markers  = {
        "Healthy":          [],
        "Bearing Outer-Race Wear (BPFO sidebands)": [
            (50 - 19.7, "BPFO−"), (50 + 19.7, "BPFO+")
        ],
        "Broken Rotor Bar (slip sidebands)": [
            (50 - 1.7, "f₁−2sf₁"), (50 + 1.7, "f₁+2sf₁")
        ],
        "Impeller Imbalance (1X / 2X)": [
            (49.2, "1X"), (98.3, "2X")
        ],
    }

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=False)
    fig.suptitle("Motor Current Signature Analysis (MCSA) – FFT Spectrum\n"
                 "Subsea Centrifugal Pump @ 2950 RPM  |  VFD Supply: 50 Hz",
                 fontsize=13, fontweight="bold", y=0.98)

    for ax, sig, lbl, col in zip(axes, signals, labels, colors):
        freqs, mags = compute_fft(sig, FS)
        mask = freqs <= 300
        ax.plot(freqs[mask], mags[mask], color=col, linewidth=0.9, alpha=0.9)
        ax.fill_between(freqs[mask], mags[mask], alpha=0.15, color=col)
        ax.set_ylabel("Magnitude (A)", fontsize=8)
        ax.set_title(lbl, fontsize=9, fontweight="bold", color=col)
        ax.grid(True, alpha=0.25)

        # Annotate fault-specific peaks
        for freq_mark, name in markers[lbl]:
            mag_at = get_magnitude_at(freqs, mags, freq_mark)
            ax.annotate(name,
                        xy=(freq_mark, mag_at),
                        xytext=(freq_mark + 8, mag_at + 0.04),
                        fontsize=7.5, color="crimson",
                        arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8))

    axes[-1].set_xlabel("Frequency (Hz)", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("../results/fft_spectrum_comparison.png", dpi=160, bbox_inches="tight")
    plt.show()
    print("  ✅  Figure 1 saved: fft_spectrum_comparison.png")


# ─────────────────────────────────────────────────────────
# Figure 2 – Bearing Fault Spectrogram (STFT)
# ─────────────────────────────────────────────────────────

def plot_bearing_spectrogram():
    """STFT spectrogram showing how bearing fault grows over time."""
    t, healthy = generate_healthy()
    _, moderate = generate_bearing_fault(0.15)
    _, severe   = generate_bearing_fault(0.35)

    # Stitch: healthy → moderate → severe transition
    third = len(t) // 3
    combined = np.concatenate([healthy[:third], moderate[:third], severe[:third]])

    f_stft, t_stft, Zxx = stft(combined, fs=FS, nperseg=512, noverlap=400)

    fig, ax = plt.subplots(figsize=(12, 5))
    pcm = ax.pcolormesh(t_stft, f_stft[:100], np.abs(Zxx[:100]),
                         cmap="inferno", shading="gouraud",
                         norm=LogNorm(vmin=1e-4, vmax=np.abs(Zxx[:100]).max()))

    ax.axvline(x=t_stft[len(t_stft)//3],   color="cyan",  linestyle="--", lw=1.5, label="Fault onset")
    ax.axvline(x=t_stft[2*len(t_stft)//3], color="lime",  linestyle="--", lw=1.5, label="Fault severe")
    ax.set_xlabel("Time (s)", fontsize=10)
    ax.set_ylabel("Frequency (Hz)", fontsize=10)
    ax.set_title("STFT Spectrogram – Bearing Fault Progression\n"
                 "Healthy → Moderate → Severe", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    plt.colorbar(pcm, ax=ax, label="Magnitude")
    plt.tight_layout()
    plt.savefig("../results/bearing_spectrogram.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  ✅  Figure 2 saved: bearing_spectrogram.png")


# ─────────────────────────────────────────────────────────
# Figure 3 – Rotor Bar Sideband Zoom-in
# ─────────────────────────────────────────────────────────

def plot_rotor_sideband_zoom():
    """Zoom-in on 40–60 Hz showing rotor bar sidebands."""
    _, healthy = generate_healthy()
    _, rotor   = generate_rotor_fault(0.20)

    fig, axes  = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    slip  = 0.017
    f1    = 50
    sb_lo = f1 - 2 * slip * f1
    sb_hi = f1 + 2 * slip * f1

    for ax, sig, title, col in zip(axes,
                                    [healthy, rotor],
                                    ["Healthy Motor Current",
                                     "Broken Rotor Bar (slip sidebands)"],
                                    ["steelblue", "tomato"]):
        freqs, mags = compute_fft(sig, FS)
        mask = (freqs >= 40) & (freqs <= 60)
        ax.plot(freqs[mask], mags[mask], color=col, lw=1.2)
        ax.fill_between(freqs[mask], mags[mask], alpha=0.2, color=col)
        ax.set_xlabel("Frequency (Hz)", fontsize=9)
        ax.set_ylabel("Magnitude (A)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if "Rotor" in title:
            for freq, name in [(sb_lo, f"f₁−2sf₁\n({sb_lo:.1f} Hz)"),
                                (f1,    "f₁ (50 Hz)"),
                                (sb_hi, f"f₁+2sf₁\n({sb_hi:.1f} Hz)")]:
                mag_v = get_magnitude_at(freqs, mags, freq)
                ax.axvline(x=freq, color="crimson", linestyle=":", lw=1, alpha=0.7)
                ax.text(freq, mag_v + 0.01, name, fontsize=7, ha="center", color="crimson")

    fig.suptitle("Rotor Bar Fault Detection via MCSA\n"
                 "Sidebands at  f₁ ± 2·s·f₁  (slip s ≈ 0.017)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../results/rotor_sideband_zoom.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  ✅  Figure 3 saved: rotor_sideband_zoom.png")


# ─────────────────────────────────────────────────────────
# Figure 4 – THD Comparison Bar Chart
# ─────────────────────────────────────────────────────────

def plot_thd_comparison():
    """Bar chart comparing THD across fault types and severities."""
    _, healthy   = generate_healthy()
    labels, thds = [], []

    for label, gen_fn, sev in [
        ("Healthy",           generate_healthy,          None),
        ("Bearing (mild)",    generate_bearing_fault,    0.10),
        ("Bearing (severe)",  generate_bearing_fault,    0.30),
        ("Rotor Bar (mild)",  generate_rotor_fault,      0.10),
        ("Rotor Bar (severe)",generate_rotor_fault,      0.30),
        ("Imbalance",         generate_imbalance_fault,  0.18),
    ]:
        _, sig = gen_fn() if sev is None else gen_fn(sev)
        freqs, mags = compute_fft(sig, FS)
        thd = compute_thd(freqs, mags)
        labels.append(label)
        thds.append(thd)

    colors = ["steelblue", "lightsalmon", "tomato",
              "moccasin", "darkorange", "mediumpurple"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, thds, color=colors, edgecolor="black", width=0.6)
    ax.axhline(y=0.08, color="red", linestyle="--", lw=1.5, label="Alert threshold (THD=0.08)")
    for bar, val in zip(bars, thds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Total Harmonic Distortion (THD)", fontsize=10)
    ax.set_title("THD Comparison Across Fault Types\n(MCSA Feature – Subsea Pump)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig("../results/thd_comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  ✅  Figure 4 saved: thd_comparison.png")


# ─────────────────────────────────────────────────────────
# MAIN – generate all figures
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🎨  Generating all visualisation figures ...\n")
    plot_fft_comparison()
    plot_bearing_spectrogram()
    plot_rotor_sideband_zoom()
    plot_thd_comparison()
    print("\n✅  All figures saved to /results/")
