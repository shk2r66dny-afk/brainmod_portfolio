"""Synthetic multi-channel EEG generation + FFT-based QEEG preprocessing.

Self-contained, dependency-light (NumPy/pandas only) analogue of an EEG/QEEG
front-end pipeline: band-limited synthetic epochs -> FFT bandpass/notch
filtering -> relative band-power (QEEG) feature extraction.

NOTE: This is a research/portfolio PROTOTYPE using synthetic data. It is not
trained or validated on real clinical EEG and must not be read as a claim of
EEG-specific experience -- see README.md / PROJECT_NOTE.md for the honest
scope statement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FS = 256.0
EPOCH_SEC = 4.0
N_SAMPLES = int(FS * EPOCH_SEC)
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}
BAND_NAMES = list(BANDS.keys())
T_EPOCH = np.arange(N_SAMPLES) / FS


def synth_epoch(rng: np.random.Generator, label: int, montage_noise: float = 1.0,
                 line_noise: bool = True) -> np.ndarray:
    """Synthesize one EEG epoch: sum of band-limited oscillations + 1/f
    background + optional 50 Hz line noise + occasional eye-blink artifact.
    `label` (0/1) shifts the theta/beta balance to mimic a QEEG marker
    (elevated theta/beta ratio) so a baseline classifier has real signal to
    find -- purely synthetic, not derived from any real EEG dataset.
    """
    sig = np.zeros(N_SAMPLES)
    band_amp = {"delta": 1.4, "theta": 1.0, "alpha": 1.6, "beta": 0.8, "gamma": 0.4}
    if label == 1:
        band_amp["theta"] *= 1.6
        band_amp["beta"] *= 0.7
    for name, (lo, hi) in BANDS.items():
        f0 = rng.uniform(lo, hi)
        phase = rng.uniform(0, 2 * np.pi)
        sig += band_amp[name] * np.sin(2 * np.pi * f0 * T_EPOCH + phase)
    pink = np.cumsum(rng.normal(0, 1, N_SAMPLES))
    pink -= pink.mean()
    pink /= (np.std(pink) + 1e-9)
    sig += 0.6 * montage_noise * pink                                   # 1/f-like background
    sig += rng.normal(0, 0.35 * montage_noise, N_SAMPLES)               # sensor noise
    if line_noise:
        sig += 0.25 * montage_noise * np.sin(2 * np.pi * 50.0 * T_EPOCH)  # mains hum
    if rng.random() < 0.12:                                              # eye-blink artifact
        centre = rng.integers(N_SAMPLES // 4, 3 * N_SAMPLES // 4)
        width = int(0.25 * FS)
        blink = np.exp(-0.5 * ((np.arange(N_SAMPLES) - centre) / width) ** 2)
        sig += rng.uniform(4, 8) * montage_noise * blink
    return sig


def bandpass_notch(sig: np.ndarray, fs: float = FS, low: float = 0.5,
                    high: float = 45.0, notch: float = 50.0):
    """FFT-domain bandpass + notch filter (frequency-domain masking) -- the
    same Fourier-manipulation logic as a split-operator spectral solver."""
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.fft.rfft(sig)
    mask = (freqs >= low) & (freqs <= high)
    mask &= ~((freqs > notch - 1.5) & (freqs < notch + 1.5))
    return np.fft.irfft(spec * mask, n=n), freqs, spec


def band_powers(sig: np.ndarray, fs: float = FS):
    """FFT periodogram (Welch-style PSD proxy) -> relative QEEG band power."""
    n = len(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig)) ** 2) / n
    full = (freqs >= 0.5) & (freqs <= 45)
    total = np.trapezoid(psd[full], freqs[full])
    rbp = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs <= hi)
        rbp[name] = float(np.trapezoid(psd[m], freqs[m]) / (total + 1e-12))
    return rbp, freqs, psd


def make_dataset(rng: np.random.Generator, n_subj: int, tag: str,
                  montage_noise: float, epochs_per_subj: int = 6) -> pd.DataFrame:
    """Generate a labeled synthetic epoch-level dataset for one acquisition
    source (e.g. a public-like benchmark vs. a noisier pilot-headset
    montage)."""
    rows = []
    for subj in range(n_subj):
        label = int(rng.random() < 0.5)
        for e in range(epochs_per_subj):
            raw = synth_epoch(rng, label, montage_noise=montage_noise)
            clean, _, _ = bandpass_notch(raw, FS)
            rbp, _, _ = band_powers(clean, FS)
            row = {"dataset": tag, "subject": f"{tag[:3].upper()}{subj:03d}",
                   "epoch": e, "label": label}
            row.update({f"rbp_{k}": v for k, v in rbp.items()})
            row["rms"] = float(np.sqrt(np.mean(clean ** 2)))
            rows.append(row)
    return pd.DataFrame(rows)
