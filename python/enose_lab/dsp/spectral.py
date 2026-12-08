"""Stage 4a: DFT, Radix-2 FFT, Goertzel, Welch PSD, STFT Spectrogram, and Parseval verification."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import signal as sp_signal

from ..capabilities import CapabilityBlockedError, guard_capability


def compute_dft_manual(x: np.ndarray) -> np.ndarray:
    """Exact unnormalized matrix DFT: X[k] = sum_{n=0}^{N-1} x[n] * exp(-j*2*pi*k*n/N)."""
    arr = np.asarray(x, dtype=np.complex128)
    n = arr.size
    if n == 0:
        raise ValueError("Input array must be non-empty.")
    idx = np.arange(n, dtype=np.float64)
    kn = np.mod(np.outer(idx, idx), n)
    w = np.exp(-1j * 2.0 * np.pi * kn / n)
    return w @ arr


def compute_fft_radix2(x: np.ndarray) -> np.ndarray:
    """Iterative Cooley-Tukey radix-2 DIT FFT (zero-pads to next power of 2 if needed)."""
    arr = np.asarray(x, dtype=np.complex128)
    n_orig = arr.size
    if n_orig == 0:
        raise ValueError("Input array must be non-empty.")
    n_pow = 1 << int(np.ceil(np.log2(n_orig)))
    a = np.zeros(n_pow, dtype=np.complex128)
    a[:n_orig] = arr

    bits = int(np.log2(n_pow))
    for i in range(n_pow):
        rev = 0
        tmp = i
        for _ in range(bits):
            rev = (rev << 1) | (tmp & 1)
            tmp >>= 1
        if rev > i:
            a[i], a[rev] = a[rev], a[i]

    size = 2
    while size <= n_pow:
        half = size // 2
        k = np.arange(half, dtype=np.float64)
        twiddles = np.exp(-1j * 2.0 * np.pi * k / size)
        for start in range(0, n_pow, size):
            top = a[start : start + half].copy()
            bot = a[start + half : start + size] * twiddles
            a[start : start + half] = top + bot
            a[start + half : start + size] = top - bot
        size *= 2
    return a


def compute_goertzel(x: np.ndarray, bin_k: int) -> complex:
    """Second-order Goertzel algorithm for a single DFT bin k."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Input array must be non-empty.")
    omega = 2.0 * np.pi * bin_k / n
    coeff = 2.0 * np.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for sample in arr:
        s = sample + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    s_end = coeff * s_prev - s_prev2
    return complex(s_end - np.exp(-1j * omega) * s_prev)


def verify_parseval(x: np.ndarray, X_dft: np.ndarray | None = None) -> dict[str, float | bool]:
    """Verify Parseval's energy theorem: sum(|x[n]|^2) == (1/N) * sum(|X[k]|^2)."""
    sig = np.asarray(x, dtype=np.float64)
    spec = np.asarray(X_dft, dtype=np.complex128) if X_dft is not None else np.fft.fft(sig)
    n_fft = spec.size
    time_energy = float(np.sum(np.abs(sig) ** 2))
    freq_energy = float(np.sum(np.abs(spec) ** 2) / n_fft)
    rel_err = abs(time_energy - freq_energy) / max(time_energy, 1e-15)
    return {
        "time_energy": time_energy,
        "freq_energy": freq_energy,
        "abs_error": float(abs(time_energy - freq_energy)),
        "rel_error": float(rel_err),
        "passed": bool(rel_err < 1e-9),
    }


def _get_window(name: str, n: int) -> np.ndarray:
    key = name.lower()
    if key in ("rect", "rectangular", "boxcar"):
        return np.ones(n, dtype=np.float64)
    if key in ("hann", "hanning"):
        return np.hanning(n)
    if key == "hamming":
        return np.hamming(n)
    if key == "blackman":
        return np.blackman(n)
    return sp_signal.get_window(key, n, fftbins=False)


def compute_fft(
    x: np.ndarray,
    fs: float = 1.0,
    window: str = "hann",
    nfft: int | None = None,
    remove_dc: bool = True,
    dataset_id: str | None = None,
    freq_unit: str = "Hz",
    is_regular_axis: bool = True,
) -> dict[str, Any]:
    """Compute windowed single-sided FFT, separating physical resolution from zero-padding grid spacing."""
    if dataset_id is not None:
        cap = guard_capability(dataset_id, "fft")
        freq_unit = cap.frequency_unit
    if not is_regular_axis or fs <= 0:
        raise CapabilityBlockedError("FFT diblokir karena sumbu tidak beraturan atau fs tidak valid.")

    sig = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(sig)):
        raise ValueError("FFT tidak dapat dijalankan pada sinyal dengan NaN/Inf. Bersihkan sinyal terlebih dahulu.")
    n_data = sig.size
    if n_data < 2:
        raise ValueError("Sinyal minimal 2 sampel untuk FFT.")

    work = sig - np.mean(sig) if remove_dc else sig.copy()
    win = _get_window(window, n_data)
    coherent_gain = float(np.mean(win))
    x_win = work * win

    n_fft = int(nfft) if nfft is not None and nfft >= n_data else n_data
    X_full = np.fft.fft(x_win, n=n_fft)
    X_r = X_full[: n_fft // 2 + 1]
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    # Single-sided amplitude spectrum corrected for window coherent gain
    scale = 2.0 / (n_data * max(coherent_gain, 1e-12))
    mag = np.abs(X_r) * scale
    mag[0] *= 0.5
    if n_fft % 2 == 0 and mag.size > 1:
        mag[-1] *= 0.5
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))

    # Honest physical resolution vs zero-padding grid spacing
    df_physical = float(fs / n_data)
    df_grid = float(fs / n_fft)
    parseval = verify_parseval(x_win, X_full)

    dom_idx = int(np.argmax(mag[1:]) + 1) if mag.size > 1 else 0
    return {
        "freqs": freqs,
        "magnitude": mag,
        "magnitude_db": mag_db,
        "freq_unit": freq_unit,
        "window": window,
        "n_data": n_data,
        "nfft": n_fft,
        "zero_padded": n_fft > n_data,
        "df_physical": df_physical,
        "df_grid": df_grid,
        "dominant_freq": float(freqs[dom_idx]),
        "dominant_magnitude": float(mag[dom_idx]),
        "parseval": parseval,
    }


def compute_welch_psd(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 128,
    overlap_frac: float = 0.5,
    window: str = "hann",
    dataset_id: str | None = None,
    freq_unit: str = "Hz",
    is_regular_axis: bool = True,
) -> dict[str, Any]:
    """Compute Welch Power Spectral Density estimate."""
    if dataset_id is not None:
        cap = guard_capability(dataset_id, "psd")
        freq_unit = cap.frequency_unit
    if not is_regular_axis or fs <= 0:
        raise CapabilityBlockedError("Welch PSD diblokir karena sumbu tidak beraturan atau fs tidak valid.")

    sig = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(sig)):
        raise ValueError("Welch PSD membutuhkan sinyal bersih tanpa NaN/Inf.")
    n = sig.size
    seg = max(4, min(int(nperseg), n))
    noverlap = min(seg - 1, max(0, int(round(seg * overlap_frac))))
    win_name = "boxcar" if window.lower() in ("rect", "rectangular") else window

    freqs, pxx = sp_signal.welch(
        sig,
        fs=fs,
        window=win_name,
        nperseg=seg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    pxx_db = 10.0 * np.log10(np.maximum(pxx, 1e-18))
    return {
        "freqs": freqs,
        "psd": pxx,
        "psd_db": pxx_db,
        "freq_unit": freq_unit,
        "psd_unit": f"unit^2 / ({freq_unit})",
        "nperseg": seg,
        "noverlap": noverlap,
        "df_segment": float(fs / seg),
    }


def compute_stft(
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 64,
    overlap_frac: float = 0.75,
    window: str = "hann",
    dataset_id: str | None = None,
    freq_unit: str = "Hz",
    axis_unit: str = "s",
    is_regular_axis: bool = True,
) -> dict[str, Any]:
    """Compute STFT spectrogram (Viridis-ready magnitude in dB)."""
    if dataset_id is not None:
        cap = guard_capability(dataset_id, "stft")
        freq_unit = cap.frequency_unit
        axis_unit = cap.axis_unit
    if not is_regular_axis or fs <= 0:
        raise CapabilityBlockedError("STFT diblokir karena sumbu tidak beraturan atau fs tidak valid.")

    sig = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(sig)):
        raise ValueError("STFT membutuhkan sinyal bersih tanpa NaN/Inf.")
    n = sig.size
    if n < 8:
        raise ValueError("Sinyal terlalu pendek untuk STFT (< 8 sampel).")

    seg = max(8, min(int(nperseg), n))
    noverlap = min(seg - 1, max(0, int(round(seg * overlap_frac))))
    win_name = "boxcar" if window.lower() in ("rect", "rectangular") else window

    freqs, times, zxx = sp_signal.stft(
        sig - np.mean(sig),
        fs=fs,
        window=win_name,
        nperseg=seg,
        noverlap=noverlap,
        boundary="zeros",
    )
    mag = np.abs(zxx)
    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return {
        "freqs": freqs,
        "times": times,
        "magnitude": mag,
        "magnitude_db": mag_db,
        "freq_unit": freq_unit,
        "axis_unit": axis_unit,
        "nperseg": seg,
        "noverlap": noverlap,
        "colormap": "viridis",
    }
