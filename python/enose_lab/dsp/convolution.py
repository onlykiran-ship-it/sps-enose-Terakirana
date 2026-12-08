"""Direct shift-and-add convolution, boundary padding, kernel synthesis, and frequency response."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import signal as sp_signal


def make_kernel(
    kind: str,
    size: int = 11,
    sigma: float = 2.0,
    polyorder: int = 2,
    dt: float = 1.0,
    tau: float = 6.0,
) -> np.ndarray:
    """Construct standard 1D convolution kernels h[k] (k = 0..M-1)."""
    m = max(1, int(size))
    if kind == "moving_average":
        return np.full(m, 1.0 / m, dtype=np.float64)

    if kind == "gaussian":
        if m % 2 == 0:
            m += 1
        if sigma <= 0:
            raise ValueError("sigma must be > 0.")
        half = (m - 1) // 2
        k = np.arange(-half, half + 1, dtype=np.float64)
        h = np.exp(-0.5 * (k / sigma) ** 2)
        return h / np.sum(h)

    if kind in ("savgol_smooth", "savgol_deriv"):
        if m % 2 == 0:
            m += 1
        if polyorder >= m:
            raise ValueError(f"polyorder ({polyorder}) must be < window size ({m}).")
        half = (m - 1) // 2
        k = np.arange(-half, half + 1, dtype=np.float64)
        # Vandermonde A_ij = k_i^j, A^+ = (A^T A)^-1 A^T
        a = np.vander(k, N=polyorder + 1, increasing=True)
        pinv = np.linalg.pinv(a)
        if kind == "savgol_smooth":
            # Row 0 reversed for convolution y[n] = sum h[k]*x[n-k]
            return pinv[0, ::-1].astype(np.float64)
        if dt <= 0:
            raise ValueError("dt must be > 0.")
        # First derivative row 1 scaled by 1/dt, reversed for convolution
        return (pinv[1, ::-1] / dt).astype(np.float64)

    if kind == "central_diff":
        if dt <= 0:
            raise ValueError("dt must be > 0.")
        # (x[n+1] - x[n-1]) / (2*dt) corresponds to convolving with [1, 0, -1]/(2*dt)
        return np.array([1.0, 0.0, -1.0], dtype=np.float64) / (2.0 * dt)

    if kind == "first_order_exp":
        if tau <= 0 or dt <= 0:
            raise ValueError("tau and dt must be > 0.")
        k = np.arange(m, dtype=np.float64)
        h = np.exp(-k * dt / tau)
        return h / np.sum(h)

    raise ValueError(f"Unknown kernel kind '{kind}'.")


def _pad_signal(x: np.ndarray, pad_left: int, pad_right: int, boundary: str) -> np.ndarray:
    if pad_left == 0 and pad_right == 0:
        return x
    if boundary == "zero":
        return np.pad(x, (pad_left, pad_right), mode="constant", constant_values=0.0)
    if boundary == "edge":
        return np.pad(x, (pad_left, pad_right), mode="edge")
    if boundary == "reflect":
        return np.pad(x, (pad_left, pad_right), mode="reflect")
    if boundary == "odd_sym":
        # Odd reflection about endpoints: x[-k] = 2*x[0] - x[k] (Savitzky-Golay / filtfilt style)
        n = x.size
        left = np.array([2.0 * x[0] - x[min(k, n - 1)] for k in range(pad_left, 0, -1)], dtype=np.float64)
        right = np.array([2.0 * x[-1] - x[max(0, n - 1 - k)] for k in range(1, pad_right + 1)], dtype=np.float64)
        return np.concatenate([left, x, right])
    raise ValueError(f"Unknown boundary mode '{boundary}'. Expected zero|reflect|edge|odd_sym.")


def convolve_direct(
    x: np.ndarray,
    h: np.ndarray,
    mode: str = "same",
    boundary: str = "zero",
) -> np.ndarray:
    """Direct shift-and-add linear convolution y[n] = sum_{k=0}^{M-1} h[k] * x[n - k]."""
    sig = np.asarray(x, dtype=np.float64)
    ker = np.asarray(h, dtype=np.float64)
    n, m = sig.size, ker.size
    if n == 0 or m == 0:
        raise ValueError("Input signal and kernel must be non-empty.")

    if mode == "same" and boundary != "zero":
        s = (m - 1) // 2
        pad_left = s
        pad_right = (m - 1) - s
        padded = _pad_signal(sig, pad_left, pad_right, boundary)
        n_p = padded.size
        y_full = np.zeros(n_p + m - 1, dtype=np.float64)
        for k in range(m):
            y_full[k : k + n_p] += ker[k] * padded
        # Valid region of padded equals exact centered 'same' output of length n
        return y_full[m - 1 : m - 1 + n]

    y = np.zeros(n + m - 1, dtype=np.float64)
    for k in range(m):
        y[k : k + n] += ker[k] * sig

    if mode == "full":
        return y
    if mode == "same":
        s = (m - 1) // 2
        return y[s : s + n]
    if mode == "valid":
        if n < m:
            raise ValueError(f"Mode 'valid' requires len(x) >= len(h), got {n} < {m}.")
        return y[m - 1 : n]
    raise ValueError(f"Unknown convolution mode '{mode}'. Expected full|same|valid.")


def convolve_fft(x: np.ndarray, h: np.ndarray, mode: str = "same") -> np.ndarray:
    """Linear convolution via FFT (L >= N + M - 1 next power of 2)."""
    sig = np.asarray(x, dtype=np.float64)
    ker = np.asarray(h, dtype=np.float64)
    n, m = sig.size, ker.size
    if n == 0 or m == 0:
        raise ValueError("Input signal and kernel must be non-empty.")
    L = 1 << int(np.ceil(np.log2(n + m - 1)))
    y_full = np.fft.irfft(np.fft.rfft(sig, n=L) * np.fft.rfft(ker, n=L), n=L)[: n + m - 1]
    if mode == "full":
        return y_full
    if mode == "same":
        s = (m - 1) // 2
        return y_full[s : s + n]
    if mode == "valid":
        if n < m:
            raise ValueError(f"Mode 'valid' requires len(x) >= len(h), got {n} < {m}.")
        return y_full[m - 1 : n]
    raise ValueError(f"Unknown convolution mode '{mode}'.")


def kernel_frequency_response(
    b: np.ndarray,
    a: np.ndarray | None = None,
    fs: float = 1.0,
    n_freqs: int = 512,
    zero_phase: bool = False,
) -> dict[str, Any]:
    """Compute magnitude (dB), unwrapped phase (rad), and group delay (samples) for LTI filter (b, a)."""
    b_arr = np.asarray(b, dtype=np.float64)
    a_arr = np.asarray(a, dtype=np.float64) if a is not None else np.array([1.0], dtype=np.float64)
    w, h = sp_signal.freqz(b_arr, a_arr, worN=n_freqs, fs=2.0 * np.pi)
    freqs = (w / (2.0 * np.pi)) * fs
    if zero_phase:
        h_eff = np.abs(h) ** 2 + 0j
        mag = np.abs(h_eff)
        phase = np.zeros_like(freqs)
        gd = np.zeros_like(freqs)
    else:
        mag = np.abs(h)
        phase = np.unwrap(np.angle(h))
        # Group delay -d(phase)/d(omega); mask near zeros for numerical stability
        with np.errstate(divide="ignore", invalid="ignore"):
            _, gd = sp_signal.group_delay((b_arr, a_arr), w=w)
        gd = np.where(mag > 1e-6, gd, np.nan)

    mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    return {
        "freqs": freqs,
        "mag": mag,
        "mag_db": mag_db,
        "phase_rad": phase,
        "group_delay_samples": gd,
        "zero_phase": zero_phase,
    }
