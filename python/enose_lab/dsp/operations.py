"""Stage 4 / Signal Operations: algebraic combinations, finite differences, matched filter, 1st-order inverse."""

from __future__ import annotations

from typing import Any
import numpy as np

from .convolution import convolve_direct, make_kernel


def signal_operation(
    x1: np.ndarray,
    op: str,
    x2: np.ndarray | None = None,
    w1: float = 1.0,
    w2: float = 1.0,
    dt: float = 1.0,
    unit1: str | None = None,
    unit2: str | None = None,
    allow_unit_mismatch: bool = False,
) -> dict[str, Any]:
    """Execute validated signal combination or difference operation.

    Supported ops: 'add', 'sub', 'mul', 'weighted', 'diff', 'derivative_central'.
    """
    a = np.asarray(x1, dtype=np.float64)
    warnings: list[str] = []

    if op in ("add", "sub", "mul", "weighted"):
        if x2 is None:
            raise ValueError(f"Operasi '{op}' membutuhkan sinyal kedua x2.")
        b = np.asarray(x2, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"Panjang sinyal tidak sama: {a.shape} vs {b.shape}.")
        if unit1 and unit2 and unit1 != unit2:
            msg = f"Peringatan satuan berbeda: '{unit1}' vs '{unit2}'."
            if not allow_unit_mismatch:
                raise ValueError(msg + " Operasi antar-kanal beda besaran fisik diblokir.")
            warnings.append(msg)

        if op == "add":
            y = a + b
        elif op == "sub":
            y = a - b
        elif op == "mul":
            y = a * b
        else:
            y = w1 * a + w2 * b
    elif op == "diff":
        if dt <= 0:
            raise ValueError("dt harus > 0.")
        y = np.diff(a, prepend=a[0]) / dt
    elif op == "derivative_central":
        if dt <= 0:
            raise ValueError("dt harus > 0.")
        h = make_kernel("central_diff", dt=dt)
        y = convolve_direct(a, h, mode="same", boundary="edge")
    else:
        raise ValueError(f"Unknown signal operation '{op}'.")

    return {
        "op": op,
        "output": y,
        "rms_input": float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0,
        "rms_output": float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0,
        "energy_output": float(np.sum(y ** 2)) if y.size else 0.0,
        "warnings": warnings,
    }


def cross_correlate(
    x: np.ndarray,
    template: np.ndarray,
    normalize: bool = True,
    demean: bool = True,
) -> dict[str, Any]:
    """Normalized cross-correlation r_xy[lag] via time-reversed convolution (matched filter)."""
    sig = np.asarray(x, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    if sig.size == 0 or tpl.size == 0:
        raise ValueError("Signal and template must be non-empty.")

    sig_c = sig - np.mean(sig) if demean else sig
    tpl_c = tpl - np.mean(tpl) if demean else tpl
    raw_corr = convolve_direct(sig_c, tpl_c[::-1], mode="full", boundary="zero")
    lags = np.arange(-(tpl.size - 1), sig.size, dtype=np.int64)

    if normalize:
        denom = float(np.linalg.norm(sig_c) * np.linalg.norm(tpl_c))
        corr = raw_corr / denom if denom > 1e-15 else np.zeros_like(raw_corr)
    else:
        corr = raw_corr

    peak_idx = int(np.argmax(corr))
    return {
        "lags": lags,
        "correlation": corr,
        "peak_lag": int(lags[peak_idx]),
        "peak_value": float(corr[peak_idx]),
    }


def first_order_inverse_compensate(
    y: np.ndarray,
    tau: float,
    dt: float = 1.0,
    sg_window: int = 9,
    sg_polyorder: int = 2,
) -> dict[str, Any]:
    """First-order dynamic sensor compensation c_hat[n] = y[n] + tau * dy/dt using SG derivative."""
    sig = np.asarray(y, dtype=np.float64)
    if tau < 0 or dt <= 0:
        raise ValueError("tau must be >= 0 and dt > 0.")
    h_deriv = make_kernel("savgol_deriv", size=sg_window, polyorder=sg_polyorder, dt=dt)
    dy_dt = convolve_direct(sig, h_deriv, mode="same", boundary="odd_sym")
    c_hat = sig + tau * dy_dt
    return {
        "compensated": c_hat,
        "dy_dt": dy_dt,
        "tau": float(tau),
        "dt": float(dt),
    }
