"""
Automatic Gain Control (AGC) for IEEE 802.11a OFDM Baseband Receiver.
Reference: CIE 478 Project Specification, Section 10 (Optional Bonus Task).

Operates ahead of STF packet detection (Stage 0) to regulate received complex
baseband amplitude across wide path-loss variations without corrupting CFO phase
or distorting downstream LTF channel estimation and QAM constellations.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class AgcResult:
    """
    Structured output returned by `run_agc()`.
    """

    output: np.ndarray
    gain_profile: np.ndarray
    power_profile: np.ndarray
    locked: bool
    lock_idx: int | None
    final_gain: float


def update_agc_step(
    sample: complex,
    gain: float,
    avg_in_power: float,
    *,
    active: bool = True,
    target_power: float = 0.0625,
    alpha: float = 0.125,
    mu: float = 0.25,
    min_power: float = 1e-16,
    min_gain: float = 1e-3,
    max_gain: float = 1e6,
    loop_mode: str = "log",
    locked: bool = False,
) -> tuple[complex, float, float, bool]:
    """
    Execute one causal sample step of the Automatic Gain Control (AGC) loop.

    Applies the current real positive gain `gain` to `sample`, updates the causal
    input-power Exponential Moving Average (EMA) while ignoring sub-squelch idle
    zeros (`|sample|^2 < min_power`), computes the gain-compensated output power
    estimate `g^2 * P_in`, and updates the next sample's gain.

    Equations:
        y[n]          = g[n] * r[n]
        P_in[n]       = (1 - alpha) * P_in[n-1] + alpha * |r[n]|^2
        P_out_est[n]  = g[n]^2 * P_in[n]
        Log loop:     ln(g[n+1]) = ln(g[n]) + 0.5 * mu * ln(P_target / P_out_est[n])
        Linear loop:  g[n+1]     = g[n] + mu * (P_target - P_out_est[n])
    """
    if loop_mode not in ("log", "linear"):
        raise ValueError("loop_mode must be 'log' or 'linear'.")

    x = complex(sample)
    g = float(gain)
    p_in = float(avg_in_power)
    y = g * x

    if locked:
        return y, g, p_in, active

    px = x.real * x.real + x.imag * x.imag
    if px < min_power:
        return y, g, p_in, active

    if not active:
        new_p_in = px
        new_active = True
    else:
        new_p_in = (1.0 - alpha) * p_in + alpha * px
        new_active = True

    p_out_est = (g * g) * new_p_in
    if loop_mode == "log":
        u_next = math.log(g) + 0.5 * mu * math.log(target_power / max(p_out_est, 1e-30))
        # Clamp in log-domain before exp() so extreme transients cannot overflow float64
        u_clipped = min(max(u_next, math.log(min_gain)), math.log(max_gain))
        next_gain = math.exp(u_clipped)
    else:
        next_gain = g + mu * (target_power - p_out_est)
        next_gain = min(max(next_gain, min_gain), max_gain)

    return y, float(next_gain), float(new_p_in), new_active


def run_agc(
    signal: np.ndarray,
    *,
    target_power: float = 0.0625,
    alpha: float = 0.125,
    mu: float = 0.25,
    initial_gain: float = 1.0,
    min_power: float = 1e-16,
    min_gain: float = 1e-3,
    max_gain: float = 1e6,
    power_mode: str = "ema",
    window_len: int = 16,
    loop_mode: str = "log",
    lock_idx: int | None = None,
) -> AgcResult:
    """
    Regulate the amplitude of a 1D complex baseband stream prior to packet detection.

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream r[n].
    target_power : float, optional
        Target regulated output power P_target (default: 0.0625 = -12 dBFS,
        giving 4x / 12 dB peak headroom before +/-1.0 full scale).
    alpha : float, optional
        EMA forgetting factor in `(0, 1]` when `power_mode="ema"` (default: 0.125).
    mu : float, optional
        Feedback loop step size (default: 0.25; in `(0, 1]` for `"log"` mode,
        `> 0` for `"linear"` mode).
    initial_gain : float, optional
        Initial linear gain g[0] in `[min_gain, max_gain]` (default: 1.0).
    min_power : float, optional
        Squelch floor on `|r[n]|^2` below which gain updates pause to prevent
        infinite gain windup on digital silence (default: 1e-16).
    min_gain : float, optional
        Minimum allowed linear gain clamp (default: 1e-3 = -60 dB).
    max_gain : float, optional
        Maximum allowed linear gain clamp (default: 1e6 = +120 dB).
    power_mode : str, optional
        Power estimation method: `"ema"` (causal IIR EMA, default) or `"window"`
        (causal sliding-window mean over `window_len` active samples).
    window_len : int, optional
        Sliding window length used when `power_mode="window"` (default: 16).
    loop_mode : str, optional
        Gain update law: `"log"` (dB-linear multiplicative loop, default) or
        `"linear"` (additive power-error loop for trade-off comparison).
    lock_idx : int | None, optional
        Optional non-negative sample index at which gain freezes permanently
        for the remainder of the frame (e.g., upon STF plateau confirmation).

    Returns
    -------
    AgcResult
        Contains gain-regulated output stream, gain trajectory, estimated output
        power trajectory, lock state, and final gain.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    if sig.ndim != 1:
        raise ValueError(f"signal must be a 1D array, got shape {sig.shape}.")

    target_f = float(target_power)
    alpha_f = float(alpha)
    mu_f = float(mu)
    init_g = float(initial_gain)
    min_p = float(min_power)
    min_g = float(min_gain)
    max_g = float(max_gain)

    if not math.isfinite(target_f) or target_f <= 0.0:
        raise ValueError("target_power must be finite and > 0.")
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f <= 1.0):
        raise ValueError("alpha must be finite and in (0, 1].")
    if loop_mode not in ("log", "linear"):
        raise ValueError("loop_mode must be 'log' or 'linear'.")
    if not math.isfinite(mu_f) or mu_f <= 0.0 or (loop_mode == "log" and mu_f > 1.0):
        raise ValueError(
            "mu must be finite and in (0, 1] for 'log' mode (or > 0 for 'linear' mode)."
        )
    if not math.isfinite(min_p) or min_p < 0.0:
        raise ValueError("min_power must be finite and >= 0.")
    if not math.isfinite(min_g) or not math.isfinite(max_g) or min_g <= 0.0 or min_g > max_g:
        raise ValueError("min_gain and max_gain must satisfy 0 < min_gain <= max_gain.")
    if not math.isfinite(init_g) or not (min_g <= init_g <= max_g):
        raise ValueError("initial_gain must lie in [min_gain, max_gain].")
    if power_mode not in ("ema", "window"):
        raise ValueError("power_mode must be 'ema' or 'window'.")
    if isinstance(window_len, bool) or not isinstance(window_len, (int, np.integer)) or window_len <= 0:
        raise ValueError("window_len must be a positive integer.")
    if lock_idx is not None:
        if isinstance(lock_idx, bool) or not isinstance(lock_idx, (int, np.integer)) or lock_idx < 0:
            raise ValueError("lock_idx must be a non-negative integer or None.")
        lock_i = int(lock_idx)
    else:
        lock_i = None

    n_samp = len(sig)
    out = np.empty(n_samp, dtype=np.complex128)
    gains = np.empty(n_samp, dtype=np.float64)
    powers = np.empty(n_samp, dtype=np.float64)

    if n_samp == 0:
        return AgcResult(
            output=out,
            gain_profile=gains,
            power_profile=powers,
            locked=False,
            lock_idx=lock_i,
            final_gain=init_g,
        )

    g = init_g
    p_in = 0.0
    active = False
    win_buf: deque[float] = deque(maxlen=int(window_len))
    win_sum = 0.0

    for idx in range(n_samp):
        x = complex(sig[idx])
        is_locked = lock_i is not None and idx >= lock_i
        gains[idx] = g

        if power_mode == "ema":
            y, next_g, p_in, active = update_agc_step(
                x,
                g,
                p_in,
                active=active,
                target_power=target_f,
                alpha=alpha_f,
                mu=mu_f,
                min_power=min_p,
                min_gain=min_g,
                max_gain=max_g,
                loop_mode=loop_mode,
                locked=is_locked,
            )
            out[idx] = y
            powers[idx] = (g * g) * p_in if active else 0.0
            g = next_g
        else:
            out[idx] = g * x
            px = x.real * x.real + x.imag * x.imag
            if not is_locked and px >= min_p:
                if len(win_buf) == win_buf.maxlen:
                    win_sum -= win_buf[0]
                win_buf.append(px)
                win_sum += px
                p_in = win_sum / len(win_buf)
                active = True
                p_out_est = (g * g) * p_in
                if loop_mode == "log":
                    u_next = math.log(g) + 0.5 * mu_f * math.log(
                        target_f / max(p_out_est, 1e-30)
                    )
                    u_clipped = min(max(u_next, math.log(min_g)), math.log(max_g))
                    g = math.exp(u_clipped)
                else:
                    g = min(max(g + mu_f * (target_f - p_out_est), min_g), max_g)
                powers[idx] = p_out_est
            else:
                powers[idx] = (g * g) * p_in if active else 0.0

    was_locked = lock_i is not None and lock_i < n_samp
    return AgcResult(
        output=out,
        gain_profile=gains,
        power_profile=powers,
        locked=was_locked,
        lock_idx=lock_i if was_locked else None,
        final_gain=float(gains[-1]),
    )
