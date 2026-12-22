"""
Baseband Wireless Channel and Impairment Simulator for IEEE 802.11a OFDM.
Reference: CIE 478 Project Specification, Sections 4.2 & 5.1.
"""

import numpy as np
from ofdm.constants import FS


def apply_timing_offset(
    signal: np.ndarray,
    leading_zeros: int = 0,
    trailing_zeros: int = 0,
) -> np.ndarray:
    """
    Simulate unknown packet arrival time by prepending and appending idle zeros.

    In a continuous receiver stream, a packet does not start at index 0: it is
    preceded by `leading_zeros` idle samples (noise-only region before packet
    detection) and followed by `trailing_zeros` idle samples.
    """
    if leading_zeros < 0 or trailing_zeros < 0:
        raise ValueError("leading_zeros and trailing_zeros must be non-negative.")

    sig = np.asarray(signal, dtype=np.complex128)
    lead = np.zeros(leading_zeros, dtype=np.complex128)
    trail = np.zeros(trailing_zeros, dtype=np.complex128)
    return np.concatenate([lead, sig, trail])


def apply_cfo(
    signal: np.ndarray,
    cfo_hz: float,
    fs: float = FS,
) -> np.ndarray:
    """
    Apply Carrier Frequency Offset (CFO) using the CIE 478 Section 4.2 convention:
        r[n] = s[n] * exp(j * 2 * pi * delta_f * n / fs),  n = 0, ..., N - 1

    A positive `cfo_hz` rotates the complex constellation counter-clockwise
    (positive frequency shift). Passing `-cfo_hz` performs ideal CFO compensation.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    n = np.arange(len(sig), dtype=np.float64)
    phasor = np.exp(1j * 2.0 * np.pi * cfo_hz * n / fs)
    return sig * phasor


def apply_multipath(
    signal: np.ndarray,
    channel_taps: np.ndarray,
) -> np.ndarray:
    """
    Apply a discrete-time baseband multipath FIR channel via linear convolution.

    Model:
        y = s * h  (linear convolution, `mode="full"`),
    producing an output array of length `len(signal) + len(channel_taps) - 1` so
    that the multipath delay-spread tail is preserved.

    Implementation guide:
      1. Cast `signal` and `channel_taps` to 1D `np.complex128` arrays.
      2. If `len(h) == 0`, raise `ValueError("channel_taps must be non-empty.")`.
      3. Return `np.convolve(sig, h, mode="full")`.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    h = np.asarray(channel_taps, dtype=np.complex128)
    if len(h) == 0:
        raise ValueError("channel_taps must be non-empty.")
    return np.convolve(sig, h, mode="full")


def apply_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
    signal_power: float | None = None,
) -> np.ndarray:
    """
    Add complex circular Additive White Gaussian Noise (AWGN) for a target SNR (dB).

    Model:
        w[n] ~ CN(0, sigma_w^2), with Re{w[n]}, Im{w[n]} i.i.d. ~ N(0, sigma_w^2 / 2).

    Implementation guide:
      1. Cast `sig = np.asarray(signal, dtype=np.complex128)`.
      2. Determine reference signal power:
           `p_sig = float(np.mean(np.abs(sig) ** 2)) if signal_power is None else float(signal_power)`
         (Passing `signal_power` explicitly prevents zero-padded idle regions
         from diluting the measured signal power and under-scaling the noise!)
      3. Convert SNR from dB to linear and compute total noise variance:
           `noise_power = p_sig / (10.0 ** (snr_db / 10.0))`
           `sigma = np.sqrt(noise_power / 2.0)`
      4. Create generator if needed (`rng = np.random.default_rng()` if `rng is None`),
         draw `noise = sigma * (rng.standard_normal(len(sig)) + 1j * rng.standard_normal(len(sig)))`,
         and return `sig + noise`.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    sig_power = float(np.mean(np.abs(sig) ** 2)) if signal_power is None else float(signal_power)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    if rng is None:
        rng = np.random.default_rng()
    noise = sigma * (rng.standard_normal(len(sig)) + 1j * rng.standard_normal(len(sig)))
    return sig + noise