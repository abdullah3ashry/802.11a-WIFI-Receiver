"""
Baseband Wireless Channel and Impairment Simulator for IEEE 802.11a OFDM.
Reference: CIE 478 Project Specification, Sections 4.2 & 5.1.

Physical cascade order recommended for full-packet simulation:
    TX -> apply_multipath -> apply_gain -> apply_timing_offset -> apply_cfo -> apply_awgn

All core impairment functions are signal-agnostic (1D complex baseband arrays) and
reusable unchanged across Phases I, II, and III. `generate_rayleigh_taps()` is provided
as a **Phase 2 helper** for statistical multipath BER evaluation.
"""

import numpy as np
from ofdm.constants import FS


def _as_complex_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert input array-like to a 1D complex128 ndarray, validating rank."""
    out = np.asarray(arr, dtype=np.complex128)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}.")
    return out


def _validate_non_negative_int(value: int, name: str) -> int:
    """Validate that value is a non-negative integer (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    value_int = int(value)
    if value_int < 0:
        raise ValueError(f"{name} must be non-negative, got {value_int}.")
    return value_int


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
    lead_n = _validate_non_negative_int(leading_zeros, "leading_zeros")
    trail_n = _validate_non_negative_int(trailing_zeros, "trailing_zeros")

    sig = _as_complex_1d(signal, "signal")
    lead = np.zeros(lead_n, dtype=np.complex128)
    trail = np.zeros(trail_n, dtype=np.complex128)
    return np.concatenate([lead, sig, trail])


def apply_gain(
    signal: np.ndarray,
    gain: float,
) -> np.ndarray:
    """
    Apply a real, non-negative amplitude scaling factor (path loss / attenuation).

    Useful for the optional Automatic Gain Control (AGC) bonus task and Phase III
    fixed-point dynamic-range tests (overflow/saturation vs. underflow).
    """
    sig = _as_complex_1d(signal, "signal")
    if isinstance(gain, (bool, complex, np.complexfloating)):
        raise ValueError(f"gain must be a real scalar >= 0, got {gain!r}.")
    gain_f = float(gain)
    if not np.isfinite(gain_f) or gain_f < 0.0:
        raise ValueError(f"gain must be finite and >= 0, got {gain_f}.")
    return gain_f * sig


def apply_cfo(
    signal: np.ndarray,
    cfo_hz: float,
    fs: float = FS,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """
    Apply Carrier Frequency Offset (CFO) using the CIE 478 Section 4.2 convention:
        r[n] = s[n] * exp(j * (2 * pi * delta_f * n / fs + phase_rad)),  n = 0, ..., N - 1

    A positive `cfo_hz` rotates the complex constellation counter-clockwise
    (positive frequency shift). Passing `-cfo_hz` (with `phase_rad=0.0`) performs
    ideal CFO compensation.
    """
    sig = _as_complex_1d(signal, "signal")
    cfo_f = float(cfo_hz)
    fs_f = float(fs)
    phase_f = float(phase_rad)
    if not np.isfinite(cfo_f):
        raise ValueError(f"cfo_hz must be finite, got {cfo_hz}.")
    if not np.isfinite(fs_f) or fs_f <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs}.")
    if not np.isfinite(phase_f):
        raise ValueError(f"phase_rad must be finite, got {phase_rad}.")

    n = np.arange(len(sig), dtype=np.float64)
    phasor = np.exp(1j * (2.0 * np.pi * cfo_f * n / fs_f + phase_f))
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
    that the multipath delay-spread tail is preserved (or empty array if `signal` is empty).
    """
    sig = _as_complex_1d(signal, "signal")
    h = _as_complex_1d(channel_taps, "channel_taps")
    if len(h) == 0:
        raise ValueError("channel_taps must be non-empty.")
    if len(sig) == 0:
        return np.array([], dtype=np.complex128)
    return np.convolve(sig, h, mode="full")


def apply_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | int | None = None,
    signal_power: float | None = None,
) -> np.ndarray:
    """
    Add complex circular Additive White Gaussian Noise (AWGN) for a target SNR (dB).

    Model (full-bandwidth time-domain SNR, SNR_TD = P_sig / P_noise):
        w[n] ~ CN(0, sigma_w^2), with Re{w[n]}, Im{w[n]} i.i.d. ~ N(0, sigma_w^2 / 2).

    Notes:
      - Passing `signal_power` explicitly prevents zero-padded idle regions from
        diluting `P_sig` and also allows generating noise-only test buffers from
        an all-zeros array (e.g., Task 1 false-alarm tests).
      - If `signal_power` is None and `signal` has zero energy, returns a copy
        safely instead of producing zero-variance NaN issues.
      - `rng` accepts a NumPy `Generator`, an integer seed, or `None`.
    """
    sig = _as_complex_1d(signal, "signal")
    snr_f = float(snr_db)
    if not np.isfinite(snr_f):
        raise ValueError(f"snr_db must be finite, got {snr_db}.")
    if len(sig) == 0:
        return np.array([], dtype=np.complex128)

    if signal_power is None:
        sig_power = float(np.mean(np.abs(sig) ** 2))
    else:
        sig_power = float(signal_power)
        if not np.isfinite(sig_power) or sig_power < 0.0:
            raise ValueError(f"signal_power must be finite and >= 0, got {signal_power}.")

    if sig_power == 0.0:
        return sig.copy()

    noise_power = sig_power / (10.0 ** (snr_f / 10.0))
    sigma = np.sqrt(noise_power / 2.0)
    generator = np.random.default_rng(rng)
    noise = sigma * (
        generator.standard_normal(len(sig)) + 1j * generator.standard_normal(len(sig))
    )
    return sig + noise


# ---------------------------------------------------------------------------
# Phase 2 Helper — Statistical Multipath Fading Tap Generator
# ---------------------------------------------------------------------------
def generate_rayleigh_taps(
    num_taps: int,
    rms_delay_ns: float,
    fs: float = FS,
    rng: np.random.Generator | int | None = None,
    normalize_energy: bool = False,
) -> np.ndarray:
    """
    [PHASE 2 HELPER] Generate random Rayleigh fading FIR taps with an exponential PDP.

    Intended for Phase 2 system-level Monte Carlo BER evaluation over indoor 802.11a
    multipath channels. Phase 1 deterministic unit tests should pass explicit
    `channel_taps` directly to `apply_multipath()`.

    Power Delay Profile (PDP):
        E[|h[l]|^2] proportional to exp(-l * T_s / rms_delay_ns), normalized so sum E[|h[l]|^2] = 1.

    Args:
        num_taps: Number of FIR taps L >= 1 (delay span = (L - 1) * T_s).
        rms_delay_ns: RMS delay spread in nanoseconds (>= 0). When 0, returns a single
            flat Rayleigh tap at index 0 followed by zeros.
        fs: Sampling frequency in Hz (default 20 MHz -> T_s = 50 ns).
        rng: Optional NumPy Generator, integer seed, or None for reproducibility.
        normalize_energy: If False (default), keeps true Rayleigh fading statistics with
            unit *average* total power E[sum |h|^2] = 1. If True, rescales each realization
            to exact unit energy sum |h|^2 = 1.

    Returns:
        1D complex128 array of length `num_taps`.
    """
    n_taps = _validate_non_negative_int(num_taps, "num_taps")
    if n_taps == 0:
        raise ValueError("num_taps must be >= 1, got 0.")
    rms_f = float(rms_delay_ns)
    fs_f = float(fs)
    if not np.isfinite(rms_f) or rms_f < 0.0:
        raise ValueError(f"rms_delay_ns must be finite and >= 0, got {rms_delay_ns}.")
    if not np.isfinite(fs_f) or fs_f <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs}.")

    if rms_f == 0.0:
        pdp = np.zeros(n_taps, dtype=np.float64)
        pdp[0] = 1.0
    else:
        ts_ns = 1e9 / fs_f
        delays_ns = np.arange(n_taps, dtype=np.float64) * ts_ns
        pdp = np.exp(-delays_ns / rms_f)
        pdp /= np.sum(pdp)

    generator = np.random.default_rng(rng)
    taps = np.sqrt(pdp / 2.0) * (
        generator.standard_normal(n_taps) + 1j * generator.standard_normal(n_taps)
    )

    if normalize_energy:
        norm = float(np.linalg.norm(taps))
        if norm > 0.0:
            taps = taps / norm

    return taps