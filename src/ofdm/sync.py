"""
Synchronization Front-End for IEEE 802.11a OFDM Receiver.
Reference: CIE 478 Project Specification, Sections 4.1 (STF Packet Detection)
& 4.2 (Coarse CFO Estimation and Compensation).
"""

import numpy as np
from ofdm.constants import FS, N_STF_PERIOD


def stf_autocorrelation(
    signal: np.ndarray,
    window_len: int = 32,
    lag: int = N_STF_PERIOD,
    energy_eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute STF delayed autocorrelation P(d), window energies E1(d), E2(d),
    and the normalized detection metric M(d).

    Equations (CIE 478 Section 4.1):
        P(d)  = sum_{n=0}^{L-1} r[d + n + N] * conj(r[d + n])
        E1(d) = sum_{n=0}^{L-1} |r[d + n]|^2
        E2(d) = sum_{n=0}^{L-1} |r[d + n + N]|^2
        M(d)  = |P(d)|^2 / (E1(d) * E2(d))  if E1(d) > eps and E2(d) > eps else 0

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream r[n].
    window_len : int, optional
        Integration window length L (default: 32).
    lag : int, optional
        STF repetition period N in samples (default: 16).
    energy_eps : float, optional
        Minimum energy floor on both E1(d) and E2(d) to guard against
        zero/very low signal energy (default: 1e-12).

    Returns
    -------
    p : np.ndarray (complex128)
        Delayed autocorrelation P(d) of length len(signal) - window_len - lag + 1.
    metric : np.ndarray (float64)
        Normalized detection metric M(d) in [0.0, 1.0].
    e1 : np.ndarray (float64)
        Trailing window energy E1(d).
    e2 : np.ndarray (float64)
        Leading window energy E2(d).
    """
    r = np.asarray(signal, dtype=np.complex128)
    if r.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if window_len <= 0:
        raise ValueError("window_len must be a positive integer.")
    if lag <= 0:
        raise ValueError("lag must be a positive integer.")
    if len(r) < window_len + lag:
        raise ValueError(
            f"signal length ({len(r)}) must be at least window_len + lag ({window_len + lag})."
        )

    prod = r[lag:] * np.conj(r[:-lag])
    power = np.abs(r) ** 2
    kernel = np.ones(window_len, dtype=np.float64)

    p = np.convolve(prod, kernel, mode="valid")
    e1 = np.convolve(power[:-lag], kernel, mode="valid")
    e2 = np.convolve(power[lag:], kernel, mode="valid")

    denom = e1 * e2
    metric = np.zeros_like(denom, dtype=np.float64)
    valid = (e1 > energy_eps) & (e2 > energy_eps)
    metric[valid] = (np.abs(p[valid]) ** 2) / denom[valid]
    metric = np.clip(metric, 0.0, 1.0)

    return p, metric, e1, e2


def detect_packet(
    signal: np.ndarray,
    window_len: int = 32,
    threshold: float = 0.4,
    min_plateau: int = 16,
    lag: int = N_STF_PERIOD,
    energy_eps: float = 1e-12,
) -> tuple[bool, int | None, np.ndarray]:
    """
    Detect an IEEE 802.11a packet by confirming an STF correlation plateau.

    Calls `stf_autocorrelation(...)` to obtain M(d), then scans for the first
    contiguous run of at least `min_plateau` indices where `metric[d] >= threshold`.

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream r[n].
    window_len : int, optional
        Integration window length L (default: 32).
    threshold : float, optional
        Normalized detection threshold gamma in (0, 1) (default: 0.4).
    min_plateau : int, optional
        Minimum consecutive samples above threshold to confirm a plateau (default: 16).
    lag : int, optional
        STF repetition period N in samples (default: 16).
    energy_eps : float, optional
        Minimum energy floor passed to `stf_autocorrelation` (default: 1e-12).

    Returns
    -------
    detected : bool
        True if a valid correlation plateau is found, False otherwise.
    start_idx : int | None
        Index d where the first confirmed plateau begins, or None if not detected.
    metric : np.ndarray (float64)
        Normalized detection metric M(d) computed over the input signal.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be a float in (0, 1).")
    if min_plateau <= 0:
        raise ValueError("min_plateau must be a positive integer.")
    if lag <= 0:
        raise ValueError("lag must be a positive integer.")
    sig = np.asarray(signal, dtype=np.complex128)
    p, metric, e1, e2 = stf_autocorrelation(
        sig, window_len=window_len, lag=lag, energy_eps=energy_eps
    )
    for d in range(len(metric) - min_plateau + 1):
        if np.all(metric[d : d + min_plateau] >= threshold):
            return True, d, metric
    return False, None, metric


def estimate_coarse_cfo(
    p: np.ndarray,
    start_idx: int,
    offset: int = 32,
    avg_len: int = 32,
    lag: int = N_STF_PERIOD,
    fs: float = FS,
) -> float:
    """
    Estimate coarse Carrier Frequency Offset (CFO) directly from STF autocorrelation P(d).

    Equation (CIE 478 Section 4.2):
        delta_f_coarse = (fs / (2 * pi * lag)) * arg(P_acc)
        where P_acc = sum_{d = eval_start}^{eval_start + avg_len - 1} P(d),
              eval_start = start_idx + offset.

    For fs = 20 MHz and lag N = 16, arg(P_acc) in (-pi, pi] yields an unambiguous
    CFO range of [-fs / (2 * lag), +fs / (2 * lag)] = [-625 kHz, +625 kHz].

    Notes on `offset` and `avg_len`:
    - `detect_packet()` triggers on the rising edge into the STF (typically within
      [d0 - L, d0]). Skipping `offset=32` samples moves the evaluation start squarely
      inside the clean STF plateau, avoiding pre-packet noise.
    - Setting `avg_len=1` evaluates a single point `P[start_idx + offset]`. Setting
      `avg_len=32` coherently sums `P(d)` across the STF plateau with zero extra
      complex multiplications, reducing AWGN phase estimation variance while staying
      well inside the 160-sample STF.

    Parameters
    ----------
    p : np.ndarray
        1D complex delayed autocorrelation array P(d) returned by `stf_autocorrelation()`.
    start_idx : int
        Detected packet start index returned by `detect_packet()`.
    offset : int, optional
        Number of samples to skip past `start_idx` before evaluating P(d) (default: 32).
    avg_len : int, optional
        Number of consecutive P(d) values to coherently sum (default: 32; use 1 for
        single-point estimation).
    lag : int, optional
        STF repetition period N in samples (default: 16).
    fs : float, optional
        Baseband sampling rate in Hz (default: 20e6).

    Returns
    -------
    cfo_hz : float
        Estimated coarse CFO in Hz within [-fs / (2 * lag), +fs / (2 * lag)].
    """
    p_arr = np.asarray(p, dtype=np.complex128)
    if p_arr.ndim != 1:
        raise ValueError("p must be a 1D array.")
    if start_idx < 0:
        raise ValueError("start_idx must be non-negative.")
    if offset < 0:
        raise ValueError("offset must be non-negative.")
    if avg_len <= 0:
        raise ValueError("avg_len must be a positive integer.")
    if lag <= 0:
        raise ValueError("lag must be a positive integer.")
    if fs <= 0:
        raise ValueError("fs must be positive.")

    eval_start = start_idx + offset
    eval_end = eval_start + avg_len
    if eval_end > len(p_arr):
        raise ValueError(
            f"Evaluation slice [{eval_start}:{eval_end}] exceeds p length ({len(p_arr)})."
        )

    p_acc = np.sum(p_arr[eval_start:eval_end])
    if np.abs(p_acc) == 0.0:
        return 0.0
    return float((fs / (2.0 * np.pi * lag)) * np.angle(p_acc))


def compensate_cfo(
    signal: np.ndarray,
    cfo_hz: float,
    fs: float = FS,
    initial_phase: float = 0.0,
) -> np.ndarray:
    """
    Compensate Carrier Frequency Offset (CFO) using an NCO complex phasor.

    Equation (CIE 478 Section 4.2):
        r_c[n] = r[n] * exp(-j * (2 * pi * cfo_hz * n / fs + initial_phase)),
        for n = 0, ..., len(signal) - 1.

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream r[n].
    cfo_hz : float
        Estimated CFO in Hz to remove.
    fs : float, optional
        Baseband sampling rate in Hz (default: 20e6).
    initial_phase : float, optional
        Initial NCO phase offset phi_0 in radians (default: 0.0).

    Returns
    -------
    compensated : np.ndarray (complex128)
        CFO-compensated complex baseband signal r_c[n].

    Implementation guide:
      1. Cast `sig = np.asarray(signal, dtype=np.complex128)` and validate `sig.ndim == 1`
         and `fs > 0` (raising `ValueError` otherwise).
      2. Build sample index vector `n = np.arange(len(sig), dtype=np.float64)`.
      3. Compute counter-rotating phasor:
           `phasor = np.exp(-1j * (2.0 * np.pi * cfo_hz * n / fs + initial_phase))`
      4. Return `sig * phasor`.
    """
    sig = np.asarray(signal, dtype=np.complex128)
    if sig.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if fs <= 0:
        raise ValueError("fs must be positive.")

    n = np.arange(len(sig), dtype=np.float64)
    phasor = np.exp(-1j * (2.0 * np.pi * cfo_hz * n / fs + initial_phase))
    return sig * phasor
