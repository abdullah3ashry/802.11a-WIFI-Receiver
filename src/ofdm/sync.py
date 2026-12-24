"""
Synchronization Front-End and Precision Sync Modules for IEEE 802.11a OFDM Receiver.
Reference: CIE 478 Project Specification, Sections 4.1 (STF Packet Detection),
4.2 (Coarse CFO), 4.3 (LTF Timing), 4.4 (Fine CFO), & 4.5 (CP Symbol Timing).
"""

import numpy as np
from ofdm.constants import FS, N_CP, N_FFT, N_LTF_SYM, N_STF_PERIOD, N_SYM
from ofdm.preamble import generate_ltf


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


# ---------------------------------------------------------------------------
# Milestone 3 — Task 3: LTF-Based Packet Timing Acquisition
# ---------------------------------------------------------------------------
def ltf_cross_correlation(
    signal: np.ndarray,
    ltf_ref: np.ndarray | None = None,
    energy_eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the LTF matched-filter cross-correlation C(d) and normalized metric M_LTF(d).

    Equations (CIE 478 Section 4.3, reference length M = 64):
        C(d)     = sum_{n=0}^{M-1} r[d + n] * conj(t_ltf[n])
        E(d)     = sum_{n=0}^{M-1} |r[d + n]|^2
        E_ref    = sum_{n=0}^{M-1} |t_ltf[n]|^2
        M_LTF(d) = |C(d)|^2 / (E(d) * E_ref)  if E(d) > eps and E_ref > eps else 0

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream (typically coarse-CFO compensated r_c[n]).
    ltf_ref : np.ndarray | None, optional
        1D complex reference time-domain LTF symbol (default: 64-sample t_ltf_64 from
        `generate_ltf()`).
    energy_eps : float, optional
        Minimum energy floor on E(d) and E_ref to guard against zero/very low energy
        (default: 1e-12).

    Returns
    -------
    corr : np.ndarray (complex128)
        Raw complex cross-correlation C(d) of length len(signal) - len(ltf_ref) + 1.
    metric : np.ndarray (float64)
        Energy-normalized correlation metric M_LTF(d) in [0.0, 1.0].
    """
    r = np.asarray(signal, dtype=np.complex128)
    if r.ndim != 1:
        raise ValueError("signal must be a 1D array.")

    if ltf_ref is None:
        _, ref = generate_ltf()
    else:
        ref = np.asarray(ltf_ref, dtype=np.complex128)

    if ref.ndim != 1 or len(ref) == 0:
        raise ValueError("ltf_ref must be a non-empty 1D array.")
    if len(r) < len(ref):
        raise ValueError(
            f"signal length ({len(r)}) must be at least ltf_ref length ({len(ref)})."
        )

    corr = np.correlate(r, ref, mode="valid")
    power = np.abs(r) ** 2
    kernel = np.ones(len(ref), dtype=np.float64)
    energy = np.convolve(power, kernel, mode="valid")
    ref_energy = float(np.sum(np.abs(ref) ** 2))

    metric = np.zeros(len(corr), dtype=np.float64)
    if ref_energy > energy_eps:
        valid = energy > energy_eps
        metric[valid] = (np.abs(corr[valid]) ** 2) / (energy[valid] * ref_energy)
        metric = np.clip(metric, 0.0, 1.0)

    return corr, metric


def acquire_ltf_timing(
    signal: np.ndarray,
    search_start: int = 0,
    search_end: int | None = None,
    ltf_ref: np.ndarray | None = None,
    method: str = "dual_normalized",
    peak_rule: str = "first_peak",
    first_peak_ratio: float = 0.4,
    first_peak_lookback: int = N_CP,
    energy_eps: float = 1e-12,
) -> tuple[int, int, np.ndarray]:
    """
    Acquire sample-accurate packet timing (T1 and T2 start indices) using LTF correlation.

    Compares candidate timing positions inside `[search_start, search_end)` and locates
    the first 64-sample LTF symbol `t1_idx` together with the second symbol `t2_idx = t1_idx + 64`.

    Supported `method` options (for Engineering Decision Matrix evaluation):
      - `"dual_normalized"` (default): maximizes `M_LTF[d] + M_LTF[d + 64]`. Scale-invariant
        against amplitude/interference bursts and immune to confusing T2 for T1.
      - `"dual_raw"`: maximizes `|C[d]| + |C[d + 64]|` (unnormalized matched filter).
      - `"single_normalized"`: maximizes `M_LTF[d]` alone (can confuse T2 with T1 under AWGN).

    Supported `peak_rule` options (multipath comparison):
      - `"first_peak"` (default): after locating the strongest peak `peak_offset`, scans back up
        to `first_peak_lookback` samples (bounded inside the CP to avoid the -64 GI2
        sidelobe) and picks the earliest index whose score reaches
        `first_peak_ratio * score[peak_offset]`.
      - `"argmax"`: selects the global maximum (strongest multipath tap).

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream (typically coarse-CFO compensated r_c[n]).
    search_start : int, optional
        Inclusive lower bound index for candidate `t1_idx` (default: 0).
    search_end : int | None, optional
        Exclusive upper bound index for candidate `t1_idx`. If None, searches up to
        the largest valid index in `signal`.
    ltf_ref : np.ndarray | None, optional
        1D complex reference LTF symbol (default: 64-sample t_ltf_64 from `generate_ltf()`).
    method : str, optional
        Peak-selection method: `"dual_normalized"` (default), `"dual_raw"`, or
        `"single_normalized"`.
    peak_rule : str, optional
        Peak-picking rule: `"first_peak"` (default) or `"argmax"`.
    first_peak_ratio : float, optional
        Fraction of peak score in (0, 1] used by `"first_peak"` (default: 0.4).
    first_peak_lookback : int, optional
        Maximum lookback samples before global peak for `"first_peak"` (default: N_CP = 16).
    energy_eps : float, optional
        Minimum energy floor passed to `ltf_cross_correlation` (default: 1e-12).

    Returns
    -------
    t1_idx : int
        Estimated starting sample index of the first 64-sample LTF symbol (T1).
    t2_idx : int
        Estimated starting sample index of the second 64-sample LTF symbol (T1 + 64).
    metric : np.ndarray (float64)
        Energy-normalized cross-correlation metric M_LTF(d) returned by `ltf_cross_correlation()`.
    """
    if isinstance(search_start, bool) or not isinstance(search_start, (int, np.integer)):
        raise ValueError("search_start must be an integer.")
    start = int(search_start)
    if start < 0:
        raise ValueError("search_start must be non-negative.")

    if method not in ("dual_normalized", "dual_raw", "single_normalized"):
        raise ValueError(
            "method must be 'dual_normalized', 'dual_raw', or 'single_normalized'."
        )
    if peak_rule not in ("argmax", "first_peak"):
        raise ValueError("peak_rule must be 'argmax' or 'first_peak'.")
    if not (0.0 < first_peak_ratio <= 1.0):
        raise ValueError("first_peak_ratio must be in (0, 1].")
    if first_peak_lookback < 0:
        raise ValueError("first_peak_lookback must be >= 0.")

    corr, metric = ltf_cross_correlation(
        signal, ltf_ref=ltf_ref, energy_eps=energy_eps
    )
    ref_len = N_LTF_SYM if ltf_ref is None else len(np.asarray(ltf_ref))
    max_end = len(metric) if method == "single_normalized" else len(metric) - ref_len

    if search_end is None:
        end = max_end
    else:
        if isinstance(search_end, bool) or not isinstance(search_end, (int, np.integer)):
            raise ValueError("search_end must be an integer or None.")
        end = int(search_end)

    if end <= start or end > max_end:
        raise ValueError(
            f"Invalid search window [{start}, {end}); must satisfy 0 <= start < end <= {max_end}."
        )

    if method == "dual_normalized":
        score = metric[start:end] + metric[start + ref_len : end + ref_len]
    elif method == "dual_raw":
        mag = np.abs(corr)
        score = mag[start:end] + mag[start + ref_len : end + ref_len]
    else:
        score = metric[start:end]

    peak_offset = int(np.argmax(score))
    if peak_rule == "first_peak":
        win_start = max(0, peak_offset - int(first_peak_lookback))
        thresh = float(first_peak_ratio) * float(score[peak_offset])
        hits = np.flatnonzero(score[win_start : peak_offset + 1] >= thresh)
        chosen_offset = win_start + int(hits[0]) if len(hits) > 0 else peak_offset
    else:
        chosen_offset = peak_offset

    t1_idx = start + chosen_offset
    t2_idx = t1_idx + ref_len
    return t1_idx, t2_idx, metric


# ---------------------------------------------------------------------------
# Milestone 3 — Task 4: Fine CFO Estimation Using the LTF
# ---------------------------------------------------------------------------
def estimate_fine_cfo(
    signal: np.ndarray,
    t1_idx: int,
    ltf_len: int = N_LTF_SYM,
    fs: float = FS,
) -> float:
    """
    Estimate fine residual CFO using the two consecutive 64-sample LTF symbols (T1 and T2).

    Equation (CIE 478 Section 4.4, N_LTF = 64):
        P_LTF(d) = sum_{n=0}^{63} r_c[d + n + 64] * conj(r_c[d + n])
        delta_f_fine = (fs / (2 * pi * 64)) * arg(P_LTF(d))

    For fs = 20 MHz and N_LTF = 64, the unambiguous residual CFO range is
    [-fs / (2 * 64), +fs / (2 * 64)] = [-156.25 kHz, +156.25 kHz].

    Important:
        `t1_idx` must point to the start of the first 64-sample LTF symbol (T1),
        not to the preceding 32-sample guard interval GI2 (which can contain STF echoes).

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received stream (typically coarse-CFO compensated r_c[n]).
    t1_idx : int
        Starting sample index of the first 64-sample LTF symbol (T1).
    ltf_len : int, optional
        Single LTF symbol length in samples (default: 64).
    fs : float, optional
        Baseband sampling rate in Hz (default: 20e6).

    Returns
    -------
    fine_cfo_hz : float
        Estimated residual CFO in Hz within [-fs / (2 * ltf_len), +fs / (2 * ltf_len)].
    """
    r = np.asarray(signal, dtype=np.complex128)
    if r.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if isinstance(t1_idx, bool) or not isinstance(t1_idx, (int, np.integer)):
        raise ValueError("t1_idx must be an integer.")
    d = int(t1_idx)
    if d < 0:
        raise ValueError("t1_idx must be non-negative.")
    if ltf_len <= 0:
        raise ValueError("ltf_len must be a positive integer.")
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if d + 2 * ltf_len > len(r):
        raise ValueError(
            f"LTF slice [{d}:{d + 2 * ltf_len}] exceeds signal length ({len(r)})."
        )

    t1 = r[d : d + ltf_len]
    t2 = r[d + ltf_len : d + 2 * ltf_len]
    p_ltf = np.sum(t2 * np.conj(t1))
    if np.abs(p_ltf) == 0.0:
        return 0.0
    return float((fs / (2.0 * np.pi * ltf_len)) * np.angle(p_ltf))


# ---------------------------------------------------------------------------
# Milestone 3 — Task 5: CP-Based OFDM Symbol Timing
# ---------------------------------------------------------------------------
def cp_correlation(
    signal: np.ndarray,
    cp_len: int = N_CP,
    fft_len: int = N_FFT,
    energy_eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the Cyclic Prefix (CP) sliding correlation P_CP(d) and normalized metric M_CP(d).

    Equations (CIE 478 Section 4.5, N_CP = 16, N_FFT = 64):
        P_CP(d) = sum_{n=0}^{N_CP-1} r[d + n + N_FFT] * conj(r[d + n])
        E_1(d)  = sum_{n=0}^{N_CP-1} |r[d + n]|^2
        E_2(d)  = sum_{n=0}^{N_CP-1} |r[d + n + N_FFT]|^2
        M_CP(d) = |P_CP(d)|^2 / (E_1(d) * E_2(d))  if E_1(d) > eps and E_2(d) > eps else 0

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received sample stream.
    cp_len : int, optional
        Cyclic prefix length N_CP in samples (default: 16).
    fft_len : int, optional
        Useful OFDM symbol length N_FFT in samples (default: 64).
    energy_eps : float, optional
        Minimum energy floor to guard against zero/very low energy (default: 1e-12).

    Returns
    -------
    p_cp : np.ndarray (complex128)
        Complex CP correlation P_CP(d) of length len(signal) - cp_len - fft_len + 1.
    metric_cp : np.ndarray (float64)
        Energy-normalized CP correlation metric M_CP(d) in [0.0, 1.0].
    """
    r = np.asarray(signal, dtype=np.complex128)
    if r.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if cp_len <= 0:
        raise ValueError("cp_len must be a positive integer.")
    if fft_len <= 0:
        raise ValueError("fft_len must be a positive integer.")
    if len(r) < cp_len + fft_len:
        raise ValueError(
            f"signal length ({len(r)}) must be at least cp_len + fft_len ({cp_len + fft_len})."
        )

    prod = r[fft_len:] * np.conj(r[:-fft_len])
    power = np.abs(r) ** 2
    kernel = np.ones(cp_len, dtype=np.float64)

    p_cp = np.convolve(prod, kernel, mode="valid")
    e1 = np.convolve(power[:-fft_len], kernel, mode="valid")
    e2 = np.convolve(power[fft_len:], kernel, mode="valid")

    denom = e1 * e2
    metric_cp = np.zeros_like(denom, dtype=np.float64)
    valid = (e1 > energy_eps) & (e2 > energy_eps)
    metric_cp[valid] = (np.abs(p_cp[valid]) ** 2) / denom[valid]
    metric_cp = np.clip(metric_cp, 0.0, 1.0)
    return p_cp, metric_cp


def estimate_cp_symbol_timing(
    signal: np.ndarray,
    num_symbols: int = 1,
    symbol_len: int = N_SYM,
    cp_len: int = N_CP,
    fft_len: int = N_FFT,
    search_start: int = 0,
    search_end: int | None = None,
    metric_mode: str = "normalized",
    energy_eps: float = 1e-12,
) -> tuple[int, np.ndarray]:
    """
    Estimate OFDM symbol start timing using CP periodicity, optionally averaged
    across `num_symbols` consecutive symbols separated by `symbol_len` (80 samples).

    Note (CIE 478 Section 4.5):
        CP-based timing is intended for OFDM symbol timing and tracking rather than
        standalone initial packet acquisition, because a single 16-sample CP over
        unknown data has much lower SNR than the 64-sample LTF matched filter.

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband sample stream containing one or more OFDM symbols.
    num_symbols : int, optional
        Number of consecutive symbols (spaced by `symbol_len`) to average (default: 1).
    symbol_len : int, optional
        Total OFDM symbol length in samples (default: 80 = N_CP + N_FFT).
    cp_len : int, optional
        Cyclic prefix length N_CP (default: 16).
    fft_len : int, optional
        Useful symbol length N_FFT (default: 64).
    search_start : int, optional
        Inclusive start index for candidate symbol start `d` (default: 0).
    search_end : int | None, optional
        Exclusive end index for candidate symbol start `d` (default: None -> max valid).
    metric_mode : str, optional
        `"normalized"` (averages M_CP) or `"magnitude"` (averages |P_CP|) (default: `"normalized"`).
    energy_eps : float, optional
        Minimum energy floor passed to `cp_correlation` (default: 1e-12).

    Returns
    -------
    sym_start : int
        Estimated start index of the first OFDM symbol (beginning of its CP) in `[search_start, search_end)`.
    score : np.ndarray (float64)
        1D timing metric array over all valid candidate indices `[0, max_end)`.
    """
    if isinstance(num_symbols, bool) or not isinstance(num_symbols, (int, np.integer)):
        raise ValueError("num_symbols must be an integer.")
    n_sym = int(num_symbols)
    if n_sym <= 0:
        raise ValueError("num_symbols must be >= 1.")
    if symbol_len <= 0:
        raise ValueError("symbol_len must be a positive integer.")
    if metric_mode not in ("normalized", "magnitude"):
        raise ValueError("metric_mode must be 'normalized' or 'magnitude'.")
    if isinstance(search_start, bool) or not isinstance(search_start, (int, np.integer)):
        raise ValueError("search_start must be an integer.")
    start = int(search_start)
    if start < 0:
        raise ValueError("search_start must be non-negative.")

    p_cp, metric_cp = cp_correlation(
        signal, cp_len=cp_len, fft_len=fft_len, energy_eps=energy_eps
    )
    base = metric_cp if metric_mode == "normalized" else np.abs(p_cp)

    span = (n_sym - 1) * symbol_len
    max_end = len(base) - span
    if max_end <= 0:
        raise ValueError(
            f"signal is too short for {n_sym} symbols of length {symbol_len}."
        )

    score = np.zeros(max_end, dtype=np.float64)
    for m in range(n_sym):
        shift = m * symbol_len
        score += base[shift : shift + max_end]
    score /= float(n_sym)

    if search_end is None:
        end = max_end
    else:
        if isinstance(search_end, bool) or not isinstance(search_end, (int, np.integer)):
            raise ValueError("search_end must be an integer or None.")
        end = int(search_end)

    if end <= start or end > max_end:
        raise ValueError(
            f"Invalid search window [{start}, {end}); must satisfy 0 <= start < end <= {max_end}."
        )

    sym_start = start + int(np.argmax(score[start:end]))
    return sym_start, score
