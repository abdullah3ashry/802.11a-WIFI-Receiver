"""
Channel Estimation and Frequency-Domain Equalization for IEEE 802.11a OFDM Receiver.
Reference: CIE 478 Project Specification, Section 4.6 (Task 6) and
IEEE Std 802.11a-1999, Clause 17.3.
"""

import numpy as np
from ofdm.constants import (
    DATA_SUBCARRIERS,
    LTF_K,
    LTF_VALS,
    N_CP,
    N_FFT,
    PILOT_BASE,
    PILOT_POLARITY_SEQ,
    PILOT_SUBCARRIERS,
)

# 52 active subcarriers k in [-26, -1] U [1, 26] (excluding DC k = 0)
ACTIVE_SUBCARRIERS = LTF_K[LTF_K != 0]
ACTIVE_LTF_VALS = LTF_VALS[LTF_K != 0]


def remove_cp_and_fft(
    symbol: np.ndarray,
    cp_offset: int = N_CP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove the cyclic prefix, compute the 64-point FFT, and extract data/pilot bins.

    Parameters
    ----------
    symbol : np.ndarray
        1D complex baseband OFDM symbol slice containing at least
        `cp_offset + N_FFT` samples (typically an 80-sample symbol).
    cp_offset : int, optional
        Start index of the 64-sample FFT window within `symbol`, in `[0, N_CP]`
        (default: `N_CP = 16`). Setting `cp_offset < N_CP` shifts the FFT window
        earlier inside the cyclic prefix to absorb multipath delay spread without
        inter-symbol interference.

    Returns
    -------
    fft_bins : np.ndarray (complex128, shape=(64,))
        Full 64-point FFT output in standard FFT bin order (`k % 64`).
    data_syms : np.ndarray (complex128, shape=(48,))
        Extracted complex symbols on the 48 `DATA_SUBCARRIERS`.
    pilot_syms : np.ndarray (complex128, shape=(4,))
        Extracted complex symbols on the 4 `PILOT_SUBCARRIERS`.
    """
    sym = np.asarray(symbol, dtype=np.complex128)
    if sym.ndim != 1:
        raise ValueError("symbol must be a 1D array.")
    if (
        isinstance(cp_offset, bool)
        or not isinstance(cp_offset, (int, np.integer))
        or not (0 <= cp_offset <= N_CP)
    ):
        raise ValueError(f"cp_offset must be an integer in [0, {N_CP}].")

    offset = int(cp_offset)
    if len(sym) < offset + N_FFT:
        raise ValueError(
            f"symbol length ({len(sym)}) must be at least cp_offset + N_FFT ({offset + N_FFT})."
        )

    time_64 = sym[offset : offset + N_FFT]
    fft_bins = np.fft.fft(time_64)
    data_syms = fft_bins[DATA_SUBCARRIERS % N_FFT]
    pilot_syms = fft_bins[PILOT_SUBCARRIERS % N_FFT]
    return fft_bins, data_syms, pilot_syms


def estimate_channel_ltf(
    ltf_t1: np.ndarray,
    ltf_t2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Estimate the 64-bin frequency-domain channel H[k] and noise variance from LTF T1 & T2.

    Equations (CIE 478 Section 4.6):
        Y1 = FFT(ltf_t1),  Y2 = FFT(ltf_t2)
        Y_avg = 0.5 * (Y1 + Y2)
        H_est[k] = Y_avg[k] / L[k]   for k in ACTIVE_SUBCARRIERS (0 on DC & guards)
        noise_var = 0.5 * mean(|Y1[k] - Y2[k]|^2)  over k in ACTIVE_SUBCARRIERS

    Averaging T1 and T2 halves the channel-estimation noise variance (3 dB gain),
    while taking their difference cancels the deterministic channel + LTF signal
    completely (`Y1[k] - Y2[k] = W1[k] - W2[k]`), yielding an unbiased estimate of
    the per-subcarrier frequency-domain noise variance `sigma_n^2` for MMSE.

    Parameters
    ----------
    ltf_t1 : np.ndarray
        First 64-sample LTF symbol T1 (after GI2 removal and CFO compensation).
    ltf_t2 : np.ndarray
        Second 64-sample LTF symbol T2 (64 samples immediately following T1).

    Returns
    -------
    h_est : np.ndarray (complex128, shape=(64,))
        Estimated channel frequency response in 64-point FFT bin order (`k % 64`),
        with zeros on DC (`k = 0`) and guard subcarriers.
    noise_var : float
        Estimated per-subcarrier complex noise variance `sigma_n^2 >= 0.0`.

    Implementation guide:
      1. Cast `t1 = np.asarray(ltf_t1, dtype=np.complex128)` and
         `t2 = np.asarray(ltf_t2, dtype=np.complex128)`. Validate both are 1D
         arrays of length `N_FFT` (64), raising `ValueError` otherwise.
      2. Compute `y1 = np.fft.fft(t1)` and `y2 = np.fft.fft(t2)`.
      3. Average `y_avg = 0.5 * (y1 + y2)`.
      4. Allocate `h_est = np.zeros(N_FFT, dtype=np.complex128)` and populate
         active bins `active_bins = ACTIVE_SUBCARRIERS % N_FFT`:
         `h_est[active_bins] = y_avg[active_bins] / ACTIVE_LTF_VALS`.
      5. Compute `diff = y1[active_bins] - y2[active_bins]` and
         `noise_var = float(0.5 * np.mean(np.abs(diff) ** 2))`.
      6. Return `(h_est, noise_var)`.
    """
    t1 = np.asarray(ltf_t1, dtype=np.complex128)
    t2 = np.asarray(ltf_t2, dtype=np.complex128)
    if t1.ndim != 1 or t2.ndim != 1 or len(t1) != N_FFT or len(t2) != N_FFT:
        raise ValueError(f"ltf_t1 and ltf_t2 must be 1D arrays of length {N_FFT}.")
    y1 = np.fft.fft(t1)
    y2 = np.fft.fft(t2)
    y_avg = 0.5 * (y1 + y2)
    h_est = np.zeros(N_FFT, dtype=np.complex128)
    active_bins = ACTIVE_SUBCARRIERS % N_FFT
    h_est[active_bins] = y_avg[active_bins] / ACTIVE_LTF_VALS
    diff = y1[active_bins] - y2[active_bins]
    noise_var = float(0.5 * np.mean(np.abs(diff) ** 2))
    return h_est, noise_var


def equalize_zf(
    rx_syms: np.ndarray,
    h_syms: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Perform Zero-Forcing (ZF) frequency-domain equalization per subcarrier.

    Equation (CIE 478 Section 4.6):
        X_hat_ZF[k] = Y[k] / H_hat[k],   for |H_hat[k]| > eps (else 0).

    Parameters
    ----------
    rx_syms : np.ndarray
        1D complex received frequency-domain symbols Y[k] (e.g., 64 FFT bins,
        48 data subcarriers, or 52 active subcarriers).
    h_syms : np.ndarray
        1D complex estimated channel frequency response H_hat[k] matching `rx_syms`.
    eps : float, optional
        Magnitude floor below which subcarriers are zeroed instead of inverted
        (default: 1e-12).

    Returns
    -------
    eq_syms : np.ndarray (complex128)
        Equalized complex symbols with the same shape as `rx_syms`.
    """
    rx = np.asarray(rx_syms, dtype=np.complex128)
    h = np.asarray(h_syms, dtype=np.complex128)
    if rx.ndim != 1 or h.ndim != 1 or rx.shape != h.shape:
        raise ValueError("rx_syms and h_syms must be 1D arrays of the same length.")
    if eps <= 0.0:
        raise ValueError("eps must be positive.")

    out = np.zeros_like(rx, dtype=np.complex128)
    valid = np.abs(h) > eps
    out[valid] = rx[valid] / h[valid]
    return out


def equalize_mmse(
    rx_syms: np.ndarray,
    h_syms: np.ndarray,
    noise_var: float,
    signal_var: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Perform Minimum Mean-Square Error (MMSE) frequency-domain equalization.

    Equation:
        X_hat_MMSE[k] = (conj(H_hat[k]) / (|H_hat[k]|^2 + noise_var / signal_var)) * Y[k]

    Adding the regularization term `noise_var / signal_var` prevents extreme noise
    amplification at deep spectral nulls where `|H_hat[k]|` is small, and reduces
    exactly to Zero-Forcing (`equalize_zf`) when `noise_var == 0.0`.

    Parameters
    ----------
    rx_syms : np.ndarray
        1D complex received frequency-domain symbols Y[k].
    h_syms : np.ndarray
        1D complex estimated channel frequency response H_hat[k] matching `rx_syms`.
    noise_var : float
        Estimated per-subcarrier noise variance `sigma_n^2 >= 0.0`.
    signal_var : float, optional
        Average transmitted subcarrier symbol variance `E[|X[k]|^2] > 0.0`
        (default: 1.0, matching IEEE 802.11a power-normalized constellations).
    eps : float, optional
        Minimum `|H_hat[k]|` floor for active bins (default: 1e-12).

    Returns
    -------
    eq_syms : np.ndarray (complex128)
        MMSE-equalized complex symbols with the same shape as `rx_syms`.
    """
    rx = np.asarray(rx_syms, dtype=np.complex128)
    h = np.asarray(h_syms, dtype=np.complex128)
    if rx.ndim != 1 or h.ndim != 1 or rx.shape != h.shape:
        raise ValueError("rx_syms and h_syms must be 1D arrays of the same length.")
    if noise_var < 0.0:
        raise ValueError("noise_var must be non-negative.")
    if signal_var <= 0.0:
        raise ValueError("signal_var must be positive.")
    if eps <= 0.0:
        raise ValueError("eps must be positive.")

    denom = np.abs(h) ** 2 + (noise_var / signal_var)
    out = np.zeros_like(rx, dtype=np.complex128)
    valid = (np.abs(h) > eps) & (denom > 0.0)
    out[valid] = (np.conj(h[valid]) / denom[valid]) * rx[valid]
    return out


def track_pilot_phase(
    eq_data: np.ndarray,
    eq_pilots: np.ndarray,
    symbol_index: int,
    pilot_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    Estimate and remove residual Common Phase Error (CPE) using the 4 pilot subcarriers.

    Equations (IEEE 802.11a Clause 17.3.5.9):
        P_m = PILOT_POLARITY_SEQ[symbol_index % 127] * PILOT_BASE
        C_m = sum_{i=0}^{3} w_i * eq_pilots[i] * conj(P_m[i])
        phase_rad = arg(C_m)        (0.0 if |C_m| == 0)
        corrected_data = eq_data * exp(-j * phase_rad)

    Residual CFO after coarse/fine compensation slowly rotates every subcarrier in
    symbol m by a common phase `phi_m`. Correlating the equalized pilots against
    the known BPSK pilot pattern `P_m` estimates `phi_m` per symbol and derotates
    all 48 data symbols before demapping.

    Parameters
    ----------
    eq_data : np.ndarray
        1D complex array of 48 equalized data symbols for symbol `symbol_index`.
    eq_pilots : np.ndarray
        1D complex array of 4 equalized pilot symbols at `[-21, -7, +7, +21]`.
    symbol_index : int
        Non-negative OFDM symbol index (`0` for SIGNAL, `1, 2, ...` for DATA).
    pilot_weights : np.ndarray | None, optional
        Optional 1D array of 4 real non-negative weights `w_i` (e.g., `|H[k_p]|^2`
        to down-weight faded pilots); defaults to uniform weights `[1, 1, 1, 1]`.

    Returns
    -------
    corrected_data : np.ndarray (complex128, shape=(48,))
        Phase-corrected 48 data symbols.
    phase_rad : float
        Estimated common phase error in radians in `(-pi, pi]`.

    Implementation guide:
      1. Cast `data = np.asarray(eq_data, dtype=np.complex128)` and
         `pilots = np.asarray(eq_pilots, dtype=np.complex128)`. Validate `data` is
         1D of length 48 and `pilots` is 1D of length 4 (else raise `ValueError`).
      2. Validate `symbol_index` is a non-negative integer and not a `bool`
         (else raise `ValueError`).
      3. If `pilot_weights is None`, use `weights = np.ones(4, dtype=np.float64)`.
         Otherwise cast `weights = np.asarray(pilot_weights, dtype=np.float64)` and
         validate it is 1D of length 4 with all entries `>= 0.0` (else `ValueError`).
      4. Compute expected pilots:
         `expected_pilots = PILOT_POLARITY_SEQ[int(symbol_index) % len(PILOT_POLARITY_SEQ)] * PILOT_BASE`.
      5. Compute weighted correlation:
         `corr = np.sum(weights * pilots * np.conj(expected_pilots))`.
      6. Compute `phase_rad = 0.0 if np.abs(corr) == 0.0 else float(np.angle(corr))`.
      7. Return `(data * np.exp(-1j * phase_rad), phase_rad)`.
    """
    pilots = np.asarray(eq_pilots, dtype=np.complex128)
    if pilots.ndim != 1 or len(pilots) != 4:
        raise ValueError("eq_pilots must be a 1D array of length 4.")
    data = np.asarray(eq_data, dtype=np.complex128)
    if data.ndim != 1 or len(data) != 48:
        raise ValueError("eq_data must be a 1D array of length 48.")
    if isinstance(symbol_index, bool) or not isinstance(symbol_index, (int, np.integer)) or symbol_index < 0:
        raise ValueError("symbol_index must be a non-negative integer.")
    if pilot_weights is None:
        weights = np.ones(4, dtype=np.float64)
    else:
        weights = np.asarray(pilot_weights, dtype=np.float64)
        if weights.ndim != 1 or len(weights) != 4 or np.any(weights < 0.0):
            raise ValueError("pilot_weights must be a 1D array of length 4 with non-negative entries.")
    expected_pilots = PILOT_POLARITY_SEQ[int(symbol_index) % len(PILOT_POLARITY_SEQ)] * PILOT_BASE
    corr = np.sum(weights * pilots * np.conj(expected_pilots))
    phase_rad = 0.0 if np.abs(corr) == 0.0 else float(np.angle(corr))
    return data * np.exp(-1j * phase_rad), phase_rad
