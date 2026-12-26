"""
Integrated IEEE 802.11a OFDM Baseband Receiver (Phase II).
Reference: CIE 478 Project Specification, Section 5 (Receiver Integration &
System-Level Testing).

Wires all independently verified Phase I modules (plus optional Stage 0 AGC)
in end-to-end order:
  - Stage 0: Optional Automatic Gain Control (AGC)(src/ofdm/agc.py)
  - Stage 1: STF Packet Detection                (src/ofdm/sync.py)
  - Stage 2: STF Coarse CFO Est. & Compensation  (src/ofdm/sync.py)
  - Stage 3: LTF Packet Timing Acquisition       (src/ofdm/sync.py)
  - Stage 4: LTF Fine CFO Est. & Compensation    (src/ofdm/sync.py)
  - Stage 5: LTF Channel & Noise Estimation      (src/ofdm/equalizer.py)
  - Stage 6: SIGNAL Decoding & Header Parsing    (src/ofdm/equalizer.py, decoder.py)
  - Stage 7: CP Symbol-Timing Consistency Check  (src/ofdm/sync.py)
  - Stage 8: DATA Decoding & PSDU Recovery       (src/ofdm/equalizer.py, decoder.py)
"""

from dataclasses import dataclass
import math

import numpy as np
from ofdm.agc import run_agc
from ofdm.constants import (
    DATA_SUBCARRIERS,
    FS,
    N_CP,
    N_FFT,
    N_LTF_SYM,
    N_STF_PERIOD,
    N_SYM,
    PILOT_SUBCARRIERS,
    RATE_PARAMS,
)
from ofdm.decoder import (
    deinterleave,
    demap_symbols_hard,
    demap_symbols_soft,
    parse_signal_bits,
    recover_psdu,
    viterbi_decode,
)
from ofdm.equalizer import (
    equalize_mmse,
    equalize_zf,
    estimate_channel_ltf,
    remove_cp_and_fft,
    track_pilot_phase,
)
from ofdm.sync import (
    acquire_ltf_timing,
    compensate_cfo,
    detect_packet,
    estimate_coarse_cfo,
    estimate_cp_symbol_timing,
    estimate_fine_cfo,
    stf_autocorrelation,
)


@dataclass
class ReceiverResult:
    """
    Structured output of the integrated receiver capturing every stage's estimates
    so system-level tests can verify timing, CFO, channel, and payload recovery.
    """

    # Stage 0: Automatic Gain Control (Optional Bonus)
    agc_enabled: bool = True
    agc_gain: float | None = None
    agc_lock_idx: int | None = None

    # Stage 1: Packet Detection
    detected: bool = False
    stf_start_idx: int | None = None

    # Stage 2: Coarse CFO
    coarse_cfo_hz: float | None = None

    # Stage 3: LTF Timing
    t1_idx: int | None = None
    t2_idx: int | None = None

    # Stage 4: Fine CFO & Total CFO
    fine_cfo_hz: float | None = None
    total_cfo_hz: float | None = None

    # Stage 5: Channel & Noise Estimation
    h_est: np.ndarray | None = None
    noise_var: float | None = None

    # Stage 6: SIGNAL Header
    rate_mbps: int | None = None
    length_bytes: int | None = None
    signal_valid: bool = False

    # Stage 7: CP Symbol Timing Consistency
    sig_start_idx: int | None = None
    cp_sym_start_idx: int | None = None

    # Stage 8: DATA & PSDU Recovery
    scrambler_seed: int | None = None
    psdu: bytes | None = None

    # Diagnostic reason if any stage aborts early
    error_reason: str | None = None


def ber_upper_bound(num_bits: int, confidence: float = 0.95) -> float:
    """
    Compute the exact one-sided binomial upper confidence bound on BER when
    zero bit errors are observed out of `num_bits` tested bits (CIE 478 Section 5.2).

    Derivation:
        P(0 errors | BER = p) = (1 - p)^N <= 1 - confidence
        => p_upper = 1 - (1 - confidence)^(1 / N)   (~= 3 / N at 95% confidence).
    """
    if isinstance(num_bits, bool) or not isinstance(num_bits, (int, np.integer)) or num_bits <= 0:
        raise ValueError("num_bits must be a positive integer.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    return float(1.0 - (1.0 - confidence) ** (1.0 / int(num_bits)))


def receive_packet(
    signal: np.ndarray,
    *,
    fs: float = FS,
    stf_window_len: int = 32,
    stf_threshold: float = 0.4,
    stf_min_plateau: int = 16,
    cp_offset: int = N_CP,
    equalizer: str = "zf",
    soft_viterbi: bool = True,
    enable_agc: bool = True,
    agc_target_power: float = 0.0625,
    agc_alpha: float = 0.125,
    agc_mu: float = 0.25,
    agc_freeze_on_detect: bool = True,
) -> ReceiverResult:
    """
    Run the complete 9-stage IEEE 802.11a OFDM receiver on a complex baseband stream.

    Parameters
    ----------
    signal : np.ndarray
        1D complex baseband received I/Q sample stream.
    fs : float, optional
        Baseband sampling rate in Hz (default: 20e6).
    stf_window_len : int, optional
        STF autocorrelation window length L (default: 32).
    stf_threshold : float, optional
        STF normalized detection threshold gamma (default: 0.4).
    stf_min_plateau : int, optional
        Minimum consecutive STF samples >= threshold (default: 16).
    cp_offset : int, optional
        64-point FFT window offset inside each 80-sample symbol, in `[0, 16]`
        (default: `16`). Any early shift `16 - cp_offset` is applied identically
        to LTF `T1`/`T2` inside `GI2` so the linear phase ramp cancels cleanly.
    equalizer : str, optional
        Frequency-domain equalizer: `"zf"` (default, paired with `|H|^2` CSI
        weighting for soft Viterbi) or `"mmse"`.
    soft_viterbi : bool, optional
        If True (default), use CSI-weighted soft max-log LLRs in Viterbi;
        if False, use hard bit slicing.
    enable_agc : bool, optional
        If True (default), apply Stage 0 Automatic Gain Control before STF
        packet detection (`src/ofdm/agc.py`).
    agc_target_power : float, optional
        AGC target regulated output power (default: 0.0625 = -12 dBFS).
    agc_alpha : float, optional
        AGC causal EMA power-averaging factor (default: 0.125).
    agc_mu : float, optional
        AGC log-domain gain-update step size (default: 0.25).
    agc_freeze_on_detect : bool, optional
        If True (default), lock the AGC gain permanently at the exact causal
        STF confirmation sample so LTF and DATA experience identical constant gain.

    Returns
    -------
    result : ReceiverResult
        Dataclass containing intermediate sync/channel estimates and recovered `psdu`.
    """
    rx = np.asarray(signal, dtype=np.complex128)
    if rx.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if fs <= 0.0:
        raise ValueError("fs must be positive.")
    if equalizer not in ("zf", "mmse"):
        raise ValueError("equalizer must be 'zf' or 'mmse'.")
    if (
        isinstance(cp_offset, bool)
        or not isinstance(cp_offset, (int, np.integer))
        or not (0 <= cp_offset <= N_CP)
    ):
        raise ValueError(f"cp_offset must be an integer in [0, {N_CP}].")

    result = ReceiverResult(agc_enabled=bool(enable_agc))

    # ------------------------------------------------------------------
    # Stage 0 & Stage 1: Optional AGC + STF Packet Detection (Bonus + Task 1)
    # ------------------------------------------------------------------
    min_len = stf_window_len + N_STF_PERIOD + stf_min_plateau - 1
    if len(rx) < min_len:
        result.error_reason = (
            f"signal length ({len(rx)}) is too short for STF detection (need >= {min_len})."
        )
        return result

    if enable_agc:
        agc_res = run_agc(
            rx,
            target_power=agc_target_power,
            alpha=agc_alpha,
            mu=agc_mu,
        )
        detected, stf_start_idx, _ = detect_packet(
            agc_res.output,
            window_len=stf_window_len,
            threshold=stf_threshold,
            min_plateau=stf_min_plateau,
        )
        result.detected = detected
        result.stf_start_idx = stf_start_idx

        if not detected or stf_start_idx is None:
            result.agc_gain = agc_res.final_gain
            result.error_reason = "no packet detected by STF plateau detector"
            return result

        if agc_freeze_on_detect:
            confirm_idx = min(
                len(rx) - 1,
                stf_start_idx + stf_window_len + N_STF_PERIOD + stf_min_plateau - 1,
            )
            g_lock = float(agc_res.gain_profile[confirm_idx])
            rx_proc = agc_res.output.copy()
            rx_proc[confirm_idx:] = g_lock * rx[confirm_idx:]
            result.agc_gain = g_lock
            result.agc_lock_idx = confirm_idx
        else:
            rx_proc = agc_res.output
            result.agc_gain = agc_res.final_gain
            result.agc_lock_idx = None
    else:
        rx_proc = rx
        detected, stf_start_idx, _ = detect_packet(
            rx_proc,
            window_len=stf_window_len,
            threshold=stf_threshold,
            min_plateau=stf_min_plateau,
        )
        result.detected = detected
        result.stf_start_idx = stf_start_idx

        if not detected or stf_start_idx is None:
            result.error_reason = "no packet detected by STF plateau detector"
            return result

    # ------------------------------------------------------------------
    # Stage 2: STF Coarse CFO Estimation & NCO Compensation (Task 2)
    # ------------------------------------------------------------------
    coarse_offset = 32
    coarse_avg_len = 32
    p_stf, _, _, _ = stf_autocorrelation(rx_proc, window_len=stf_window_len)
    if stf_start_idx + coarse_offset + coarse_avg_len > len(p_stf):
        result.error_reason = "signal too short for coarse CFO estimation"
        return result

    coarse_cfo_hz = estimate_coarse_cfo(
        p_stf,
        stf_start_idx,
        offset=coarse_offset,
        avg_len=coarse_avg_len,
        fs=fs,
    )
    result.coarse_cfo_hz = coarse_cfo_hz
    rx_coarse = compensate_cfo(rx_proc, coarse_cfo_hz, fs=fs)

    # ------------------------------------------------------------------
    # Stage 3: LTF Packet Timing Acquisition (Task 3)
    # ------------------------------------------------------------------
    search_start = max(0, stf_start_idx + 100)
    max_ltf_end = len(rx_coarse) - 2 * N_LTF_SYM + 1
    search_end = min(max_ltf_end, stf_start_idx + 280)
    if search_end <= search_start:
        result.error_reason = "signal too short for LTF timing acquisition"
        return result

    t1_idx, t2_idx, _ = acquire_ltf_timing(
        rx_coarse,
        search_start=search_start,
        search_end=search_end,
    )
    result.t1_idx = t1_idx
    result.t2_idx = t2_idx

    # ------------------------------------------------------------------
    # Stage 4: LTF Fine CFO Estimation & NCO Compensation (Task 4)
    # ------------------------------------------------------------------
    fine_cfo_hz = estimate_fine_cfo(rx_coarse, t1_idx=t1_idx, fs=fs)
    result.fine_cfo_hz = fine_cfo_hz
    result.total_cfo_hz = coarse_cfo_hz + fine_cfo_hz
    rx_fine = compensate_cfo(rx_coarse, fine_cfo_hz, fs=fs)

    # ------------------------------------------------------------------
    # Stage 5: LTF Channel & Noise Estimation (Task 6)
    # ------------------------------------------------------------------
    early_shift = N_CP - int(cp_offset)
    if t1_idx - early_shift < 0 or t2_idx - early_shift + N_FFT > len(rx_fine):
        result.error_reason = "insufficient samples around LTF for channel estimation"
        return result

    ltf_t1 = rx_fine[t1_idx - early_shift : t1_idx - early_shift + N_FFT]
    ltf_t2 = rx_fine[t2_idx - early_shift : t2_idx - early_shift + N_FFT]
    h_est, noise_var = estimate_channel_ltf(ltf_t1, ltf_t2)
    result.h_est = h_est
    result.noise_var = noise_var

    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT
    h_data = h_est[data_bins]
    h_pilot = h_est[pilot_bins]
    csi_weights = np.abs(h_data) ** 2
    pilot_weights = np.abs(h_pilot) ** 2

    def _equalize_and_track(sym_80: np.ndarray, symbol_index: int) -> np.ndarray:
        _, rx_data, rx_pilots = remove_cp_and_fft(sym_80, cp_offset=cp_offset)
        if equalizer == "mmse":
            eq_data = equalize_mmse(rx_data, h_data, noise_var=noise_var)
            eq_pilots = equalize_mmse(rx_pilots, h_pilot, noise_var=noise_var)
        else:
            eq_data = equalize_zf(rx_data, h_data)
            eq_pilots = equalize_zf(rx_pilots, h_pilot)
        corr_data, _ = track_pilot_phase(
            eq_data,
            eq_pilots,
            symbol_index=symbol_index,
            pilot_weights=pilot_weights,
        )
        return corr_data

    # ------------------------------------------------------------------
    # Stage 6: SIGNAL Symbol Decoding & Header Parsing (Tasks 6 & 7)
    # ------------------------------------------------------------------
    sig_start = t1_idx + 2 * N_LTF_SYM  # T2 ends here; SIGNAL begins at t1_idx + 128
    result.sig_start_idx = sig_start
    if sig_start + N_SYM > len(rx_fine):
        result.error_reason = "signal too short for SIGNAL OFDM symbol"
        return result

    sig_data = _equalize_and_track(rx_fine[sig_start : sig_start + N_SYM], symbol_index=0)
    if soft_viterbi:
        sig_demapped = demap_symbols_soft(sig_data, "BPSK", csi_weights=csi_weights)
    else:
        sig_demapped = demap_symbols_hard(sig_data, "BPSK")
    sig_deint = deinterleave(sig_demapped, n_bpsc=1, n_cbps=48)
    sig_bits = viterbi_decode(
        sig_deint, coding_rate="1/2", soft=soft_viterbi, terminated=True
    )
    rate_mbps, length_bytes, signal_valid = parse_signal_bits(sig_bits)
    result.rate_mbps = rate_mbps
    result.length_bytes = length_bytes
    result.signal_valid = signal_valid

    if not signal_valid:
        result.error_reason = (
            f"invalid SIGNAL header (rate={rate_mbps}, length={length_bytes})"
        )
        return result

    params = RATE_PARAMS[rate_mbps]
    n_data_syms = math.ceil((16 + 8 * length_bytes + 6) / params["n_dbps"])
    data_end = sig_start + (1 + n_data_syms) * N_SYM
    if data_end > len(rx_fine):
        result.error_reason = (
            f"signal too short for {n_data_syms} DATA symbols "
            f"(need {data_end} samples, have {len(rx_fine)})"
        )
        return result

    # ------------------------------------------------------------------
    # Stage 7: CP Symbol-Timing Consistency Check (Task 5)
    # ------------------------------------------------------------------
    cp_n_syms = min(6, 1 + n_data_syms)
    max_cp_end = len(rx_fine) - cp_n_syms * N_SYM + 1
    cp_search_start = max(t2_idx, sig_start - 32)
    cp_search_end = min(max_cp_end, sig_start + 32)
    if cp_search_end > cp_search_start:
        cp_sym_start, _ = estimate_cp_symbol_timing(
            rx_fine,
            num_symbols=cp_n_syms,
            search_start=cp_search_start,
            search_end=cp_search_end,
        )
        result.cp_sym_start_idx = cp_sym_start

    # ------------------------------------------------------------------
    # Stage 8: DATA Decoding & PSDU Recovery (Tasks 6 & 7)
    # ------------------------------------------------------------------
    data_chunks = []
    for m in range(n_data_syms):
        s0 = sig_start + (m + 1) * N_SYM
        sym_data = _equalize_and_track(rx_fine[s0 : s0 + N_SYM], symbol_index=m + 1)
        if soft_viterbi:
            data_chunks.append(
                demap_symbols_soft(sym_data, params["modulation"], csi_weights=csi_weights)
            )
        else:
            data_chunks.append(demap_symbols_hard(sym_data, params["modulation"]))

    all_coded = np.concatenate(data_chunks)
    deint_data = deinterleave(
        all_coded, n_bpsc=params["n_bpsc"], n_cbps=params["n_cbps"]
    )
    decoded_data_bits = viterbi_decode(
        deint_data,
        coding_rate=params["coding_rate"],
        soft=soft_viterbi,
        terminated=False,
    )
    psdu, scrambler_seed = recover_psdu(decoded_data_bits, length_bytes=length_bytes)
    result.scrambler_seed = scrambler_seed
    result.psdu = psdu
    return result
