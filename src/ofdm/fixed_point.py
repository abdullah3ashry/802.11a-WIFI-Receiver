"""
Fixed-Point (Qm.n) Implementation of the IEEE 802.11a OFDM Receiver (Phase III).
Reference: CIE 478 Project Specification, Section 6 (Fixed-Point Implementation
and Evaluation).

Mirrors the floating-point synchronization and receiver modules (`src/ofdm/sync.py`,
`src/ofdm/receiver.py`) line-for-line in algorithmic flow while introducing explicit
signed two's-complement `Qm.n` quantization, MAC accumulators, phase quantization,
and a modulo-2^B phase-accumulator + LUT NCO. Per Section 6, the 64-point FFT
remains in floating-point arithmetic.
"""

from dataclasses import dataclass, field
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
from ofdm.preamble import generate_ltf
from ofdm.receiver import ReceiverResult


@dataclass(frozen=True)
class QFormat:
    """
    Signed two's-complement fixed-point format `Qm.n`.

    Convention:
      - `m >= 1` integer bits (including the sign bit)
      - `n >= 0` fractional bits
      - Total word length `W = m + n` bits
      - Step size (LSB): `2^(-n)`
      - Representable range: `[-2^(m-1), 2^(m-1) - 2^(-n)]`
    """

    m: int
    n: int
    rounding: str = "round"
    overflow: str = "saturate"

    def __post_init__(self) -> None:
        if isinstance(self.m, bool) or not isinstance(self.m, (int, np.integer)) or self.m < 1:
            raise ValueError("QFormat integer bits m must be an integer >= 1 (includes sign bit).")
        if isinstance(self.n, bool) or not isinstance(self.n, (int, np.integer)) or self.n < 0:
            raise ValueError("QFormat fractional bits n must be an integer >= 0.")
        if self.rounding not in ("round", "nearest_up", "trunc"):
            raise ValueError("rounding must be 'round', 'nearest_up', or 'trunc'.")
        if self.overflow not in ("saturate", "wrap"):
            raise ValueError("overflow must be 'saturate' or 'wrap'.")

    @property
    def word_length(self) -> int:
        return int(self.m) + int(self.n)

    @property
    def lsb(self) -> float:
        return float(2.0 ** (-int(self.n)))

    @property
    def int_min(self) -> int:
        return -(1 << (self.word_length - 1))

    @property
    def int_max(self) -> int:
        return (1 << (self.word_length - 1)) - 1

    @property
    def min_val(self) -> float:
        return float(self.int_min) * self.lsb

    @property
    def max_val(self) -> float:
        return float(self.int_max) * self.lsb


@dataclass
class QuantStats:
    """Tracks total quantized real components and overflow/saturation events."""

    total_elements: int = 0
    overflow_count: int = 0

    @property
    def overflow_rate(self) -> float:
        if self.total_elements == 0:
            return 0.0
        return float(self.overflow_count / self.total_elements)


def _quantize_real_array(
    arr: np.ndarray,
    fmt: QFormat,
    stats: QuantStats | None = None,
) -> np.ndarray:
    """Quantize a real-valued ndarray to `QFormat` with rounding & overflow handling."""
    scale = float(2.0 ** int(fmt.n))
    scaled = np.asarray(arr, dtype=np.float64) * scale

    if fmt.rounding == "round":
        q_int = np.rint(scaled)
    elif fmt.rounding == "nearest_up":
        q_int = np.floor(scaled + 0.5)
    else:  # "trunc" (floor toward -inf, matching two's-complement right-shift)
        q_int = np.floor(scaled)

    lo = float(fmt.int_min)
    hi = float(fmt.int_max)
    ovf_mask = (q_int < lo) | (q_int > hi)
    if stats is not None:
        stats.total_elements += int(q_int.size)
        stats.overflow_count += int(np.count_nonzero(ovf_mask))

    if fmt.overflow == "saturate":
        q_int = np.clip(q_int, lo, hi)
    else:
        modulus = float(1 << fmt.word_length)
        half = float(1 << (fmt.word_length - 1))
        # Use Python-safe int64 when word_length <= 62, float mod fallback otherwise
        if fmt.word_length <= 62:
            mod_i = 1 << fmt.word_length
            half_i = 1 << (fmt.word_length - 1)
            q_i64 = q_int.astype(np.int64)
            q_wrapped = ((q_i64 + half_i) % mod_i) - half_i
            q_int = q_wrapped.astype(np.float64)
        else:
            q_int = np.mod(q_int + half, modulus) - half

    return q_int / scale


def quantize(
    x: np.ndarray | float | complex,
    fmt: QFormat,
    stats: QuantStats | None = None,
) -> np.ndarray | float | complex:
    """
    Quantize a real/complex scalar or ndarray to signed two's-complement `Qm.n`.

    For complex inputs, I and Q rails are quantized independently to `fmt`.
    """
    is_scalar = np.isscalar(x)
    arr = np.asarray(x)

    if np.iscomplexobj(arr):
        re_q = _quantize_real_array(arr.real, fmt, stats=stats)
        im_q = _quantize_real_array(arr.imag, fmt, stats=stats)
        out = re_q + 1j * im_q
        return complex(out.item()) if is_scalar else out

    out_r = _quantize_real_array(arr, fmt, stats=stats)
    return float(out_r.item()) if is_scalar else out_r


@dataclass(frozen=True)
class FixedPointConfig:
    """
    Complete `Qm.n` fixed-point register profile for the IEEE 802.11a receiver.

    Default 10-bit Pareto-optimal hardware profile (with 18-bit MAC accumulators,
    matching `FixedPointConfig.from_word_length(10)`):
      - `sample_fmt`     : Q2.8  (W=10, [-2, +1.996094]) -- baseband I/Q samples & LTF ref
      - `acc_fmt`        : Q10.8 (W=18, [-512, +511.996])-- 8 guard bits for 64-tap MACs
      - `metric_fmt`     : Q3.7  (W=10, [-4, +3.992188]) -- M(d) in [0, 1] & dual score in [0, 2]
      - `phase_fmt`      : Q3.7  (W=10, [-4, +3.992188]) -- phase angles in (-pi, +pi] rad
      - `nco_fcw_bits`   : 20    (19.07 Hz step @ 20 MHz)
      - `nco_lut_bits`   : 10    (1024-entry quantized cos/sin LUT)
      - `nco_phasor_fmt` : Q2.8  (W=10, [-2, +1.996094]) -- exact +/-1.0 unit-circle phasor
      - `eq_fmt`         : Q4.6  (W=10, [-8, +7.984375]) -- post-FFT H_hat & equalized symbols
      - `llr_fmt`        : Q8.2  (W=10, [-128, +127.75]) -- soft demapper bit metrics (64-QAM + AGC |H|^2)

    `QFormat` defaults to `rounding="round"` and `overflow="saturate"`.
    Use `FixedPointConfig.from_word_length(16)` for the 16-bit high-precision benchmark.
    """

    sample_fmt: QFormat = field(default_factory=lambda: QFormat(2, 8))
    acc_fmt: QFormat = field(default_factory=lambda: QFormat(10, 8))
    metric_fmt: QFormat = field(default_factory=lambda: QFormat(3, 7))
    phase_fmt: QFormat = field(default_factory=lambda: QFormat(3, 7))
    nco_fcw_bits: int = 20
    nco_lut_bits: int | None = 10
    nco_phasor_fmt: QFormat = field(default_factory=lambda: QFormat(2, 8))
    eq_fmt: QFormat = field(default_factory=lambda: QFormat(4, 6))
    llr_fmt: QFormat = field(default_factory=lambda: QFormat(8, 2))
    quantize_post_fft: bool = True
    agc_pre_adc: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.nco_fcw_bits, bool) or not isinstance(self.nco_fcw_bits, (int, np.integer)) or self.nco_fcw_bits < 2:
            raise ValueError("nco_fcw_bits must be an integer >= 2.")
        if self.nco_lut_bits is not None:
            if isinstance(self.nco_lut_bits, bool) or not isinstance(self.nco_lut_bits, (int, np.integer)) or self.nco_lut_bits < 2:
                raise ValueError("nco_lut_bits must be an integer >= 2 or None.")

    @classmethod
    def from_word_length(
        cls,
        w_bits: int,
        *,
        rounding: str = "round",
        overflow: str = "saturate",
        nco_fcw_bits: int = 20,
        nco_lut_bits: int | None = 10,
        quantize_post_fft: bool = True,
        agc_pre_adc: bool = True,
    ) -> "FixedPointConfig":
        """Construct a balanced `W`-bit fixed-point config for word-length sweeps (W >= 4)."""
        if isinstance(w_bits, bool) or not isinstance(w_bits, (int, np.integer)) or w_bits < 4:
            raise ValueError("w_bits must be an integer >= 4.")
        w = int(w_bits)
        eq_m, eq_n = (4, w - 4) if w >= 5 else (3, 1)
        llr_m, llr_n = (8, w - 8) if w >= 9 else (4, max(1, w - 4))
        return cls(
            sample_fmt=QFormat(2, w - 2, rounding=rounding, overflow=overflow),
            acc_fmt=QFormat(10, max(2, w - 2), rounding=rounding, overflow=overflow),
            metric_fmt=QFormat(3, max(1, w - 3), rounding=rounding, overflow=overflow),
            phase_fmt=QFormat(3, max(1, w - 3), rounding=rounding, overflow=overflow),
            nco_fcw_bits=nco_fcw_bits,
            nco_lut_bits=nco_lut_bits,
            nco_phasor_fmt=QFormat(2, w - 2, rounding=rounding, overflow=overflow),
            eq_fmt=QFormat(eq_m, eq_n, rounding=rounding, overflow=overflow),
            llr_fmt=QFormat(llr_m, llr_n, rounding=rounding, overflow=overflow),
            quantize_post_fft=quantize_post_fft,
            agc_pre_adc=agc_pre_adc,
        )


def _get_stat(stats: dict[str, QuantStats] | None, key: str) -> QuantStats | None:
    if stats is None:
        return None
    if key not in stats:
        stats[key] = QuantStats()
    return stats[key]


def _fixed_sliding_sum(
    arr: np.ndarray,
    window_len: int,
    acc_fmt: QFormat,
    stat: QuantStats | None = None,
) -> np.ndarray:
    """
    Causal running MAC accumulator quantized step-by-step to `acc_fmt`.
    Uses sequential add/quantize so accumulator overflow/saturation behaves
    identically to a hardware shift-register MAC datapath.
    """
    n_out = len(arr) - window_len + 1
    out = np.empty(n_out, dtype=arr.dtype)
    for d in range(n_out):
        acc = quantize(arr[d], acc_fmt, stats=stat)
        for k in range(1, window_len):
            acc = quantize(acc + arr[d + k], acc_fmt, stats=stat)
        out[d] = acc
    return out


def _vector_sliding_sum(
    arr: np.ndarray,
    window_len: int,
    acc_fmt: QFormat,
    stat: QuantStats | None = None,
) -> np.ndarray:
    """
    Fast vectorized sliding sum quantized at MAC accumulator width `acc_fmt`
    when no intermediate step overflows; falls back to sequential MAC only if
    accumulator format has narrow integer bits (`m <= 5`).
    """
    if acc_fmt.m <= 5:
        return _fixed_sliding_sum(arr, window_len, acc_fmt, stat=stat)
    kernel = np.ones(window_len, dtype=np.float64)
    raw_sum = np.convolve(arr, kernel, mode="valid")
    return quantize(raw_sum, acc_fmt, stats=stat)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Phase III Fixed-Point Synchronization Blocks (Mirroring src/ofdm/sync.py)
# ---------------------------------------------------------------------------


def stf_autocorrelation_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    window_len: int = 32,
    lag: int = N_STF_PERIOD,
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fixed-point equivalent of `stf_autocorrelation()` in `src/ofdm/sync.py`."""
    cfg = FixedPointConfig() if config is None else config
    r_in = np.asarray(signal, dtype=np.complex128)
    if r_in.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if window_len <= 0:
        raise ValueError("window_len must be a positive integer.")
    if lag <= 0:
        raise ValueError("lag must be a positive integer.")
    if len(r_in) < window_len + lag:
        raise ValueError(
            f"signal length ({len(r_in)}) must be at least window_len + lag ({window_len + lag})."
        )

    r = quantize(r_in, cfg.sample_fmt, stats=_get_stat(stats, "sample"))  # type: ignore[assignment]
    prod = quantize(r[lag:] * np.conj(r[:-lag]), cfg.acc_fmt, stats=_get_stat(stats, "acc"))
    power = quantize(np.abs(r) ** 2, cfg.acc_fmt, stats=_get_stat(stats, "acc"))

    acc_stat = _get_stat(stats, "acc")
    p = _vector_sliding_sum(prod, window_len, cfg.acc_fmt, stat=acc_stat)
    e1 = _vector_sliding_sum(power[:-lag], window_len, cfg.acc_fmt, stat=acc_stat)
    e2 = _vector_sliding_sum(power[lag:], window_len, cfg.acc_fmt, stat=acc_stat)

    denom = e1 * e2
    metric = np.zeros_like(denom, dtype=np.float64)
    valid = (e1 > energy_eps) & (e2 > energy_eps)
    metric[valid] = (np.abs(p[valid]) ** 2) / denom[valid]
    metric = np.clip(metric, 0.0, 1.0)
    metric = quantize(metric, cfg.metric_fmt, stats=_get_stat(stats, "metric"))  # type: ignore[assignment]
    metric = np.clip(metric, 0.0, 1.0)

    return p, metric, e1, e2


def detect_packet_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    window_len: int = 32,
    threshold: float = 0.4,
    min_plateau: int = 16,
    lag: int = N_STF_PERIOD,
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[bool, int | None, np.ndarray]:
    """Fixed-point equivalent of `detect_packet()` in `src/ofdm/sync.py`."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be a float in (0, 1).")
    if min_plateau <= 0:
        raise ValueError("min_plateau must be a positive integer.")
    if lag <= 0:
        raise ValueError("lag must be a positive integer.")

    cfg = FixedPointConfig() if config is None else config
    sig = np.asarray(signal, dtype=np.complex128)
    _, metric, _, _ = stf_autocorrelation_fixed(
        sig,
        config=cfg,
        window_len=window_len,
        lag=lag,
        energy_eps=energy_eps,
        stats=stats,
    )
    thresh_q = float(quantize(float(threshold), cfg.metric_fmt))
    for d in range(len(metric) - min_plateau + 1):
        if np.all(metric[d : d + min_plateau] >= thresh_q):
            return True, d, metric
    return False, None, metric


def estimate_coarse_cfo_fixed(
    p: np.ndarray,
    start_idx: int,
    config: FixedPointConfig | None = None,
    offset: int = 32,
    avg_len: int = 32,
    lag: int = N_STF_PERIOD,
    fs: float = FS,
    stats: dict[str, QuantStats] | None = None,
) -> float:
    """Fixed-point equivalent of `estimate_coarse_cfo()` in `src/ofdm/sync.py`."""
    cfg = FixedPointConfig() if config is None else config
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

    p_slice = quantize(p_arr[eval_start:eval_end], cfg.acc_fmt)
    p_acc = _fixed_sliding_sum(p_slice, avg_len, cfg.acc_fmt, stat=_get_stat(stats, "acc"))[0]
    if np.abs(p_acc) == 0.0:
        return 0.0
    angle_q = float(quantize(float(np.angle(p_acc)), cfg.phase_fmt, stats=_get_stat(stats, "phase")))
    return float((fs / (2.0 * np.pi * lag)) * angle_q)


def compensate_cfo_fixed(
    signal: np.ndarray,
    cfo_hz: float,
    config: FixedPointConfig | None = None,
    fs: float = FS,
    initial_phase: float = 0.0,
    stats: dict[str, QuantStats] | None = None,
) -> np.ndarray:
    """
    Fixed-point NCO complex phasor CFO compensation mirroring `compensate_cfo()`.

    Uses an integer modulo-2^B_fcw Frequency Control Word (FCW) phase accumulator,
    optional 2^B_lut-entry quantized cos/sin LUT (quantized to `nco_phasor_fmt`),
    complex multiplication on `sample_fmt` input, and output quantization to `sample_fmt`.
    """
    cfg = FixedPointConfig() if config is None else config
    sig_in = np.asarray(signal, dtype=np.complex128)
    if sig_in.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if fs <= 0:
        raise ValueError("fs must be positive.")

    sig = quantize(sig_in, cfg.sample_fmt, stats=_get_stat(stats, "sample"))

    n_samp = len(sig)
    fcw_mod = 1 << int(cfg.nco_fcw_bits)
    # Negative frequency rotation: phase[n] = -(2*pi*cfo_hz*n/fs + initial_phase)
    fcw = int(round((-float(cfo_hz) / float(fs)) * fcw_mod))
    phi0_int = int(round((-float(initial_phase) / (2.0 * np.pi)) * fcw_mod))

    n_idx = np.arange(n_samp, dtype=np.int64)
    phase_acc = (phi0_int + fcw * n_idx) % fcw_mod

    if cfg.nco_lut_bits is not None:
        lut_size = 1 << int(cfg.nco_lut_bits)
        lut_angles = (2.0 * np.pi / lut_size) * np.arange(lut_size, dtype=np.float64)
        lut_phasors = quantize(
            np.cos(lut_angles) + 1j * np.sin(lut_angles),
            cfg.nco_phasor_fmt,
            stats=_get_stat(stats, "nco"),
        )
        shift = int(cfg.nco_fcw_bits) - int(cfg.nco_lut_bits)
        if shift >= 0:
            lut_idx = (phase_acc >> shift) & (lut_size - 1)
        else:
            lut_idx = (phase_acc << (-shift)) & (lut_size - 1)
        phasor = lut_phasors[lut_idx]
    else:
        angles = (2.0 * np.pi / fcw_mod) * phase_acc.astype(np.float64)
        phasor = quantize(
            np.cos(angles) + 1j * np.sin(angles),
            cfg.nco_phasor_fmt,
            stats=_get_stat(stats, "nco"),
        )

    out = sig * phasor
    return quantize(out, cfg.sample_fmt, stats=_get_stat(stats, "sample"))  # type: ignore[return-value]


def ltf_cross_correlation_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    ltf_ref: np.ndarray | None = None,
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point equivalent of `ltf_cross_correlation()` in `src/ofdm/sync.py`."""
    cfg = FixedPointConfig() if config is None else config
    r_in = np.asarray(signal, dtype=np.complex128)
    if r_in.ndim != 1:
        raise ValueError("signal must be a 1D array.")

    if ltf_ref is None:
        _, ref_raw = generate_ltf()
    else:
        ref_raw = np.asarray(ltf_ref, dtype=np.complex128)

    if ref_raw.ndim != 1 or len(ref_raw) == 0:
        raise ValueError("ltf_ref must be a non-empty 1D array.")
    if len(r_in) < len(ref_raw):
        raise ValueError(
            f"signal length ({len(r_in)}) must be at least ltf_ref length ({len(ref_raw)})."
        )

    r = quantize(r_in, cfg.sample_fmt, stats=_get_stat(stats, "sample"))  # type: ignore[assignment]
    ref = quantize(ref_raw, cfg.sample_fmt)  # type: ignore[assignment]

    corr_raw = np.correlate(r, ref, mode="valid")
    acc_stat = _get_stat(stats, "acc")
    if cfg.acc_fmt.m <= 5:
        # Sequential MAC to capture genuine accumulator overflow when integer bits are tight
        n_out = len(r) - len(ref) + 1
        corr = np.empty(n_out, dtype=np.complex128)
        energy = np.empty(n_out, dtype=np.float64)
        ref_conj = np.conj(ref)
        for d in range(n_out):
            c_acc = quantize(r[d] * ref_conj[0], cfg.acc_fmt, stats=acc_stat)
            e_acc = quantize(float(abs(r[d]) ** 2), cfg.acc_fmt, stats=acc_stat)
            for k in range(1, len(ref)):
                c_acc = quantize(c_acc + r[d + k] * ref_conj[k], cfg.acc_fmt, stats=acc_stat)
                e_acc = quantize(e_acc + float(abs(r[d + k]) ** 2), cfg.acc_fmt, stats=acc_stat)
            corr[d] = c_acc
            energy[d] = e_acc
    else:
        corr = quantize(corr_raw, cfg.acc_fmt, stats=acc_stat)  # type: ignore[assignment]
        power = quantize(np.abs(r) ** 2, cfg.acc_fmt, stats=acc_stat)
        energy = _vector_sliding_sum(power, len(ref), cfg.acc_fmt, stat=acc_stat)

    ref_energy = float(
        _fixed_sliding_sum(
            quantize(np.abs(ref) ** 2, cfg.acc_fmt),  # type: ignore[arg-type]
            len(ref),
            cfg.acc_fmt,
        )[0]
    )

    metric = np.zeros(len(corr), dtype=np.float64)
    if ref_energy > energy_eps:
        valid = energy > energy_eps
        metric[valid] = (np.abs(corr[valid]) ** 2) / (energy[valid] * ref_energy)
        metric = np.clip(metric, 0.0, 1.0)
        metric = quantize(metric, cfg.metric_fmt, stats=_get_stat(stats, "metric"))  # type: ignore[assignment]
        metric = np.clip(metric, 0.0, 1.0)

    return corr, metric


def acquire_ltf_timing_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    search_start: int = 0,
    search_end: int | None = None,
    ltf_ref: np.ndarray | None = None,
    method: str = "dual_normalized",
    peak_rule: str = "first_peak",
    first_peak_ratio: float = 0.4,
    first_peak_lookback: int = N_CP,
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[int, int, np.ndarray]:
    """Fixed-point equivalent of `acquire_ltf_timing()` in `src/ofdm/sync.py`."""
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

    cfg = FixedPointConfig() if config is None else config
    corr, metric = ltf_cross_correlation_fixed(
        signal, config=cfg, ltf_ref=ltf_ref, energy_eps=energy_eps, stats=stats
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
        score = quantize(
            metric[start:end] + metric[start + ref_len : end + ref_len],
            cfg.metric_fmt,
            stats=_get_stat(stats, "metric"),
        )
    elif method == "dual_raw":
        mag = np.abs(corr)
        score = quantize(
            mag[start:end] + mag[start + ref_len : end + ref_len],
            cfg.acc_fmt,
            stats=_get_stat(stats, "acc"),
        )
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


def estimate_fine_cfo_fixed(
    signal: np.ndarray,
    t1_idx: int,
    config: FixedPointConfig | None = None,
    ltf_len: int = N_LTF_SYM,
    fs: float = FS,
    stats: dict[str, QuantStats] | None = None,
) -> float:
    """Fixed-point equivalent of `estimate_fine_cfo()` in `src/ofdm/sync.py`."""
    cfg = FixedPointConfig() if config is None else config
    r_in = np.asarray(signal, dtype=np.complex128)
    if r_in.ndim != 1:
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
    if d + 2 * ltf_len > len(r_in):
        raise ValueError(
            f"LTF slice [{d}:{d + 2 * ltf_len}] exceeds signal length ({len(r_in)})."
        )

    r = quantize(r_in, cfg.sample_fmt, stats=_get_stat(stats, "sample"))  # type: ignore[assignment]
    t1 = r[d : d + ltf_len]
    t2 = r[d + ltf_len : d + 2 * ltf_len]
    prods = quantize(t2 * np.conj(t1), cfg.acc_fmt, stats=_get_stat(stats, "acc"))
    p_ltf = _fixed_sliding_sum(prods, ltf_len, cfg.acc_fmt, stat=_get_stat(stats, "acc"))[0]
    if np.abs(p_ltf) == 0.0:
        return 0.0
    angle_q = float(quantize(float(np.angle(p_ltf)), cfg.phase_fmt, stats=_get_stat(stats, "phase")))
    return float((fs / (2.0 * np.pi * ltf_len)) * angle_q)


def cp_correlation_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    cp_len: int = N_CP,
    fft_len: int = N_FFT,
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point equivalent of `cp_correlation()` in `src/ofdm/sync.py`."""
    cfg = FixedPointConfig() if config is None else config
    r_in = np.asarray(signal, dtype=np.complex128)
    if r_in.ndim != 1:
        raise ValueError("signal must be a 1D array.")
    if cp_len <= 0:
        raise ValueError("cp_len must be a positive integer.")
    if fft_len <= 0:
        raise ValueError("fft_len must be a positive integer.")
    if len(r_in) < cp_len + fft_len:
        raise ValueError(
            f"signal length ({len(r_in)}) must be at least cp_len + fft_len ({cp_len + fft_len})."
        )

    r = quantize(r_in, cfg.sample_fmt, stats=_get_stat(stats, "sample"))  # type: ignore[assignment]
    prod = quantize(r[fft_len:] * np.conj(r[:-fft_len]), cfg.acc_fmt, stats=_get_stat(stats, "acc"))
    power = quantize(np.abs(r) ** 2, cfg.acc_fmt, stats=_get_stat(stats, "acc"))

    acc_stat = _get_stat(stats, "acc")
    p_cp = _vector_sliding_sum(prod, cp_len, cfg.acc_fmt, stat=acc_stat)
    e1 = _vector_sliding_sum(power[:-fft_len], cp_len, cfg.acc_fmt, stat=acc_stat)
    e2 = _vector_sliding_sum(power[fft_len:], cp_len, cfg.acc_fmt, stat=acc_stat)

    denom = e1 * e2
    metric_cp = np.zeros_like(denom, dtype=np.float64)
    valid = (e1 > energy_eps) & (e2 > energy_eps)
    metric_cp[valid] = (np.abs(p_cp[valid]) ** 2) / denom[valid]
    metric_cp = np.clip(metric_cp, 0.0, 1.0)
    metric_cp = quantize(metric_cp, cfg.metric_fmt, stats=_get_stat(stats, "metric"))  # type: ignore[assignment]
    metric_cp = np.clip(metric_cp, 0.0, 1.0)
    return p_cp, metric_cp


def estimate_cp_symbol_timing_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
    num_symbols: int = 1,
    symbol_len: int = N_SYM,
    cp_len: int = N_CP,
    fft_len: int = N_FFT,
    search_start: int = 0,
    search_end: int | None = None,
    metric_mode: str = "normalized",
    energy_eps: float = 1e-12,
    stats: dict[str, QuantStats] | None = None,
) -> tuple[int, np.ndarray]:
    """Fixed-point equivalent of `estimate_cp_symbol_timing()` in `src/ofdm/sync.py`."""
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

    cfg = FixedPointConfig() if config is None else config
    p_cp, metric_cp = cp_correlation_fixed(
        signal,
        config=cfg,
        cp_len=cp_len,
        fft_len=fft_len,
        energy_eps=energy_eps,
        stats=stats,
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
    score = quantize(
        score / float(n_sym),
        cfg.metric_fmt if metric_mode == "normalized" else cfg.acc_fmt,
        stats=_get_stat(stats, "metric" if metric_mode == "normalized" else "acc"),
    )  # type: ignore[assignment]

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


# ---------------------------------------------------------------------------
# Phase III Integrated Fixed-Point Receiver (Mirroring src/ofdm/receiver.py)
# ---------------------------------------------------------------------------


def receive_packet_fixed(
    signal: np.ndarray,
    config: FixedPointConfig | None = None,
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
    return_stats: bool = False,
) -> ReceiverResult | tuple[ReceiverResult, dict[str, QuantStats]]:
    """
    Fixed-point equivalent of `receive_packet()` in `src/ofdm/receiver.py`.

    Uses identical stage wiring and algorithms while enforcing `Qm.n` quantization
    across received samples, correlators/accumulators, CFO phase estimation, and
    NCO phasor compensation (plus optional post-FFT equalizer/LLR quantization).
    Per CIE 478 Section 6, the 64-point FFT inside `remove_cp_and_fft` and
    `estimate_channel_ltf` remains in floating-point arithmetic.
    """
    cfg = FixedPointConfig() if config is None else config
    rx_raw = np.asarray(signal, dtype=np.complex128)
    if rx_raw.ndim != 1:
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

    stats: dict[str, QuantStats] = {}
    result = ReceiverResult(agc_enabled=bool(enable_agc))

    def _ret() -> ReceiverResult | tuple[ReceiverResult, dict[str, QuantStats]]:
        return (result, stats) if return_stats else result

    min_len = stf_window_len + N_STF_PERIOD + stf_min_plateau - 1
    if len(rx_raw) < min_len:
        result.error_reason = (
            f"signal length ({len(rx_raw)}) is too short for STF detection (need >= {min_len})."
        )
        return _ret()

    # ------------------------------------------------------------------
    # Stage 0 & Stage 1: AGC + ADC Qm.n Quantization + STF Detection
    # ------------------------------------------------------------------
    if enable_agc:
        agc_in = rx_raw if cfg.agc_pre_adc else quantize(rx_raw, cfg.sample_fmt, stats=_get_stat(stats, "adc"))
        agc_res = run_agc(
            agc_in,
            target_power=agc_target_power,
            alpha=agc_alpha,
            mu=agc_mu,
        )
        rx_adc = quantize(agc_res.output, cfg.sample_fmt, stats=_get_stat(stats, "adc"))
        detected, stf_start_idx, _ = detect_packet_fixed(
            rx_adc,
            config=cfg,
            window_len=stf_window_len,
            threshold=stf_threshold,
            min_plateau=stf_min_plateau,
            stats=stats,
        )
        result.detected = detected
        result.stf_start_idx = stf_start_idx

        if not detected or stf_start_idx is None:
            result.agc_gain = agc_res.final_gain
            result.error_reason = "no packet detected by STF plateau detector"
            return _ret()

        if agc_freeze_on_detect:
            confirm_idx = min(
                len(rx_raw) - 1,
                stf_start_idx + stf_window_len + N_STF_PERIOD + stf_min_plateau - 1,
            )
            g_lock = float(agc_res.gain_profile[confirm_idx])
            rx_proc = rx_adc.copy()
            rx_proc[confirm_idx:] = quantize(
                g_lock * agc_in[confirm_idx:],
                cfg.sample_fmt,
                stats=_get_stat(stats, "adc"),
            )
            result.agc_gain = g_lock
            result.agc_lock_idx = confirm_idx
        else:
            rx_proc = rx_adc
            result.agc_gain = agc_res.final_gain
            result.agc_lock_idx = None
    else:
        rx_proc = quantize(rx_raw, cfg.sample_fmt, stats=_get_stat(stats, "adc"))
        detected, stf_start_idx, _ = detect_packet_fixed(
            rx_proc,
            config=cfg,
            window_len=stf_window_len,
            threshold=stf_threshold,
            min_plateau=stf_min_plateau,
            stats=stats,
        )
        result.detected = detected
        result.stf_start_idx = stf_start_idx

        if not detected or stf_start_idx is None:
            result.error_reason = "no packet detected by STF plateau detector"
            return _ret()

    # ------------------------------------------------------------------
    # Stage 2: STF Coarse CFO Estimation & Fixed-Point NCO Compensation
    # ------------------------------------------------------------------
    coarse_offset = 32
    coarse_avg_len = 32
    p_stf, _, _, _ = stf_autocorrelation_fixed(
        rx_proc, config=cfg, window_len=stf_window_len, stats=stats
    )
    if stf_start_idx + coarse_offset + coarse_avg_len > len(p_stf):
        result.error_reason = "signal too short for coarse CFO estimation"
        return _ret()

    coarse_cfo_hz = estimate_coarse_cfo_fixed(
        p_stf,
        stf_start_idx,
        config=cfg,
        offset=coarse_offset,
        avg_len=coarse_avg_len,
        fs=fs,
        stats=stats,
    )
    result.coarse_cfo_hz = coarse_cfo_hz
    rx_coarse = compensate_cfo_fixed(rx_proc, coarse_cfo_hz, config=cfg, fs=fs, stats=stats)

    # ------------------------------------------------------------------
    # Stage 3: Bounded Fixed-Point LTF Packet Timing Acquisition
    # ------------------------------------------------------------------
    search_start = max(0, stf_start_idx + 100)
    max_ltf_end = len(rx_coarse) - 2 * N_LTF_SYM + 1
    search_end = min(max_ltf_end, stf_start_idx + 280)
    if search_end <= search_start:
        result.error_reason = "signal too short for LTF timing acquisition"
        return _ret()

    t1_idx, t2_idx, _ = acquire_ltf_timing_fixed(
        rx_coarse,
        config=cfg,
        search_start=search_start,
        search_end=search_end,
        stats=stats,
    )
    result.t1_idx = t1_idx
    result.t2_idx = t2_idx

    # ------------------------------------------------------------------
    # Stage 4: LTF Fine CFO Estimation & Fixed-Point NCO Compensation
    # ------------------------------------------------------------------
    fine_cfo_hz = estimate_fine_cfo_fixed(
        rx_coarse, t1_idx=t1_idx, config=cfg, fs=fs, stats=stats
    )
    result.fine_cfo_hz = fine_cfo_hz
    result.total_cfo_hz = coarse_cfo_hz + fine_cfo_hz
    rx_fine = compensate_cfo_fixed(rx_coarse, fine_cfo_hz, config=cfg, fs=fs, stats=stats)

    # ------------------------------------------------------------------
    # Stage 5: LTF Channel & Noise Estimation (64-pt FFT in float)
    # ------------------------------------------------------------------
    early_shift = N_CP - int(cp_offset)
    if t1_idx - early_shift < 0 or t2_idx - early_shift + N_FFT > len(rx_fine):
        result.error_reason = "insufficient samples around LTF for channel estimation"
        return _ret()

    ltf_t1 = rx_fine[t1_idx - early_shift : t1_idx - early_shift + N_FFT]
    ltf_t2 = rx_fine[t2_idx - early_shift : t2_idx - early_shift + N_FFT]
    h_est, noise_var = estimate_channel_ltf(ltf_t1, ltf_t2)
    if cfg.quantize_post_fft:
        h_est = quantize(h_est, cfg.eq_fmt, stats=_get_stat(stats, "eq"))  # type: ignore[assignment]
    result.h_est = h_est
    result.noise_var = noise_var

    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT
    h_data = h_est[data_bins]
    h_pilot = h_est[pilot_bins]
    csi_weights = np.abs(h_data) ** 2
    pilot_weights = np.abs(h_pilot) ** 2
    if cfg.quantize_post_fft:
        csi_weights = np.maximum(
            quantize(csi_weights, cfg.acc_fmt, stats=_get_stat(stats, "eq")), 0.0
        )
        pilot_weights = np.maximum(
            quantize(pilot_weights, cfg.acc_fmt, stats=_get_stat(stats, "eq")), 0.0
        )

    def _equalize_and_track(sym_80: np.ndarray, symbol_index: int) -> np.ndarray:
        _, rx_data, rx_pilots = remove_cp_and_fft(sym_80, cp_offset=cp_offset)
        if equalizer == "mmse":
            eq_data = equalize_mmse(rx_data, h_data, noise_var=noise_var)
            eq_pilots = equalize_mmse(rx_pilots, h_pilot, noise_var=noise_var)
        else:
            eq_data = equalize_zf(rx_data, h_data)
            eq_pilots = equalize_zf(rx_pilots, h_pilot)
        if cfg.quantize_post_fft:
            eq_data = quantize(eq_data, cfg.eq_fmt, stats=_get_stat(stats, "eq"))  # type: ignore[assignment]
            eq_pilots = quantize(eq_pilots, cfg.eq_fmt, stats=_get_stat(stats, "eq"))  # type: ignore[assignment]
        corr_data, _ = track_pilot_phase(
            eq_data,
            eq_pilots,
            symbol_index=symbol_index,
            pilot_weights=pilot_weights,
        )
        if cfg.quantize_post_fft:
            corr_data = quantize(corr_data, cfg.eq_fmt, stats=_get_stat(stats, "eq"))  # type: ignore[assignment]
        return corr_data

    # ------------------------------------------------------------------
    # Stage 6: SIGNAL Symbol Decoding & Header Parsing
    # ------------------------------------------------------------------
    sig_start = t1_idx + 2 * N_LTF_SYM
    result.sig_start_idx = sig_start
    if sig_start + N_SYM > len(rx_fine):
        result.error_reason = "signal too short for SIGNAL OFDM symbol"
        return _ret()

    sig_data = _equalize_and_track(rx_fine[sig_start : sig_start + N_SYM], symbol_index=0)
    if soft_viterbi:
        sig_demapped = demap_symbols_soft(sig_data, "BPSK", csi_weights=csi_weights)
        if cfg.quantize_post_fft:
            sig_demapped = quantize(sig_demapped, cfg.llr_fmt, stats=_get_stat(stats, "llr"))  # type: ignore[assignment]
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
        return _ret()

    params = RATE_PARAMS[rate_mbps]
    n_data_syms = math.ceil((16 + 8 * length_bytes + 6) / params["n_dbps"])
    data_end = sig_start + (1 + n_data_syms) * N_SYM
    if data_end > len(rx_fine):
        result.error_reason = (
            f"signal too short for {n_data_syms} DATA symbols "
            f"(need {data_end} samples, have {len(rx_fine)})"
        )
        return _ret()

    # ------------------------------------------------------------------
    # Stage 7: Fixed-Point CP Symbol-Timing Consistency Check
    # ------------------------------------------------------------------
    cp_n_syms = min(6, 1 + n_data_syms)
    max_cp_end = len(rx_fine) - cp_n_syms * N_SYM + 1
    cp_search_start = max(t2_idx, sig_start - 32)
    cp_search_end = min(max_cp_end, sig_start + 32)
    if cp_search_end > cp_search_start:
        cp_sym_start, _ = estimate_cp_symbol_timing_fixed(
            rx_fine,
            config=cfg,
            num_symbols=cp_n_syms,
            search_start=cp_search_start,
            search_end=cp_search_end,
            stats=stats,
        )
        result.cp_sym_start_idx = cp_sym_start

    # ------------------------------------------------------------------
    # Stage 8: DATA Decoding & PSDU Recovery
    # ------------------------------------------------------------------
    data_chunks = []
    for m in range(n_data_syms):
        s0 = sig_start + (m + 1) * N_SYM
        sym_data = _equalize_and_track(rx_fine[s0 : s0 + N_SYM], symbol_index=m + 1)
        if soft_viterbi:
            dem = demap_symbols_soft(
                sym_data, params["modulation"], csi_weights=csi_weights
            )
            if cfg.quantize_post_fft:
                dem = quantize(dem, cfg.llr_fmt, stats=_get_stat(stats, "llr"))  # type: ignore[assignment]
            data_chunks.append(dem)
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
    return _ret()
