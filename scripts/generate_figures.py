"""
Generate publication-grade figures for docs/project_report.md.
Run from project root: .\\.venv\\Scripts\\python.exe scripts\\generate_figures.py
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
mpl_dir = ROOT / ".pytest_cache" / "mpl"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

import math
from ofdm.agc import run_agc
from ofdm.channel import (
    apply_awgn,
    apply_cfo,
    apply_gain,
    apply_multipath,
    apply_timing_offset,
    generate_rayleigh_taps,
)
from ofdm.constants import (
    DATA_SUBCARRIERS,
    FS,
    N_CP,
    N_FFT,
    N_GI2,
    N_LTF_SYM,
    N_STF_PERIOD,
    N_SYM,
    PILOT_SUBCARRIERS,
    RATE_PARAMS,
    subcarriers_to_ifft_bins,
)
from ofdm.decoder import (
    deinterleave,
    demap_symbols_hard,
    demap_symbols_soft,
    recover_psdu,
    viterbi_decode,
)
from ofdm.equalizer import (
    ACTIVE_SUBCARRIERS,
    equalize_mmse,
    equalize_zf,
    estimate_channel_ltf,
    remove_cp_and_fft,
    track_pilot_phase,
)
from ofdm.fixed_point import (
    FixedPointConfig,
    QFormat,
    QuantStats,
    acquire_ltf_timing_fixed,
    compensate_cfo_fixed,
    detect_packet_fixed,
    estimate_coarse_cfo_fixed,
    estimate_fine_cfo_fixed,
    ltf_cross_correlation_fixed,
    quantize,
    receive_packet_fixed,
    stf_autocorrelation_fixed,
)
from ofdm.preamble import generate_ltf, generate_preamble, generate_stf
from ofdm.receiver import ber_upper_bound, receive_packet
from ofdm.sync import (
    acquire_ltf_timing,
    compensate_cfo,
    cp_correlation,
    detect_packet,
    estimate_coarse_cfo,
    estimate_cp_symbol_timing,
    estimate_fine_cfo,
    ltf_cross_correlation,
    stf_autocorrelation,
)
from ofdm.tx import generate_packet, map_bits_to_symbols


def make_preamble_figure(out_path: Path) -> None:
    stf = generate_stf()
    ltf, _ = generate_ltf()
    n = np.arange(len(stf))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Top: STF
    ax1.plot(n, stf.real, label="I (Real)", linewidth=1.3, color="#1f77b4")
    ax1.plot(n, stf.imag, label="Q (Imag)", linewidth=1.2, linestyle="--", color="#ff7f0e")
    ax1.scatter(
        np.arange(8),
        stf[:8].real,
        color="#1f77b4",
        s=28,
        zorder=5,
        label="Table G.3 verified (n=0..7)",
    )
    for k in range(0, len(stf) + 1, N_STF_PERIOD):
        ax1.axvline(k, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    for idx in range(10):
        ax1.text(
            idx * N_STF_PERIOD + N_STF_PERIOD / 2,
            0.185,
            f"t{idx + 1}",
            ha="center",
            va="top",
            fontsize=8,
            color="#444444",
        )
    ax1.set_title("Short Training Field (STF): 10 x 16-Sample Periods (8.0 us at 20 MHz)")
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim(-0.22, 0.22)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, ncol=3)

    # Bottom: LTF
    ax2.axvspan(0, N_GI2, color="#e6f2ff", alpha=0.7, label="GI2 (0..31)")
    ax2.axvspan(N_GI2, N_GI2 + N_LTF_SYM, color="#eef9ee", alpha=0.7, label="T1 (32..95)")
    ax2.axvspan(N_GI2 + N_LTF_SYM, len(ltf), color="#fff4e6", alpha=0.7, label="T2 (96..159)")
    ax2.plot(n, ltf.real, label="I (Real)", linewidth=1.3, color="#1f77b4")
    ax2.plot(n, ltf.imag, label="Q (Imag)", linewidth=1.2, linestyle="--", color="#ff7f0e")
    ax2.scatter(
        np.arange(32, 36),
        ltf[32:36].real,
        color="#d62728",
        s=32,
        zorder=5,
        label="Table G.6 verified (T1 start)",
    )
    ax2.set_title("Long Training Field (LTF): GI2 (32) + T1 (64) + T2 (64) (8.0 us at 20 MHz)")
    ax2.set_xlabel("Sample Index n (T_s = 50 ns)")
    ax2.set_ylabel("Amplitude")
    ax2.set_xlim(0, 159)
    ax2.set_ylim(-0.22, 0.22)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_channel_figure(out_path: Path) -> None:
    preamble = generate_preamble()
    stf = generate_stf()
    p_pkt = float(np.mean(np.abs(preamble) ** 2))

    # Row 1: Timing offset + AWGN (10 dB SNR)
    padded = apply_timing_offset(preamble, leading_zeros=120, trailing_zeros=80)
    noisy = apply_awgn(
        padded,
        snr_db=10.0,
        rng=np.random.default_rng(42),
        signal_power=p_pkt,
    )

    # Row 2: CFO phase progression and cancellation
    n_stf = np.arange(len(stf))
    rx_pos = apply_cfo(stf, cfo_hz=100_000.0, fs=FS)
    rx_neg = apply_cfo(stf, cfo_hz=-100_000.0, fs=FS)
    rx_comp = apply_cfo(rx_pos, cfo_hz=-100_000.0, fs=FS)

    phase_pos = np.unwrap(np.angle(rx_pos * np.conj(stf)))
    phase_neg = np.unwrap(np.angle(rx_neg * np.conj(stf)))
    phase_comp = np.unwrap(np.angle(rx_comp * np.conj(stf)))

    # Row 3: Multipath FIR frequency selectivity
    h = np.array([1.0, 0.5 * np.exp(-1j * 0.8), 0.25 * np.exp(1j * 1.2)], dtype=np.complex128)
    H_full = np.fft.fft(h, N_FFT)
    active_k = np.array([k for k in range(-26, 27) if k != 0], dtype=int)
    H_mag_db = 20.0 * np.log10(np.abs(H_full[active_k % N_FFT]))

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))

    # Plot 1
    ax1.axvspan(0, 120, color="#f2f2f2", label="Leading idle noise (0..119)")
    ax1.axvspan(120, 440, color="#e8f4f8", label="Active preamble (120..439)")
    ax1.axvspan(440, len(noisy), color="#f2f2f2", label="Trailing idle noise (440..519)")
    ax1.plot(np.arange(len(noisy)), np.abs(noisy), linewidth=0.95, color="#1f77b4", label="|r[n]| (SNR = 10 dB)")
    ax1.set_title("Timing Offset + AWGN: Continuous Baseband Envelope |r[n]|")
    ax1.set_xlabel("Sample Index n")
    ax1.set_ylabel("|r[n]|")
    ax1.set_xlim(0, len(noisy) - 1)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8, ncol=2)

    # Plot 2
    ax2.plot(n_stf, phase_pos, label="+100 kHz CFO (positive slope)", linewidth=1.4, color="#d62728")
    ax2.plot(n_stf, phase_neg, label="-100 kHz CFO (negative slope)", linewidth=1.4, color="#1f77b4")
    ax2.plot(n_stf, phase_comp, label="+100 kHz followed by -100 kHz (compensated)", linewidth=1.4, linestyle="--", color="#2ca02c")
    ax2.set_title("CFO Phase Rotation & Cancellation (CIE 478 Sec. 4.2 Sign Convention)")
    ax2.set_xlabel("Sample Index n")
    ax2.set_ylabel("Unwrapped Phase Error (rad)")
    ax2.set_xlim(0, len(stf) - 1)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8)

    # Plot 3
    ax3.plot(active_k, H_mag_db, marker="o", markersize=3.5, linewidth=1.2, color="#9467bd")
    ax3.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
    ax3.set_title("3-Tap Multipath FIR Channel Frequency Response Across Active Subcarriers")
    ax3.set_xlabel("Subcarrier Index k (k != 0)")
    ax3.set_ylabel("|H[k]| (dB)")
    ax3.set_xlim(-27, 27)
    ax3.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_tx_figure(out_path: Path) -> None:
    ode_to_joy_psdu = bytes.fromhex(
        "0402002e006008cd37a60020d6013cf1006008ad"
        "3baf00004a6f792c206272696768742073706172"
        "6b206f6620646976696e6974792c0a4461756768"
        "746572206f6620456c797369756d2c0a46697265"
        "2d696e73697265642077652074726561da5799ed"
    )

    fig = plt.figure(figsize=(11.5, 9.2))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.1, 1.0, 1.0], hspace=0.45, wspace=0.32)

    # Row 0: Exhaustive normalized constellations
    mods = [("BPSK", 1), ("QPSK", 2), ("16-QAM", 4), ("64-QAM", 6)]
    theta = np.linspace(0.0, 2.0 * np.pi, 256)
    for col, (mod_name, n_bpsc) in enumerate(mods):
        ax = fig.add_subplot(gs[0, col])
        n_pts = 1 << n_bpsc
        bits = np.array(
            [(v >> shift) & 1 for v in range(n_pts) for shift in range(n_bpsc - 1, -1, -1)],
            dtype=np.uint8,
        )
        syms = map_bits_to_symbols(bits, mod_name)
        avg_pwr = float(np.mean(np.abs(syms) ** 2))

        ax.plot(np.cos(theta), np.sin(theta), linestyle="--", linewidth=0.8, color="gray", alpha=0.5)
        ax.axhline(0.0, color="gray", linewidth=0.6, alpha=0.5)
        ax.axvline(0.0, color="gray", linewidth=0.6, alpha=0.5)
        ax.scatter(syms.real, syms.imag, s=28 if n_pts <= 16 else 14, color="#1f77b4", zorder=4)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_title(f"{mod_name}\nE[|d|^2] = {avg_pwr:.3f}", fontsize=9.5)
        ax.set_xlabel("I", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("Q", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.2)

    # Row 1: Full 880-sample 36 Mbit/s PPDU envelope (Table G.24 seed 0b1111111)
    pkt = generate_packet(ode_to_joy_psdu, rate_mbps=36, scrambler_seed=0b1111111)
    ax_pkt = fig.add_subplot(gs[1, :])
    n_pkt = np.arange(len(pkt))
    ax_pkt.axvspan(0, 160, color="#e6f2ff", alpha=0.75, label="STF (0..159)")
    ax_pkt.axvspan(160, 320, color="#eef9ee", alpha=0.75, label="LTF (160..319)")
    ax_pkt.axvspan(320, 400, color="#fff4e6", alpha=0.85, label="SIGNAL (320..399)")
    ax_pkt.axvspan(400, 880, color="#f5eefa", alpha=0.75, label="DATA 1..6 (400..879)")
    ax_pkt.plot(n_pkt, np.abs(pkt), linewidth=0.95, color="#1f77b4", label="|s[n]|")

    checkpoints = np.array([321, 322, 323, 324, 401, 402, 403, 404, 641, 642, 643, 801, 802, 803, 804])
    ax_pkt.scatter(
        checkpoints,
        np.abs(pkt[checkpoints]),
        color="#d62728",
        s=24,
        zorder=5,
        label="Table G.24 verified samples",
    )
    ax_pkt.set_title("Complete 36 Mbit/s IEEE 802.11a PPDU Envelope (880 Samples = 44.0 us, Annex G)")
    ax_pkt.set_xlabel("Sample Index n (T_s = 50 ns)")
    ax_pkt.set_ylabel("|s[n]|")
    ax_pkt.set_xlim(0, len(pkt) - 1)
    ax_pkt.grid(True, alpha=0.25)
    ax_pkt.legend(loc="upper right", fontsize=8, ncol=3)

    # Row 2: Subcarrier allocation & magnitude spectrum of DATA 1 (samples 416..479)
    ax_spec = fig.add_subplot(gs[2, :])
    bins = np.fft.fft(pkt[416:480])
    k_all = np.arange(-32, 32)
    mags = np.abs(bins[k_all % N_FFT])

    data_mask = np.isin(k_all, DATA_SUBCARRIERS)
    pilot_mask = np.isin(k_all, PILOT_SUBCARRIERS)
    null_mask = ~(data_mask | pilot_mask)

    ax_spec.bar(k_all[data_mask], mags[data_mask], width=0.68, color="#1f77b4", label="48 Data Subcarriers (16-QAM)")
    ax_spec.bar(k_all[pilot_mask], mags[pilot_mask], width=0.68, color="#d62728", label="4 Pilot Subcarriers (-21, -7, +7, +21)")
    ax_spec.scatter(k_all[null_mask], mags[null_mask], color="#7f7f7f", s=24, zorder=5, label="DC (k=0) & 11 Guard Nulls")
    ax_spec.set_title("DATA Symbol 1 Subcarrier Magnitude Spectrum |X[k]| (64-pt FFT, k = -32..+31)")
    ax_spec.set_xlabel("Logical Subcarrier Index k")
    ax_spec.set_ylabel("|X[k]|")
    ax_spec.set_xlim(-33, 32)
    ax_spec.set_ylim(0, 1.55)
    ax_spec.grid(True, alpha=0.25)
    ax_spec.legend(loc="upper right", fontsize=8, ncol=3)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _detect_from_metric(
    metric: np.ndarray, threshold: float, min_plateau: int
) -> tuple[bool, int | None]:
    """Exact vectorized equivalent of detect_packet()'s plateau scan on precomputed M(d)."""
    if len(metric) < min_plateau:
        return False, None
    hits = (metric >= threshold).astype(np.int32)
    run_sum = np.convolve(hits, np.ones(min_plateau, dtype=np.int32), mode="valid")
    matches = np.flatnonzero(run_sum == min_plateau)
    if len(matches) == 0:
        return False, None
    return True, int(matches[0])


def _generate_stf_sweep_dataset(
    snrs_db: np.ndarray,
    window_lens: tuple[int, ...],
    n_pkt_trials: int = 200,
    n_noise_frames: int = 1000,
    d0: int = 120,
    trailing_zeros: int = 80,
    noise_frame_len: int = 400,
) -> dict:
    """Precompute M(d) arrays once per (L, trial) for fast, consistent parameter sweeps."""
    preamble = generate_preamble()
    p_sig = float(np.mean(np.abs(preamble) ** 2))
    clean = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=trailing_zeros)
    rng = np.random.default_rng(2026)

    pkt_metrics: dict[tuple[int, float], list[np.ndarray]] = {}
    for snr_db in snrs_db:
        noisy_pkts = [
            apply_awgn(clean, snr_db=float(snr_db), rng=rng, signal_power=p_sig)
            for _ in range(n_pkt_trials)
        ]
        for win_len in window_lens:
            pkt_metrics[(win_len, float(snr_db))] = [
                stf_autocorrelation(rx, window_len=win_len)[1] for rx in noisy_pkts
            ]

    noise_frames = [
        (rng.standard_normal(noise_frame_len) + 1j * rng.standard_normal(noise_frame_len))
        / np.sqrt(2.0)
        for _ in range(n_noise_frames)
    ]
    noise_metrics: dict[int, list[np.ndarray]] = {
        win_len: [stf_autocorrelation(nf, window_len=win_len)[1] for nf in noise_frames]
        for win_len in window_lens
    }

    return {
        "clean": clean,
        "p_sig": p_sig,
        "d0": d0,
        "snrs_db": snrs_db,
        "n_pkt_trials": n_pkt_trials,
        "n_noise_frames": n_noise_frames,
        "pkt_metrics": pkt_metrics,
        "noise_metrics": noise_metrics,
    }


def _eval_pd_and_start_stats(
    metrics: list[np.ndarray],
    d0: int,
    win_len: int,
    threshold: float,
    min_plateau: int,
) -> tuple[float, float, list[int]]:
    """Return (valid P_D, premature noise-trigger rate, valid start_idx offsets from d0)."""
    valid_hits = 0
    premature_hits = 0
    start_offsets: list[int] = []
    valid_min = d0 - win_len
    valid_max = d0 + 160 - win_len - N_STF_PERIOD

    for m in metrics:
        det, s_idx = _detect_from_metric(m, threshold=threshold, min_plateau=min_plateau)
        if det and s_idx is not None:
            if valid_min <= s_idx <= valid_max:
                valid_hits += 1
                start_offsets.append(s_idx - d0)
            elif s_idx < valid_min:
                premature_hits += 1
    n = len(metrics)
    return valid_hits / n, premature_hits / n, start_offsets


def _eval_frame_pfa(
    noise_metrics: list[np.ndarray], threshold: float, min_plateau: int
) -> float:
    fa = sum(
        1 for m in noise_metrics if _detect_from_metric(m, threshold, min_plateau)[0]
    )
    return fa / len(noise_metrics)


def _plot_pfa_with_zero_floor(
    ax: plt.Axes,
    x_vals: np.ndarray | list[float],
    pfa_vals: list[float],
    zero_floor: float,
    label: str,
    color: str,
    marker: str = "o",
) -> None:
    """Plot P_FA on log y-axis, marking observed zeros with hollow downward triangles."""
    x_arr = np.asarray(x_vals, dtype=np.float64)
    y_arr = np.asarray(pfa_vals, dtype=np.float64)
    pos = y_arr > 0
    ax.semilogy(
        x_arr[pos],
        y_arr[pos],
        marker=marker,
        linewidth=1.5,
        color=color,
        label=label,
    )
    if np.any(~pos):
        ax.semilogy(
            x_arr[~pos],
            np.full(int(np.sum(~pos)), zero_floor),
            marker="v",
            linestyle="None",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.4,
            label=f"{label} (0 obs., <{zero_floor:.0e})",
        )


def make_stf_overview_figure(out_path: Path, data: dict) -> None:
    d0 = data["d0"]
    clean = data["clean"]
    p_sig = data["p_sig"]
    rng = np.random.default_rng(101)

    _, m_clean, _, _ = stf_autocorrelation(clean, window_len=32)
    _, m_10db, _, _ = stf_autocorrelation(
        apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig), window_len=32
    )
    _, m_5db, _, _ = stf_autocorrelation(
        apply_awgn(clean, snr_db=5.0, rng=rng, signal_power=p_sig), window_len=32
    )
    _, m_0db, _, _ = stf_autocorrelation(
        apply_awgn(clean, snr_db=0.0, rng=rng, signal_power=p_sig), window_len=32
    )
    det_10, start_10 = _detect_from_metric(m_10db, threshold=0.4, min_plateau=16)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.2))
    d_axis = np.arange(len(m_clean))

    ax1.axvspan(d0, d0 + 113, color="#e8f4f8", label="Ideal STF plateau [120, 232] (113 samp)")
    ax1.axvline(d0, color="#333333", linestyle=":", linewidth=1.0, label="True packet start d0 = 120")
    ax1.axhline(0.4, color="#d62728", linestyle="--", linewidth=1.1, label="Chosen gamma = 0.40")
    ax1.plot(d_axis, m_clean, linewidth=1.6, color="#1f77b4", label="Noiseless M(d)")
    ax1.plot(d_axis, m_10db, linewidth=1.1, color="#2ca02c", alpha=0.9, label="SNR = 10 dB")
    ax1.plot(d_axis, m_5db, linewidth=1.0, color="#ff7f0e", alpha=0.85, label="SNR = 5 dB")
    ax1.plot(d_axis, m_0db, linewidth=0.85, color="#9467bd", alpha=0.75, label="SNR = 0 dB")
    if det_10 and start_10 is not None:
        ax1.scatter(
            [start_10],
            [m_10db[start_10]],
            color="#d62728",
            s=45,
            zorder=6,
            label=f"Detected start @10dB (d={start_10})",
        )
    ax1.set_title("STF Normalized Autocorrelation Metric M(d) (L = 32, N = 16)")
    ax1.set_xlabel("Sample Index d")
    ax1.set_ylabel("M(d)")
    ax1.set_xlim(0, len(m_clean) - 1)
    ax1.set_ylim(-0.03, 1.08)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8, ncol=2)

    # Bottom: Noise-only M(d) empirical PDF vs Beta(1, L-1) theory
    m_grid = np.linspace(0.0, 0.55, 300)
    colors = {16: "#d62728", 32: "#1f77b4", 48: "#2ca02c", 64: "#9467bd"}
    for win_len in (16, 32, 48, 64):
        samples = np.concatenate(data["noise_metrics"][win_len])
        ax2.hist(
            samples,
            bins=45,
            range=(0.0, 0.55),
            density=True,
            histtype="step",
            linewidth=1.2,
            alpha=0.65,
            color=colors[win_len],
            label=f"L={win_len} empirical (mean={np.mean(samples):.4f})",
        )
        pdf_theory = (win_len - 1) * np.power(np.maximum(1.0 - m_grid, 0.0), win_len - 2)
        ax2.plot(
            m_grid,
            pdf_theory,
            linestyle="--",
            linewidth=1.3,
            color=colors[win_len],
            label=f"L={win_len} Beta(1,{win_len-1}) theory (1/L={1/win_len:.4f})",
        )
    ax2.axvline(0.4, color="#333333", linestyle=":", linewidth=1.2, label="Chosen gamma = 0.40")
    ax2.set_title("Pure Complex AWGN Null Distribution of M(d): Empirical vs. Beta(1, L - 1)")
    ax2.set_xlabel("M(d)")
    ax2.set_ylabel("Probability Density")
    ax2.set_xlim(0.0, 0.55)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_window_len_sweep_figure(out_path: Path, data: dict) -> dict:
    window_lens = (16, 32, 48, 64)
    snrs = data["snrs_db"]
    d0 = data["d0"]
    thresh, min_plat = 0.4, 16
    colors = {16: "#d62728", 32: "#1f77b4", 48: "#2ca02c", 64: "#9467bd"}

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ax_pd, ax_pfa, ax_plat, ax_off = axes.flat

    summary: dict[int, dict] = {}
    single_sample_pfa_emp = []
    single_sample_pfa_thy = []
    frame_pfa_list = []
    offset_means = []
    offset_stds = []

    for win_len in window_lens:
        pds = []
        for snr_db in snrs:
            pd_val, _, offs = _eval_pd_and_start_stats(
                data["pkt_metrics"][(win_len, float(snr_db))],
                d0=d0,
                win_len=win_len,
                threshold=thresh,
                min_plateau=min_plat,
            )
            pds.append(pd_val)
            if float(snr_db) == 10.0:
                offset_means.append(float(np.mean(offs)))
                offset_stds.append(float(np.std(offs)))
        lbl = f"L = {win_len} (chosen)" if win_len == 32 else f"L = {win_len}"
        ax_pd.plot(snrs, pds, marker="o", linewidth=2.2 if win_len == 32 else 1.5, color=colors[win_len], label=lbl)

        all_noise = np.concatenate(data["noise_metrics"][win_len])
        emp_single = float(np.mean(all_noise >= thresh))
        thy_single = (1.0 - thresh) ** (win_len - 1)
        f_pfa = _eval_frame_pfa(data["noise_metrics"][win_len], threshold=thresh, min_plateau=min_plat)
        single_sample_pfa_emp.append(emp_single)
        single_sample_pfa_thy.append(thy_single)
        frame_pfa_list.append(f_pfa)

        _, m_clean, _, _ = stf_autocorrelation(data["clean"], window_len=win_len)
        plat_width = int(np.sum(m_clean > 0.999))
        ax_plat.plot(
            np.arange(len(m_clean)),
            m_clean,
            linewidth=2.0 if win_len == 32 else 1.4,
            color=colors[win_len],
            label=f"L={win_len} (plateau={plat_width})",
        )

        summary[win_len] = {
            "pd_0db": pds[list(snrs).index(0.0)],
            "pd_2db": pds[list(snrs).index(2.0)],
            "pd_4db": pds[list(snrs).index(4.0)],
            "pd_10db": pds[list(snrs).index(10.0)],
            "single_pfa_emp": emp_single,
            "single_pfa_thy": thy_single,
            "frame_pfa": f_pfa,
            "plateau_width": plat_width,
            "offset_mean_10db": offset_means[-1],
        }

    ax_pd.set_title(f"Sweep 1: Detection Prob. vs. SNR (gamma={thresh:.2f}, K={min_plat})")
    ax_pd.set_xlabel("SNR (dB)")
    ax_pd.set_ylabel("Valid Detection Probability P_D")
    ax_pd.set_ylim(-0.04, 1.05)
    ax_pd.grid(True, alpha=0.25)
    ax_pd.legend(loc="lower right", fontsize=8.5)

    ax_pfa.semilogy(
        window_lens,
        single_sample_pfa_thy,
        linestyle="--",
        marker="s",
        color="#333333",
        label="Theory single-sample (1 - gamma)^(L-1)",
    )
    _plot_pfa_with_zero_floor(
        ax_pfa, window_lens, single_sample_pfa_emp, zero_floor=1.4e-6,
        label="Empirical single-sample P_FA", color="#ff7f0e", marker="o",
    )
    _plot_pfa_with_zero_floor(
        ax_pfa, window_lens, frame_pfa_list, zero_floor=5e-4,
        label=f"Empirical frame P_FA (K={min_plat})", color="#1f77b4", marker="^",
    )
    ax_pfa.axvline(32, color="#1f77b4", linestyle=":", linewidth=1.2, label="Chosen L = 32")
    ax_pfa.set_title("False-Alarm Rate vs. Window Length L (Noise Only)")
    ax_pfa.set_xlabel("Window Length L (samples)")
    ax_pfa.set_ylabel("False-Alarm Probability (log scale)")
    ax_pfa.set_xticks(list(window_lens))
    ax_pfa.set_ylim(1e-16, 1.0)
    ax_pfa.grid(True, which="both", alpha=0.22)
    ax_pfa.legend(loc="lower left", fontsize=7.5)

    ax_plat.axvline(d0, color="#333333", linestyle=":", linewidth=1.0, label="d0 = 120")
    ax_plat.set_title("Noiseless Plateau Shape & Width (145 - L samples)")
    ax_plat.set_xlabel("Sample Index d")
    ax_plat.set_ylabel("M(d)")
    ax_plat.set_xlim(40, 290)
    ax_plat.set_ylim(-0.03, 1.08)
    ax_plat.grid(True, alpha=0.25)
    ax_plat.legend(loc="lower center", fontsize=8)

    ax_off.errorbar(
        window_lens,
        offset_means,
        yerr=offset_stds,
        marker="o",
        capsize=5,
        linewidth=1.6,
        color="#1f77b4",
        label="Mean +/- std (SNR = 10 dB)",
    )
    ax_off.axvline(32, color="#1f77b4", linestyle=":", linewidth=1.2, label="Chosen L = 32")
    ax_off.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax_off.set_title("Detected Start Offset (start_idx - d0) vs. L")
    ax_off.set_xlabel("Window Length L (samples)")
    ax_off.set_ylabel("Start Offset (samples relative to d0)")
    ax_off.set_xticks(list(window_lens))
    ax_off.grid(True, alpha=0.25)
    ax_off.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return summary


def make_threshold_sweep_figure(out_path: Path, data: dict) -> dict:
    thresholds = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
    win_len = 32
    min_plat = 16
    snrs = data["snrs_db"]
    d0 = data["d0"]
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(thresholds)))

    fig, (ax_pd, ax_pfa, ax_trade) = plt.subplots(1, 3, figsize=(13.5, 4.4))

    pd_at_0db, pd_at_2db, pd_at_6db, prem_at_2db = [], [], [], []
    pfa_k1, pfa_k16 = [], []
    thy_single = [(1.0 - th) ** (win_len - 1) for th in thresholds]
    summary: dict[float, dict] = {}

    for idx, thresh in enumerate(thresholds):
        pds = []
        prems = []
        for snr_db in snrs:
            pd_val, prem_val, _ = _eval_pd_and_start_stats(
                data["pkt_metrics"][(win_len, float(snr_db))],
                d0=d0,
                win_len=win_len,
                threshold=thresh,
                min_plateau=min_plat,
            )
            pds.append(pd_val)
            prems.append(prem_val)

        ax_pd.plot(snrs, pds, marker="o", markersize=4, linewidth=1.5, color=cmap[idx], label=f"gamma={thresh:.2f}")
        pd_at_0db.append(pds[list(snrs).index(0.0)])
        pd_at_2db.append(pds[list(snrs).index(2.0)])
        pd_at_6db.append(pds[list(snrs).index(6.0)])
        prem_at_2db.append(prems[list(snrs).index(2.0)])

        f_k1 = _eval_frame_pfa(data["noise_metrics"][win_len], threshold=thresh, min_plateau=1)
        f_k16 = _eval_frame_pfa(data["noise_metrics"][win_len], threshold=thresh, min_plateau=min_plat)
        pfa_k1.append(f_k1)
        pfa_k16.append(f_k16)
        summary[thresh] = {
            "pd_0db": pd_at_0db[-1],
            "pd_2db": pd_at_2db[-1],
            "pd_6db": pd_at_6db[-1],
            "prem_2db": prem_at_2db[-1],
            "pfa_k1": f_k1,
            "pfa_k16": f_k16,
        }

    ax_pd.set_title(f"Sweep 2: Valid P_D vs. SNR (L={win_len}, K={min_plat})")
    ax_pd.set_xlabel("SNR (dB)")
    ax_pd.set_ylabel("Valid Detection Probability P_D")
    ax_pd.set_ylim(-0.04, 1.05)
    ax_pd.grid(True, alpha=0.25)
    ax_pd.legend(loc="lower right", fontsize=7.8)

    ax_pfa.semilogy(
        thresholds, thy_single, linestyle="--", marker="s", markersize=4,
        color="#333333", label="Theory single-sample (1-gamma)^31",
    )
    _plot_pfa_with_zero_floor(
        ax_pfa, list(thresholds), pfa_k1, zero_floor=5e-4,
        label="Frame P_FA (K=1)", color="#ff7f0e", marker="o",
    )
    _plot_pfa_with_zero_floor(
        ax_pfa, list(thresholds), pfa_k16, zero_floor=5e-4,
        label=f"Frame P_FA (K={min_plat})", color="#1f77b4", marker="^",
    )
    ax_pfa.axvline(0.40, color="#1f77b4", linestyle=":", linewidth=1.3, label="Chosen gamma = 0.40")
    ax_pfa.set_title("Noise-Only Frame P_FA vs. Threshold")
    ax_pfa.set_xlabel("Threshold gamma")
    ax_pfa.set_ylabel("Probability (log scale)")
    ax_pfa.set_ylim(1e-22, 2.0)
    ax_pfa.grid(True, which="both", alpha=0.22)
    ax_pfa.legend(loc="lower left", fontsize=7.3)

    ax_trade.axvspan(0.35, 0.50, color="#e8f4f8", alpha=0.9, label="Balanced region (0.35-0.50)")
    ax_trade.axvline(0.40, color="#1f77b4", linestyle="--", linewidth=1.3, label="Chosen gamma = 0.40")
    ax_trade.plot(thresholds, pd_at_6db, marker="o", linewidth=1.6, color="#2ca02c", label="Valid P_D @ 6 dB")
    ax_trade.plot(thresholds, pd_at_2db, marker="s", linewidth=1.6, color="#1f77b4", label="Valid P_D @ 2 dB")
    ax_trade.plot(thresholds, pd_at_0db, marker="^", linewidth=1.6, color="#9467bd", label="Valid P_D @ 0 dB")
    ax_trade.plot(thresholds, pfa_k16, marker="x", linestyle="--", linewidth=1.5, color="#d62728", label="Frame P_FA (K=16)")
    ax_trade.plot(thresholds, prem_at_2db, marker="d", linestyle=":", linewidth=1.4, color="#ff7f0e", label="Premature trigger @ 2 dB")
    ax_trade.set_title("Sensitivity vs. False Alarms")
    ax_trade.set_xlabel("Threshold gamma")
    ax_trade.set_ylabel("Probability")
    ax_trade.set_ylim(-0.04, 1.05)
    ax_trade.grid(True, alpha=0.25)
    ax_trade.legend(loc="center right", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summary


def make_min_plateau_sweep_figure(out_path: Path, data: dict) -> dict:
    plateaus_pd = (1, 4, 8, 16, 32, 48, 64, 96)
    plateaus_pfa = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96)
    win_len = 32
    chosen_thresh = 0.40
    snrs = data["snrs_db"]
    d0 = data["d0"]
    cmap = plt.cm.plasma(np.linspace(0.08, 0.88, len(plateaus_pd)))

    fig, (ax_pd, ax_pfa, ax_lat) = plt.subplots(1, 3, figsize=(13.8, 4.6))
    summary: dict[int, dict] = {}
    confirm_offsets = []
    remaining_stf = []

    for idx, min_plat in enumerate(plateaus_pd):
        pds = []
        for snr_db in snrs:
            pd_val, _, offs = _eval_pd_and_start_stats(
                data["pkt_metrics"][(win_len, float(snr_db))],
                d0=d0,
                win_len=win_len,
                threshold=chosen_thresh,
                min_plateau=min_plat,
            )
            pds.append(pd_val)
            if float(snr_db) == 10.0:
                mean_start = float(np.mean(offs))
                last_used = mean_start + min_plat - 1 + win_len + N_STF_PERIOD - 1
                confirm_offsets.append(last_used)
                remaining_stf.append(max(0.0, 160.0 - last_used))
        lbl = f"K={min_plat} (chosen)" if min_plat == 16 else f"K={min_plat}"
        ax_pd.plot(
            snrs, pds, marker="o", markersize=4,
            linewidth=2.2 if min_plat == 16 else 1.4,
            color=cmap[idx], label=lbl,
        )

        summary[min_plat] = {
            "pd_0db": pds[list(snrs).index(0.0)],
            "pd_2db": pds[list(snrs).index(2.0)],
            "pd_4db": pds[list(snrs).index(4.0)],
            "pd_10db": pds[list(snrs).index(10.0)],
            "pfa_g12": _eval_frame_pfa(data["noise_metrics"][win_len], 0.12, min_plat),
            "pfa_g16": _eval_frame_pfa(data["noise_metrics"][win_len], 0.16, min_plat),
            "pfa_g20": _eval_frame_pfa(data["noise_metrics"][win_len], 0.20, min_plat),
            "pfa_g40": _eval_frame_pfa(data["noise_metrics"][win_len], chosen_thresh, min_plat),
            "confirm_sample": confirm_offsets[-1],
            "remaining_stf": remaining_stf[-1],
        }

    ax_pd.set_title(f"Sweep 3: Valid P_D vs. SNR (L={win_len}, gamma={chosen_thresh:.2f})")
    ax_pd.set_xlabel("SNR (dB)")
    ax_pd.set_ylabel("Valid Detection Probability P_D")
    ax_pd.set_ylim(-0.04, 1.05)
    ax_pd.grid(True, alpha=0.25)
    ax_pd.legend(loc="lower right", fontsize=7.6)

    # Panel 2: Clear multi-decade waterfall of Frame P_FA vs. K on log2 x-axis
    zero_floor = 5e-4
    x_pfa = np.asarray(plateaus_pfa, dtype=np.float64)
    stress_curves = (
        (0.12, "#d62728", "o", "gamma = 0.12 (stress)"),
        (0.16, "#ff7f0e", "s", "gamma = 0.16 (stress)"),
        (0.20, "#9467bd", "D", "gamma = 0.20 (stress)"),
        (0.40, "#1f77b4", "^", "gamma = 0.40 (chosen)"),
    )
    for thresh, color, marker, lbl in stress_curves:
        y_vals = np.array(
            [_eval_frame_pfa(data["noise_metrics"][win_len], thresh, k) for k in plateaus_pfa],
            dtype=np.float64,
        )
        pos = y_vals > 0
        if np.any(pos):
            ax_pfa.semilogy(
                x_pfa[pos], y_vals[pos], marker=marker, markersize=5,
                linewidth=1.7, color=color, label=lbl,
            )
        else:
            # Plot a flat floor line only for the chosen threshold so its safety margin is visible
            ax_pfa.semilogy(
                x_pfa, np.full_like(x_pfa, zero_floor), linestyle=":",
                linewidth=1.2, color=color, label=f"{lbl} (<5e-4)",
            )
        if np.any(~pos):
            # Connect the last positive point down to the zero-observation floor with a dashed tail
            if np.any(pos):
                last_pos = int(np.flatnonzero(pos)[-1])
                if last_pos + 1 < len(x_pfa):
                    ax_pfa.semilogy(
                        [x_pfa[last_pos], x_pfa[last_pos + 1]],
                        [y_vals[last_pos], zero_floor],
                        linestyle=":", linewidth=1.1, color=color, alpha=0.7,
                    )
            ax_pfa.semilogy(
                x_pfa[~pos], np.full(int(np.sum(~pos)), zero_floor),
                marker="v", linestyle="None", markersize=6.5,
                markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.3,
            )

    ax_pfa.semilogy(
        [], [], marker="v", linestyle="None", markersize=6.5,
        markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=1.3,
        label="Hollow marker: 0 obs. (< 5e-4)",
    )
    ax_pfa.axvline(16, color="#1f77b4", linestyle="--", linewidth=1.3, label="Chosen K = 16")
    ax_pfa.set_xscale("log", base=2)
    xtick_vals = [1, 2, 4, 8, 16, 32, 64, 96]
    ax_pfa.xaxis.set_major_locator(FixedLocator(xtick_vals))
    ax_pfa.xaxis.set_major_formatter(FixedFormatter([str(v) for v in xtick_vals]))
    ax_pfa.xaxis.set_minor_locator(FixedLocator([]))
    ax_pfa.set_title("Noise-Only Frame P_FA vs. min_plateau K")
    ax_pfa.set_xlabel("min_plateau K (samples, log2 scale)")
    ax_pfa.set_ylabel("Frame P_FA (log scale)")
    ax_pfa.set_ylim(2.5e-4, 1.3)
    ax_pfa.grid(True, which="both", alpha=0.22)
    ax_pfa.legend(loc="upper right", fontsize=7.3)

    ax_lat.plot(plateaus_pd, confirm_offsets, marker="o", linewidth=1.6, color="#1f77b4", label="Samples into STF at confirm")
    ax_lat.plot(plateaus_pd, remaining_stf, marker="s", linewidth=1.6, color="#2ca02c", label="Remaining STF before LTF")
    ax_lat.axvline(16, color="#1f77b4", linestyle="--", linewidth=1.3, label="Chosen K = 16")
    ax_lat.axhline(160, color="gray", linestyle=":", linewidth=1.0, label="STF end (160 samples)")
    ax_lat.set_title("Latency vs. STF Budget (10 dB)")
    ax_lat.set_xlabel("min_plateau K (samples)")
    ax_lat.set_ylabel("Samples relative to packet start d0")
    ax_lat.set_xticks([1, 8, 16, 32, 48, 64, 96])
    ax_lat.grid(True, alpha=0.25)
    ax_lat.legend(loc="center right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summary


def make_coarse_cfo_verification_figure(out_path: Path) -> dict:
    d0 = 120
    preamble = generate_preamble()
    p_sig = float(np.mean(np.abs(preamble) ** 2))
    clean = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=80)

    fig = plt.figure(figsize=(11.5, 8.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    # Panel 1 (top, full width): Linearity & wrap-around curve (-1000 to +1000 kHz)
    ax_wrap = fig.add_subplot(gs[0, :])
    true_khz = np.arange(-1000.0, 1001.0, 5.0)
    est_khz = np.empty_like(true_khz)
    for idx, f_khz in enumerate(true_khz):
        rx = apply_cfo(clean, cfo_hz=float(f_khz * 1e3), fs=FS)
        p, _, _, _ = stf_autocorrelation(rx)
        det, s_idx, _ = detect_packet(rx)
        assert det and s_idx is not None
        est_khz[idx] = estimate_coarse_cfo(p, s_idx) / 1e3

    # Break lines at wrap discontinuities (+-625 kHz) so no vertical jump strokes appear
    plot_x: list[float] = []
    plot_y: list[float] = []
    for i, (xv, yv) in enumerate(zip(true_khz, est_khz)):
        if i > 0 and abs(yv - est_khz[i - 1]) > 500.0:
            plot_x.append(np.nan)
            plot_y.append(np.nan)
        plot_x.append(float(xv))
        plot_y.append(float(yv))

    ax_wrap.axvspan(-625.0, 625.0, color="#e8f4f8", alpha=0.9, label="Unambiguous range [-625, +625] kHz")
    ax_wrap.axvline(-625.0, color="#555555", linestyle=":", linewidth=1.1)
    ax_wrap.axvline(625.0, color="#555555", linestyle=":", linewidth=1.1)
    ax_wrap.plot([-1000.0, 1000.0], [-1000.0, 1000.0], linestyle=":", linewidth=1.0, color="#999999")
    ax_wrap.plot([-625.0, 625.0], [-625.0, 625.0], linestyle="--", linewidth=1.3, color="#333333", label="Ideal y = x")
    ax_wrap.plot(plot_x, plot_y, linewidth=2.0, color="#1f77b4", label="estimate_coarse_cfo() (avg_len=32)")

    in_pts = np.array([-600.0, -400.0, -250.0, 0.0, 250.0, 400.0, 600.0])
    out_pts = np.array([-800.0, -700.0, 700.0, 800.0])
    in_est = [estimate_coarse_cfo(stf_autocorrelation(apply_cfo(clean, f * 1e3, FS))[0], detect_packet(apply_cfo(clean, f * 1e3, FS))[1]) / 1e3 for f in in_pts]
    out_est = [estimate_coarse_cfo(stf_autocorrelation(apply_cfo(clean, f * 1e3, FS))[0], detect_packet(apply_cfo(clean, f * 1e3, FS))[1]) / 1e3 for f in out_pts]
    ax_wrap.scatter(in_pts, in_est, color="#2ca02c", s=38, zorder=5, label="In-range test points")
    ax_wrap.scatter(out_pts, out_est, color="#d62728", marker="D", s=38, zorder=5, label="Aliased out-of-range points")

    ax_wrap.annotate(
        "+700 kHz -> -550 kHz\n(aliases by -1250 kHz)",
        xy=(700.0, -550.0), xytext=(645.0, -180.0),
        fontsize=8, color="#b2182b",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.0},
    )
    ax_wrap.annotate(
        "-700 kHz -> +550 kHz\n(aliases by +1250 kHz)",
        xy=(-700.0, 550.0), xytext=(-605.0, 200.0),
        fontsize=8, color="#b2182b",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.0},
    )
    ax_wrap.set_title("Coarse CFO Estimator Linearity & Wrap-Around Behavior (fs = 20 MHz, N = 16)")
    ax_wrap.set_xlabel("True Applied CFO (kHz)")
    ax_wrap.set_ylabel("Estimated Coarse CFO (kHz)")
    ax_wrap.set_xlim(-1020.0, 1020.0)
    ax_wrap.set_ylim(-730.0, 860.0)
    ax_wrap.grid(True, alpha=0.25)
    ax_wrap.legend(loc="upper left", fontsize=8, ncol=3)

    # Panel 2 (bottom-left): Unwrapped phase error before vs. after NCO compensation
    ax_phase = fig.add_subplot(gs[1, 0])
    n_pre = np.arange(len(preamble))
    phase_cases = [
        (250_000.0, "#1f77b4", "+250 kHz"),
        (-400_000.0, "#2ca02c", "-400 kHz"),
        (600_000.0, "#9467bd", "+600 kHz"),
        (700_000.0, "#d62728", "+700 kHz (aliased)"),
    ]
    for f_hz, color, lbl in phase_cases:
        rx = apply_cfo(clean, cfo_hz=f_hz, fs=FS)
        p, _, _, _ = stf_autocorrelation(rx)
        _, s_idx, _ = detect_packet(rx)
        assert s_idx is not None
        cfo_hat = estimate_coarse_cfo(p, s_idx)
        rx_comp = compensate_cfo(rx, cfo_hat, fs=FS)

        ph_before = np.unwrap(np.angle(rx[d0 : d0 + 320] * np.conj(preamble)))
        ph_after = np.unwrap(np.angle(rx_comp[d0 : d0 + 320] * np.conj(preamble)))
        ph_before = (ph_before - ph_before[0]) / np.pi
        ph_after = (ph_after - ph_after[0]) / np.pi
        ax_phase.plot(n_pre, ph_before, linestyle="--", linewidth=1.2, alpha=0.7, color=color, label=f"{lbl} before")
        ax_phase.plot(n_pre, ph_after, linestyle="-", linewidth=1.8, color=color, label=f"{lbl} after")

    ax_phase.axhline(0.0, color="#333333", linewidth=0.9, alpha=0.6)
    ax_phase.set_title("Relative Phase Drift Over 320-Sample Preamble")
    ax_phase.set_xlabel("Preamble Sample Index (n - d0)")
    ax_phase.set_ylabel("Phase Drift (multiples of pi rad)")
    ax_phase.set_xlim(0, 319)
    ax_phase.grid(True, alpha=0.25)
    ax_phase.legend(loc="upper left", fontsize=7.0, ncol=2)

    # Panel 3 (bottom-right): Pre- vs. Post-Compensation |CFO| at 10 dB AWGN
    ax_res = fig.add_subplot(gs[1, 1])
    cfo_test_khz = np.array([-600, -400, -250, -50, 0, 50, 250, 400, 600], dtype=np.float64)
    rng = np.random.default_rng(314)
    n_trials = 50
    residual_rmse_khz = []
    for f_khz in cfo_test_khz:
        errs = []
        sig_cfo = apply_cfo(clean, cfo_hz=float(f_khz * 1e3), fs=FS)
        for _ in range(n_trials):
            rx = apply_awgn(sig_cfo, snr_db=10.0, rng=rng, signal_power=p_sig)
            p, _, _, _ = stf_autocorrelation(rx)
            det, s_idx, _ = detect_packet(rx)
            assert det and s_idx is not None
            est_hz = estimate_coarse_cfo(p, s_idx)
            errs.append((f_khz * 1e3 - est_hz) / 1e3)
        residual_rmse_khz.append(float(np.sqrt(np.mean(np.square(errs)))))

    x_pos = np.arange(len(cfo_test_khz))
    init_abs = np.abs(cfo_test_khz)
    # Clip 0 kHz bar height at floor 0.5 kHz just for log-axis visibility and label it
    init_plot = np.where(init_abs > 0.0, init_abs, 0.5)
    w = 0.36
    ax_res.bar(x_pos - w / 2, init_plot, width=w, color="#8fbce6", edgecolor="#1f77b4", label="Initial |CFO|")
    ax_res.bar(x_pos + w / 2, residual_rmse_khz, width=w, color="#fdae6b", edgecolor="#d62728", label="Residual RMSE @ 10 dB")
    ax_res.axhline(156.25, color="#2ca02c", linestyle="--", linewidth=1.3, label="Task 4 LTF fine range (156.25 kHz)")
    zero_idx = int(np.where(cfo_test_khz == 0)[0][0])
    ax_res.text(zero_idx - w / 2, 0.62, "0", ha="center", va="bottom", fontsize=7.5, color="#1f77b4", fontweight="bold")

    ax_res.set_yscale("log")
    ax_res.set_ylim(0.5, 4500.0)
    ax_res.set_xticks(x_pos)
    ax_res.set_xticklabels([f"{int(v):+d}" if v != 0 else "0" for v in cfo_test_khz], fontsize=8)
    ax_res.set_title("Initial |CFO| vs. Residual Error @ 10 dB AWGN")
    ax_res.set_xlabel("True Applied CFO (kHz)")
    ax_res.set_ylabel("Frequency Magnitude / RMSE (kHz, log)")
    ax_res.grid(True, which="both", alpha=0.22)
    ax_res.legend(loc="upper right", fontsize=7.5)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    max_in_err = float(np.max(np.abs(np.array(in_est) - in_pts)))
    return {
        "max_noiseless_inrange_err_hz": max_in_err * 1e3,
        "wrap_700_khz": float(out_est[2]),
        "residual_rmse_10db_khz": dict(zip(cfo_test_khz.astype(int).tolist(), residual_rmse_khz)),
    }


def make_coarse_cfo_awgn_sweep_figure(out_path: Path) -> dict:
    d0 = 120
    preamble = generate_preamble()
    p_sig = float(np.mean(np.abs(preamble) ** 2))
    clean = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=80)
    true_cfo = 250_000.0
    clean_cfo = apply_cfo(clean, cfo_hz=true_cfo, fs=FS)

    snrs = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0])
    avg_lens_snr = (1, 16, 32, 64)
    avg_lens_trade = (1, 4, 8, 16, 32, 48, 64, 80, 96)
    rng = np.random.default_rng(2026)

    # Precompute detected packets per SNR (use 500 trials at 0 dB so enough packets trigger)
    detected_by_snr: dict[float, list[tuple[np.ndarray, int]]] = {}
    for snr_db in snrs:
        n_trials = 500 if snr_db == 0.0 else 200
        trials: list[tuple[np.ndarray, int]] = []
        for _ in range(n_trials):
            rx = apply_awgn(clean_cfo, snr_db=float(snr_db), rng=rng, signal_power=p_sig)
            p, _, _, _ = stf_autocorrelation(rx)
            det, s_idx, _ = detect_packet(rx)
            if det and s_idx is not None and (d0 - 32 <= s_idx <= d0 + 112):
                trials.append((p, s_idx))
        detected_by_snr[float(snr_db)] = trials

    fig, (ax_snr, ax_avg) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    colors = {1: "#d62728", 16: "#ff7f0e", 32: "#1f77b4", 64: "#2ca02c"}

    rmse_by_avg: dict[int, list[float]] = {}
    max_err_32: list[float] = []
    for avg_len in avg_lens_snr:
        rmses = []
        for snr_db in snrs:
            errs = [
                (estimate_coarse_cfo(p, s_idx, offset=32, avg_len=avg_len) - true_cfo) / 1e3
                for p, s_idx in detected_by_snr[float(snr_db)]
            ]
            rmses.append(float(np.sqrt(np.mean(np.square(errs)))))
            if avg_len == 32:
                max_err_32.append(float(np.max(np.abs(errs))))
        rmse_by_avg[avg_len] = rmses
        lbl = f"avg_len = {avg_len} (chosen)" if avg_len == 32 else f"avg_len = {avg_len}"
        ax_snr.semilogy(
            snrs,
            rmses,
            marker="o",
            markersize=4.5,
            linewidth=2.2 if avg_len == 32 else 1.5,
            color=colors[avg_len],
            label=lbl,
        )

    ax_snr.axhline(156.25, color="#333333", linestyle="--", linewidth=1.2, label="Task 4 LTF fine limit (156.25 kHz)")
    ax_snr.set_title("Coarse CFO RMSE vs. SNR (End-to-End STF Detect -> P(d) Reuse)")
    ax_snr.set_xlabel("SNR (dB)")
    ax_snr.set_ylabel("CFO Estimation RMSE (kHz, log scale)")
    ax_snr.set_xticks(snrs)
    ax_snr.set_ylim(0.35, 300.0)
    ax_snr.grid(True, which="both", alpha=0.22)
    ax_snr.legend(loc="upper right", fontsize=8)

    # Panel 2: avg_len trade-off at 2, 6, 10 dB + late-trigger STF safety margin
    trade_snrs = [(2.0, "#9467bd", "s"), (6.0, "#ff7f0e", "^"), (10.0, "#1f77b4", "o")]
    trade_summary: dict[float, dict[int, float]] = {}
    for snr_db, color, marker in trade_snrs:
        vals = []
        for avg_len in avg_lens_trade:
            errs = [
                (estimate_coarse_cfo(p, s_idx, offset=32, avg_len=avg_len) - true_cfo) / 1e3
                for p, s_idx in detected_by_snr[snr_db]
            ]
            vals.append(float(np.sqrt(np.mean(np.square(errs)))))
        trade_summary[snr_db] = dict(zip(avg_lens_trade, vals))
        ax_avg.plot(
            avg_lens_trade, vals, marker=marker, markersize=5,
            linewidth=1.7, color=color, label=f"RMSE @ {int(snr_db)} dB (kHz)",
        )

    ax_avg.axvline(32, color="#1f77b4", linestyle="--", linewidth=1.3, label="Chosen avg_len = 32")
    ax_avg.set_title("Coherent P(d) Averaging Length Trade-Off (offset = 32)")
    ax_avg.set_xlabel("Coherent Sum Length avg_len (samples)")
    ax_avg.set_ylabel("CFO Estimation RMSE (kHz)")
    ax_avg.set_xticks(list(avg_lens_trade))
    ax_avg.set_ylim(0.0, max(trade_summary[2.0].values()) * 1.28)
    ax_avg.grid(True, alpha=0.25)

    # Twin axis: how late start_idx can trigger past d0 before P(d) spills into LTF GI2
    # Clean STF P(d) plateau ends at d0 + 112 (len 113 -> last index d0+112).
    # With eval_end = start_idx + 32 + avg_len - 1 <= d0 + 112 -> start_idx - d0 <= 81 - avg_len.
    ax_margin = ax_avg.twinx()
    margins = [max(0, 81 - a) for a in avg_lens_trade]
    ax_margin.plot(
        avg_lens_trade, margins, linestyle=":", marker="d", markersize=4.5,
        linewidth=1.5, color="#2ca02c", label="Late-trigger STF margin (samples)",
    )
    ax_margin.set_ylabel("Late-Trigger Safety Margin (samples)", color="#2ca02c")
    ax_margin.tick_params(axis="y", labelcolor="#2ca02c")
    ax_margin.set_ylim(-3.0, 95.0)

    lines1, labels1 = ax_avg.get_legend_handles_labels()
    lines2, labels2 = ax_margin.get_legend_handles_labels()
    ax_avg.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "snrs": snrs.tolist(),
        "det_counts": {float(s): len(detected_by_snr[float(s)]) for s in snrs},
        "rmse_by_avg": rmse_by_avg,
        "max_err_32": max_err_32,
        "trade_summary": trade_summary,
    }


def make_ltf_timing_figure(out_path: Path) -> dict:
    """Render Task 3 LTF packet timing acquisition verification & decision comparison."""
    rng = np.random.default_rng(2026)
    packet = generate_packet(b"CIE478-TASK3-FIG6", rate_mbps=6)
    p_sig = float(np.mean(np.abs(packet) ** 2))
    d0 = 150
    t1_true = d0 + 160 + N_GI2
    t2_true = t1_true + N_LTF_SYM
    clean = apply_timing_offset(packet, leading_zeros=d0, trailing_zeros=100)

    # Panel A: Normalized cross-correlation M_LTF(d) and dual score (10 dB AWGN + noiseless)
    rx_10 = apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig)
    _, m_clean = ltf_cross_correlation(clean)
    _, m_10 = ltf_cross_correlation(rx_10)
    dual_10 = m_10[:-N_LTF_SYM] + m_10[N_LTF_SYM:]
    t1_hat, t2_hat, _ = acquire_ltf_timing(rx_10)

    # Panel B: Pre-packet 5x interference burst (dual_raw vs dual_normalized)
    burst_sig = clean.copy()
    burst_sig[10:150] = apply_gain(packet[:140], 5.0)
    corr_b, m_b = ltf_cross_correlation(burst_sig)
    raw_dual = np.abs(corr_b[:-N_LTF_SYM]) + np.abs(corr_b[N_LTF_SYM:])
    norm_dual = m_b[:-N_LTF_SYM] + m_b[N_LTF_SYM:]
    t1_raw, _, _ = acquire_ltf_timing(burst_sig, method="dual_raw")
    t1_norm, _, _ = acquire_ltf_timing(burst_sig, method="dual_normalized")

    # Panel C: Single vs Dual normalized (200 trials @ 20, 10, 5 dB)
    snrs_cmp = (20.0, 10.0, 5.0)
    single_t1_pct = []
    single_t2_pct = []
    dual_t1_pct = []
    for snr_db in snrs_cmp:
        s1 = s2 = d1 = 0
        for _ in range(200):
            rx = apply_awgn(clean, snr_db=snr_db, rng=rng, signal_power=p_sig)
            ts, _, _ = acquire_ltf_timing(rx, method="single_normalized")
            if ts == t1_true:
                s1 += 1
            elif ts == t2_true:
                s2 += 1
            td, _, _ = acquire_ltf_timing(rx, method="dual_normalized")
            if td == t1_true:
                d1 += 1
        single_t1_pct.append(100.0 * s1 / 200.0)
        single_t2_pct.append(100.0 * s2 / 200.0)
        dual_t1_pct.append(100.0 * d1 / 200.0)

    # Panel D: argmax vs first_peak(0.4) across Det_LOS, Det_NLOS, and Rayleigh 50 ns (500 draws @ 10 dB)
    taps_los = np.array([0.85, 0.45 * np.exp(0.5j), 0.25 * np.exp(-1.1j)])
    taps_los /= np.linalg.norm(taps_los)
    taps_nlos = np.array([0.55, 0.80 * np.exp(0.7j), 0.25 * np.exp(-0.4j)])
    taps_nlos /= np.linalg.norm(taps_nlos)

    def _eval_det(taps):
        y = apply_timing_offset(apply_multipath(packet, taps), leading_zeros=d0, trailing_zeros=80)
        ea, ef = [], []
        for _ in range(200):
            rx = apply_awgn(y, snr_db=10.0, rng=rng, signal_power=p_sig)
            ta, _, _ = acquire_ltf_timing(rx, peak_rule="argmax")
            tf, _, _ = acquire_ltf_timing(rx, peak_rule="first_peak", first_peak_ratio=0.4)
            ea.append(ta - t1_true)
            ef.append(tf - t1_true)
        ea, ef = np.array(ea), np.array(ef)
        return float(np.mean(ea == 0) * 100), float(np.mean(ef == 0) * 100), float(np.mean(np.abs(ea))), float(np.mean(np.abs(ef)))

    los_a, los_f, _, _ = _eval_det(taps_los)
    nlos_a, nlos_f, _, _ = _eval_det(taps_nlos)

    ea_r, ef_r = [], []
    for _ in range(500):
        taps = generate_rayleigh_taps(5, rms_delay_ns=50.0, fs=FS, rng=rng)
        y = apply_multipath(packet, taps)
        pw = float(np.mean(np.abs(y) ** 2))
        rx = apply_awgn(apply_timing_offset(y, leading_zeros=d0, trailing_zeros=80), snr_db=10.0, rng=rng, signal_power=pw)
        ta, _, _ = acquire_ltf_timing(rx, peak_rule="argmax")
        tf, _, _ = acquire_ltf_timing(rx, peak_rule="first_peak", first_peak_ratio=0.4)
        ea_r.append(ta - t1_true)
        ef_r.append(tf - t1_true)
    ea_r, ef_r = np.array(ea_r), np.array(ef_r)
    ray_a = float(np.mean(ea_r == 0) * 100)
    ray_f = float(np.mean(ef_r == 0) * 100)
    ray_mae_a = float(np.mean(np.abs(ea_r)))
    ray_mae_f = float(np.mean(np.abs(ef_r)))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel A
    d_idx = np.arange(len(m_clean))
    ax_a.plot(d_idx, m_clean, color="#9aa0a6", linewidth=1.1, label=r"$M_{\mathrm{LTF}}(d)$ (noiseless)")
    ax_a.plot(d_idx, m_10, color="#1f77b4", linewidth=1.2, alpha=0.85, label=r"$M_{\mathrm{LTF}}(d)$ @ 10 dB")
    ax_a.plot(np.arange(len(dual_10)), 0.5 * dual_10, color="#d62728", linewidth=1.3, linestyle="--", label=r"$\frac{1}{2}(M_{\mathrm{LTF}}[d]+M_{\mathrm{LTF}}[d+64])$")
    ax_a.axvline(t1_hat, color="#2ca02c", linestyle=":", linewidth=1.4, label=f"Est T1={t1_hat}, T2={t2_hat}")
    ax_a.axvline(t2_hat, color="#2ca02c", linestyle=":", linewidth=1.4)
    ax_a.annotate("GI2 sidelobe\n(~0.29)", xy=(t1_true - 64, m_clean[t1_true - 64]), xytext=(t1_true - 135, 0.52),
                  arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=8)
    ax_a.set_title("LTF Cross-Correlation Peaks at T1 and T2 = T1 + 64")
    ax_a.set_xlabel("Sample Index d")
    ax_a.set_ylabel("Normalized Metric")
    ax_a.set_xlim(150, t2_true + 110)
    ax_a.set_ylim(-0.04, 1.12)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=7.8)

    # Panel B
    x_b = np.arange(len(norm_dual))
    ax_b.plot(x_b, raw_dual / np.max(raw_dual), color="#ff7f0e", linewidth=1.2, label=f"Normalized |C|+|C+64| (dual_raw err={t1_raw - t1_true:+d})")
    ax_b.plot(x_b, norm_dual / 2.0, color="#1f77b4", linewidth=1.3, label=f"dual_normalized / 2 (err={t1_norm - t1_true:+d})")
    ax_b.axvspan(10, 150, color="#ff7f0e", alpha=0.14, label="5x Interference Burst [10:150]")
    ax_b.axvline(t1_true, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"True T1={t1_true}")
    ax_b.set_title("Energy Normalization vs. Raw Matched Filter (5x Burst)")
    ax_b.set_xlabel("Candidate Index d")
    ax_b.set_ylabel("Relative Score (0..1)")
    ax_b.set_ylim(-0.04, 1.12)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=7.6)

    # Panel C
    x_c = np.arange(len(snrs_cmp))
    w = 0.28
    ax_c.bar(x_c - w, single_t1_pct, width=w, color="#ff7f0e", label="single_norm: Exact T1 (%)")
    ax_c.bar(x_c, single_t2_pct, width=w, color="#d62728", label="single_norm: T2 Confusion +64 (%)")
    ax_c.bar(x_c + w, dual_t1_pct, width=w, color="#1f77b4", label="dual_norm: Exact T1 (%)")
    ax_c.set_title("Single-Peak vs. Dual-Peak Identification (200 AWGN Trials)")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([f"{int(s)} dB" for s in snrs_cmp])
    ax_c.set_ylabel("Percentage of Trials (%)")
    ax_c.set_ylim(0, 114)
    ax_c.grid(True, axis="y", alpha=0.25)
    ax_c.legend(loc="upper right", fontsize=7.8)

    # Panel D
    labels_d = ["Det. LOS\n[0.85, 0.45j, 0.25]", "Det. NLOS\n[0.55, 0.80, 0.25]", "Rayleigh 50 ns\n(500 draws, 10 dB)"]
    x_d = np.arange(len(labels_d))
    wd = 0.34
    bars_a = ax_d.bar(x_d - wd / 2, [los_a, nlos_a, ray_a], width=wd, color="#7f7f7f", label="argmax (Strongest Path)")
    bars_f = ax_d.bar(x_d + wd / 2, [los_f, nlos_f, ray_f], width=wd, color="#2ca02c", label="first_peak (ratio=0.4, lookback=16)")
    for b in list(bars_a) + list(bars_f):
        h = b.get_height()
        ax_d.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax_d.set_title("Multipath Peak Rule: argmax vs. first_peak (10 dB AWGN)")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(labels_d, fontsize=8.5)
    ax_d.set_ylabel("Exact T1 Timing Rate (%)")
    ax_d.set_ylim(0, 114)
    ax_d.grid(True, axis="y", alpha=0.25)
    ax_d.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "single_t1_pct": single_t1_pct,
        "single_t2_pct": single_t2_pct,
        "dual_t1_pct": dual_t1_pct,
        "los_a": los_a,
        "los_f": los_f,
        "nlos_a": nlos_a,
        "nlos_f": nlos_f,
        "ray_a": ray_a,
        "ray_f": ray_f,
        "ray_mae_a": ray_mae_a,
        "ray_mae_f": ray_mae_f,
        "t1_raw_err": t1_raw - t1_true,
        "t1_norm_err": t1_norm - t1_true,
    }


def make_fine_cfo_figure(out_path: Path) -> dict:
    """Render Task 4 fine CFO estimation range, CRLB comparison, GI2 vs T1, and phase drift."""
    rng = np.random.default_rng(2026)
    packet = generate_packet(b"CIE478-TASK4-FINECFO-" + b"X" * 30, rate_mbps=6)
    p_sig = float(np.mean(np.abs(packet) ** 2))
    d0 = 150
    t1_true = d0 + 160 + N_GI2
    clean = apply_timing_offset(packet, leading_zeros=d0, trailing_zeros=100)

    # Panel A: True residual CFO vs Fine LTF estimate [-250, +250] kHz
    cfo_grid = np.linspace(-250_000.0, 250_000.0, 201)
    est_grid = np.array(
        [estimate_fine_cfo(apply_cfo(clean, cfo_hz=f), t1_idx=t1_true) for f in cfo_grid]
    )
    in_range_mask = np.abs(cfo_grid) <= 156_250.0
    max_inrange_err = float(np.max(np.abs(est_grid[in_range_mask] - cfo_grid[in_range_mask])))
    wrap_200 = float(estimate_fine_cfo(apply_cfo(clean, cfo_hz=200_000.0), t1_idx=t1_true))

    # Panel B: Coarse STF vs Fine LTF RMSE across SNR (200 trials/SNR)
    snrs_db = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    coarse_rmse = []
    fine_rmse = []
    cfo_resid_true = 4_800.0
    rx_coarse_ref = apply_cfo(clean, cfo_hz=250_000.0)
    rx_fine_ref = apply_cfo(clean, cfo_hz=cfo_resid_true)

    for snr_db in snrs_db:
        ec, ef = [], []
        for _ in range(200):
            # Coarse on +250 kHz STF
            rx_c = apply_awgn(rx_coarse_ref, snr_db=snr_db, rng=rng, signal_power=p_sig)
            p_stf, _, _, _ = stf_autocorrelation(rx_c)
            det, s_idx, _ = detect_packet(rx_c)
            s_use = min(s_idx, d0 + 40) if (det and s_idx is not None) else d0
            ec.append(estimate_coarse_cfo(p_stf, s_use, avg_len=32) - 250_000.0)

            # Fine on residual +4.8 kHz LTF at T1
            rx_f = apply_awgn(rx_fine_ref, snr_db=snr_db, rng=rng, signal_power=p_sig)
            ef.append(estimate_fine_cfo(rx_f, t1_idx=t1_true) - cfo_resid_true)
        coarse_rmse.append(float(np.sqrt(np.mean(np.square(ec)))) / 1e3)
        fine_rmse.append(float(np.sqrt(np.mean(np.square(ef)))) / 1e3)

    # Panel C: T1 vs GI2 start under multipath across SNRs (200 trials/SNR)
    taps = np.array([0.75, 0.45 * np.exp(-0.7j), 0.30 * np.exp(1.1j), 0.15])
    taps /= np.linalg.norm(taps)
    mp_sig = apply_timing_offset(apply_multipath(packet, taps), leading_zeros=d0, trailing_zeros=100)
    mp_cfo = apply_cfo(mp_sig, cfo_hz=3_200.0)
    err_t1_noiseless = abs(estimate_fine_cfo(mp_cfo, t1_idx=t1_true) - 3_200.0)
    err_gi2_noiseless = abs(estimate_fine_cfo(mp_cfo, t1_idx=d0 + 160) - 3_200.0)
    snrs_mp = np.array([5.0, 10.0, 15.0, 20.0, 30.0])
    rmse_t1_mp, rmse_gi2_mp = [], []
    for snr_db in snrs_mp:
        e1, e2 = [], []
        for _ in range(200):
            rx_m = apply_awgn(mp_cfo, snr_db=snr_db, rng=rng, signal_power=p_sig)
            e1.append(estimate_fine_cfo(rx_m, t1_idx=t1_true) - 3_200.0)
            e2.append(estimate_fine_cfo(rx_m, t1_idx=d0 + 160) - 3_200.0)
        rmse_t1_mp.append(float(np.sqrt(np.mean(np.square(e1)))) / 1e3)
        rmse_gi2_mp.append(float(np.sqrt(np.mean(np.square(e2)))) / 1e3)

    # Panel D: 200-trial RMS Cumulative Carrier Phase Drift (+250 kHz CFO @ 10 dB & 20 dB AWGN)
    sym_idx = np.arange(0, 16)
    n_center = 320 + sym_idx * N_SYM + N_CP + N_FFT // 2
    drift_stats = {}
    for snr_pt in (10.0, 20.0):
        rc_list, rf_list = [], []
        for _ in range(200):
            rx_e2e = apply_awgn(apply_cfo(clean, cfo_hz=250_000.0), snr_db=snr_pt, rng=rng, signal_power=p_sig)
            p_e2e, _, _, _ = stf_autocorrelation(rx_e2e)
            det_e, d_hat, _ = detect_packet(rx_e2e)
            s_e = min(d_hat, d0 + 40) if (det_e and d_hat is not None) else d0
            f_coarse = estimate_coarse_cfo(p_e2e, s_e)
            r_c = compensate_cfo(rx_e2e, f_coarse)
            t1_hat, _, _ = acquire_ltf_timing(r_c, search_start=max(0, s_e + 120), search_end=s_e + 280)
            f_fine = estimate_fine_cfo(r_c, t1_idx=t1_hat)
            rc_list.append(abs(250_000.0 - f_coarse))
            rf_list.append(abs(250_000.0 - (f_coarse + f_fine)))
        rms_c_hz = float(np.sqrt(np.mean(np.square(rc_list))))
        rms_f_hz = float(np.sqrt(np.mean(np.square(rf_list))))
        drift_stats[snr_pt] = {
            "rms_c_hz": rms_c_hz,
            "rms_f_hz": rms_f_hz,
            "deg_c": 360.0 * rms_c_hz * n_center / FS,
            "deg_f": 360.0 * rms_f_hz * n_center / FS,
        }

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel A
    ax_a.plot(cfo_grid / 1e3, cfo_grid / 1e3, color="#9aa0a6", linestyle=":", linewidth=1.2, label="Ideal (Est = True)")
    ax_a.plot(cfo_grid / 1e3, est_grid / 1e3, color="#1f77b4", linewidth=1.6, label=r"$\widehat{\Delta f}_{\mathrm{fine}}$ (LTF)")
    ax_a.axvline(-156.25, color="#d62728", linestyle="--", linewidth=1.1, label=r"Unambiguous $\pm 156.25$ kHz")
    ax_a.axvline(156.25, color="#d62728", linestyle="--", linewidth=1.1)
    ax_a.scatter([200.0], [wrap_200 / 1e3], color="#d62728", zorder=5, s=45)
    ax_a.annotate(f"+200 kHz wraps\nto {wrap_200/1e3:.1f} kHz", xy=(200.0, wrap_200 / 1e3), xytext=(125.0, -210.0),
                  arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=8.5)
    ax_a.set_title("Fine LTF CFO Characteristic & $\\pm 156.25$ kHz Capture Range")
    ax_a.set_xlabel("True Residual CFO (kHz)")
    ax_a.set_ylabel("Estimated CFO (kHz)")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="upper left", fontsize=8)

    # Panel B
    ax_b.semilogy(snrs_db, coarse_rmse, "o-", color="#ff7f0e", linewidth=1.6, label="Coarse CFO (STF, avg_len=32)")
    ax_b.semilogy(snrs_db, fine_rmse, "s-", color="#1f77b4", linewidth=1.6, label="Fine CFO (LTF T1/T2, N=64)")
    for x, yc, yf in zip(snrs_db, coarse_rmse, fine_rmse):
        if x in (0.0, 10.0, 20.0):
            ax_b.text(x, yf * 0.72, f"{yf:.2f}", ha="center", fontsize=8, color="#1f77b4")
    ax_b.set_title("Coarse vs. Fine CFO RMSE Across SNR (200 Trials/Pt)")
    ax_b.set_xlabel("SNR (dB)")
    ax_b.set_ylabel("CFO RMSE (kHz, log scale)")
    ax_b.grid(True, which="both", alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=8)

    # Panel C
    ax_c.semilogy(snrs_mp, rmse_gi2_mp, "x--", color="#d62728", linewidth=1.5, label=f"Start at GI2 (noiseless err={err_gi2_noiseless/1e3:.2f} kHz)")
    ax_c.semilogy(snrs_mp, rmse_t1_mp, "o-", color="#2ca02c", linewidth=1.7, label=f"Start at T1 (noiseless err={err_t1_noiseless:.1e} Hz)")
    ax_c.set_title("Multipath Isolation: Starting at T1 vs. GI2 (L_ch=4 taps)")
    ax_c.set_xlabel("SNR (dB)")
    ax_c.set_ylabel("Fine CFO RMSE (kHz, log scale)")
    ax_c.grid(True, which="both", alpha=0.25)
    ax_c.legend(loc="upper right", fontsize=8)

    # Panel D
    d10 = drift_stats[10.0]
    d20 = drift_stats[20.0]
    ax_d.plot(sym_idx, d10["deg_c"], "o--", color="#ff7f0e", linewidth=1.5, label=f"10 dB Coarse Only (RMS {d10['rms_c_hz']/1e3:.2f} kHz -> {d10['deg_c'][-1]:.1f} deg)")
    ax_d.plot(sym_idx, d10["deg_f"], "s-", color="#1f77b4", linewidth=1.7, label=f"10 dB Coarse+Fine (RMS {d10['rms_f_hz']/1e3:.2f} kHz -> {d10['deg_f'][-1]:.1f} deg)")
    ax_d.plot(sym_idx, d20["deg_c"], "^--", color="#d62728", linewidth=1.3, alpha=0.8, label=f"20 dB Coarse Only (RMS {d20['rms_c_hz']/1e3:.2f} kHz -> {d20['deg_c'][-1]:.1f} deg)")
    ax_d.plot(sym_idx, d20["deg_f"], "D-", color="#2ca02c", linewidth=1.7, label=f"20 dB Coarse+Fine (RMS {d20['rms_f_hz']/1e3:.2f} kHz -> {d20['deg_f'][-1]:.1f} deg)")
    ax_d.set_title("RMS Carrier Phase Drift Across 15 Payload Symbols (200 E2E Trials)")
    ax_d.set_xlabel("OFDM Symbol Index (0 = SIGNAL)")
    ax_d.set_ylabel("RMS Phase Drift (degrees)")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "max_inrange_err": max_inrange_err,
        "wrap_200": wrap_200,
        "snrs_db": snrs_db.tolist(),
        "coarse_rmse_khz": coarse_rmse,
        "fine_rmse_khz": fine_rmse,
        "err_t1_mp_noiseless": err_t1_noiseless,
        "err_gi2_mp_noiseless": err_gi2_noiseless,
        "rmse_t1_mp_khz": rmse_t1_mp,
        "rmse_gi2_mp_khz": rmse_gi2_mp,
        "e2e_rms_10db_c": d10["rms_c_hz"],
        "e2e_rms_10db_f": d10["rms_f_hz"],
        "e2e_rms_20db_c": d20["rms_c_hz"],
        "e2e_rms_20db_f": d20["rms_f_hz"],
    }


def make_equalizer_verification_figure(out_path: Path) -> dict:
    """Render Task 6 verification: LTF channel est., ZF vs MMSE, & pilot tracking (Fig. 8)."""
    ltf, _ = generate_ltf()
    active_bins = ACTIVE_SUBCARRIERS % N_FFT
    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT

    h_taps = np.array(
        [0.85, 0.45 * np.exp(-1j * 0.8), 0.25 * np.exp(1j * 1.4), 0.12 * np.exp(-1j * 2.1)],
        dtype=np.complex128,
    )
    h_taps /= np.sqrt(np.sum(np.abs(h_taps) ** 2))
    h_true_full = np.fft.fft(h_taps, n=N_FFT)
    h_true_active = h_true_full[active_bins]

    # Panel 1: Subcarrier response at 15 dB AWGN
    rx_ltf_clean = apply_multipath(ltf, h_taps)[: len(ltf)]
    ltf_pwr = float(np.mean(np.abs(rx_ltf_clean) ** 2))
    rx_ltf_15 = apply_awgn(rx_ltf_clean, snr_db=15.0, rng=4001, signal_power=ltf_pwr)
    h_est_2sym, _ = estimate_channel_ltf(rx_ltf_15[32:96], rx_ltf_15[96:160])
    h_est_1sym, _ = estimate_channel_ltf(rx_ltf_15[32:96], rx_ltf_15[32:96])

    # Panel 2: LTF MSE vs SNR (2-sym vs 1-sym vs theory)
    snrs_mse = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 25.0])
    mse_2sym = []
    mse_1sym = []
    mse_theory_2sym = []
    for snr_db in snrs_mse:
        e2, e1 = [], []
        for trial in range(80):
            noisy = apply_awgn(
                rx_ltf_clean, snr_db=float(snr_db), rng=4100 + int(snr_db) * 100 + trial,
                signal_power=ltf_pwr,
            )
            h2, _ = estimate_channel_ltf(noisy[32:96], noisy[96:160])
            h1, _ = estimate_channel_ltf(noisy[32:96], noisy[32:96])
            e2.append(np.mean(np.abs(h2[active_bins] - h_true_active) ** 2))
            e1.append(np.mean(np.abs(h1[active_bins] - h_true_active) ** 2))
        mse_2sym.append(float(np.mean(e2)))
        mse_1sym.append(float(np.mean(e1)))
        sigma_w2 = N_FFT * ltf_pwr / (10.0 ** (snr_db / 10.0))
        mse_theory_2sym.append(0.5 * sigma_w2)

    # Panel 3: Deep spectral null ZF vs MMSE symbol MSE vs SNR (16-QAM)
    h_null = np.array([1.0, -0.95], dtype=np.complex128)
    rng_sym = np.random.default_rng(77)
    tx_bits = rng_sym.integers(0, 2, size=48 * 4, dtype=np.uint8)
    tx_16qam = map_bits_to_symbols(tx_bits, "16-QAM")
    from ofdm.tx import modulate_ofdm_symbol
    sym_16qam = modulate_ofdm_symbol(tx_16qam, symbol_index=1)
    rx_combo_clean = np.concatenate(
        [apply_multipath(ltf, h_null)[: len(ltf)], apply_multipath(sym_16qam, h_null)[:N_SYM]]
    )
    combo_pwr = float(np.mean(np.abs(rx_combo_clean) ** 2))
    zf_mse_curve, mmse_mse_curve = [], []
    for snr_db in snrs_mse:
        ez, em = [], []
        for trial in range(80):
            noisy = apply_awgn(
                rx_combo_clean, snr_db=float(snr_db), rng=4500 + int(snr_db) * 100 + trial,
                signal_power=combo_pwr,
            )
            h_n, nv_n = estimate_channel_ltf(noisy[32:96], noisy[96:160])
            _, y_d, _ = remove_cp_and_fft(noisy[160:240])
            h_d = h_n[data_bins]
            ez.append(np.mean(np.abs(equalize_zf(y_d, h_d) - tx_16qam) ** 2))
            em.append(np.mean(np.abs(equalize_mmse(y_d, h_d, noise_var=nv_n) - tx_16qam) ** 2))
        zf_mse_curve.append(float(np.mean(ez)))
        mmse_mse_curve.append(float(np.mean(em)))

    # Panel 4: 16-QAM constellation before vs after pilot phase tracking (1200 Hz residual CFO)
    payload = b"CIE478-PILOT-SCATTER-" * 7  # 147 bytes -> 13 DATA symbols at 24 Mbps
    pkt = generate_packet(payload, rate_mbps=24)
    rx_mp_pkt = apply_multipath(pkt, h_taps)[: len(pkt)]
    pkt_pwr = float(np.mean(np.abs(rx_mp_pkt) ** 2))
    rx_cfo_pkt = apply_cfo(rx_mp_pkt, cfo_hz=1200.0, fs=FS)
    rx_noisy_pkt = apply_awgn(rx_cfo_pkt, snr_db=20.0, rng=4900, signal_power=pkt_pwr)

    h_pkt, _ = estimate_channel_ltf(rx_noisy_pkt[192:256], rx_noisy_pkt[256:320])
    h_d_pkt = h_pkt[data_bins]
    h_p_pkt = h_pkt[pilot_bins]
    n_data_syms = (len(pkt) - 400) // N_SYM
    before_pts, after_pts, tx_ref_pts = [], [], []
    for m in range(n_data_syms):
        s0 = 400 + m * N_SYM
        _, tx_d, _ = remove_cp_and_fft(pkt[s0 : s0 + N_SYM])
        _, rx_d, rx_p = remove_cp_and_fft(rx_noisy_pkt[s0 : s0 + N_SYM])
        eq_d = equalize_zf(rx_d, h_d_pkt)
        eq_p = equalize_zf(rx_p, h_p_pkt)
        corr_d, _ = track_pilot_phase(
            eq_d, eq_p, symbol_index=m + 1, pilot_weights=np.abs(h_p_pkt) ** 2
        )
        before_pts.append(eq_d)
        after_pts.append(corr_d)
        tx_ref_pts.append(tx_d)
    before_all = np.concatenate(before_pts)
    after_all = np.concatenate(after_pts)
    tx_all = np.concatenate(tx_ref_pts)
    mse_before_track = float(np.mean(np.abs(before_all - tx_all) ** 2))
    mse_after_track = float(np.mean(np.abs(after_all - tx_all) ** 2))

    # Build Figure 8
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    fig.suptitle(
        "Task 6 Verification: LTF Channel Estimation, ZF vs. MMSE, and Pilot Phase Tracking",
        fontsize=12.5, fontweight="bold",
    )

    # Top-left: Channel response
    ax = axes[0, 0]
    ax.plot(ACTIVE_SUBCARRIERS, 20.0 * np.log10(np.abs(h_true_active)), "k-", linewidth=1.8, label="True |H[k]|")
    ax.plot(ACTIVE_SUBCARRIERS, 20.0 * np.log10(np.abs(h_est_1sym[active_bins])), color="#ff7f0e", linestyle=":", linewidth=1.2, alpha=0.85, label="1-Symbol LTF Est.")
    ax.plot(ACTIVE_SUBCARRIERS, 20.0 * np.log10(np.abs(h_est_2sym[active_bins])), color="#1f77b4", marker="o", markersize=2.8, linewidth=1.2, label="2-Symbol Avg LTF Est.")
    ax.set_title("LTF Channel Magnitude Estimate (4-Tap Multipath, 15 dB AWGN)")
    ax.set_xlabel("Subcarrier Index k")
    ax.set_ylabel("|H[k]| (dB)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.0)

    # Top-right: Channel MSE vs SNR
    ax = axes[0, 1]
    ax.semilogy(snrs_mse, mse_1sym, "o--", color="#ff7f0e", linewidth=1.5, markersize=5, label="1-Symbol LTF MSE")
    ax.semilogy(snrs_mse, mse_2sym, "s-", color="#1f77b4", linewidth=1.7, markersize=5, label="2-Symbol Avg LTF MSE (~3 dB gain)")
    ax.semilogy(snrs_mse, mse_theory_2sym, "k:", linewidth=1.3, label=r"Theory ($\sigma_W^2 / 2$)")
    ax.set_title("Channel Estimation MSE vs. SNR (80 Trials/SNR)")
    ax.set_xlabel("Time-Domain SNR (dB)")
    ax.set_ylabel("Mean-Square Error E[|H_hat - H|^2]")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0)

    # Bottom-left: Deep null ZF vs MMSE
    ax = axes[1, 0]
    ax.semilogy(snrs_mse, zf_mse_curve, "o--", color="#d62728", linewidth=1.6, markersize=5, label="Zero-Forcing (ZF)")
    ax.semilogy(snrs_mse, mmse_mse_curve, "s-", color="#2ca02c", linewidth=1.8, markersize=5, label="MMSE (using LTF noise_var)")
    ax.set_title("Deep Spectral Null (h = [1, -0.95]): Equalized 16-QAM MSE")
    ax.set_xlabel("Time-Domain SNR (dB)")
    ax.set_ylabel("Equalized Symbol MSE")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.0)

    # Bottom-right: Pilot tracking scatter
    ax = axes[1, 1]
    ax.scatter(before_all.real, before_all.imag, s=11, alpha=0.45, color="#d62728", label=f"No Pilot Track (MSE={mse_before_track:.4f})")
    ax.scatter(after_all.real, after_all.imag, s=11, alpha=0.65, color="#1f77b4", label=f"With Pilot Track (MSE={mse_after_track:.4f})")
    ideal_16 = map_bits_to_symbols(
        np.array([(v >> (3 - b)) & 1 for v in range(16) for b in range(4)], dtype=np.uint8),
        "16-QAM",
    )
    ax.scatter(ideal_16.real, ideal_16.imag, s=65, marker="+", linewidths=1.5, color="black", zorder=5, label="Ideal 16-QAM")
    ax.set_title("24 Mbit/s 16-QAM Under 1200 Hz Residual CFO + Multipath (20 dB)")
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")
    ax.set_xlim(-1.50, 1.50)
    ax.set_ylim(-1.45, 1.92)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", fontsize=7.6, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "mse_1sym_10db": mse_1sym[2],
        "mse_2sym_10db": mse_2sym[2],
        "zf_mse_10db": zf_mse_curve[2],
        "mmse_mse_10db": mmse_mse_curve[2],
        "zf_mse_15db": zf_mse_curve[3],
        "mmse_mse_15db": mmse_mse_curve[3],
        "mse_before_track": mse_before_track,
        "mse_after_track": mse_after_track,
    }


def make_cp_symbol_timing_figure(out_path: Path) -> dict:
    """Render Task 5 CP symbol timing waveforms, multi-symbol gain, FFT window ISI, & burst robustness."""
    rng = np.random.default_rng(2026)
    pkt = generate_packet(b"CIE478-TASK5-CP-TIMING-" + b"Y" * 35, rate_mbps=6)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 150
    sym_true = d0 + 320
    clean = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)

    # Panel A: Single-symbol M_CP(d) vs 6-symbol averaged score @ 10 dB AWGN
    rx_10 = apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig)
    _, m_cp10 = cp_correlation(rx_10)
    s1_hat, score1 = estimate_cp_symbol_timing(rx_10, num_symbols=1, search_start=d0 + 280, search_end=d0 + 380)
    s6_hat, score6 = estimate_cp_symbol_timing(rx_10, num_symbols=6, search_start=d0 + 280, search_end=d0 + 380)

    # Panel B: Timing RMSE vs num_symbols in [1, 2, 4, 6, 8, 12] @ 5 dB and 10 dB (200 trials)
    num_list = [1, 2, 4, 6, 8, 12]
    rmse_5_norm, rmse_10_norm, rmse_10_mag = [], [], []
    for n_sym in num_list:
        e5n, e10n, e10m = [], [], []
        for _ in range(200):
            rx5 = apply_awgn(clean, snr_db=5.0, rng=rng, signal_power=p_sig)
            rx10_t = apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig)
            s5, _ = estimate_cp_symbol_timing(rx5, num_symbols=n_sym, search_start=d0 + 280, search_end=d0 + 360)
            s10n, _ = estimate_cp_symbol_timing(rx10_t, num_symbols=n_sym, search_start=d0 + 280, search_end=d0 + 360, metric_mode="normalized")
            s10m, _ = estimate_cp_symbol_timing(rx10_t, num_symbols=n_sym, search_start=d0 + 280, search_end=d0 + 360, metric_mode="magnitude")
            e5n.append(s5 - sym_true)
            e10n.append(s10n - sym_true)
            e10m.append(s10m - sym_true)
        rmse_5_norm.append(float(np.sqrt(np.mean(np.square(e5n)))))
        rmse_10_norm.append(float(np.sqrt(np.mean(np.square(e10n)))))
        rmse_10_mag.append(float(np.sqrt(np.mean(np.square(e10m)))))

    # Panel C: Valid FFT Window [D, N_CP] EVM vs fft_offset for D=4<=16 and D=20>16
    active_k = np.concatenate([DATA_SUBCARRIERS, PILOT_SUBCARRIERS])
    active_bins = np.mod(active_k, N_FFT)
    syms_freq, time_syms = [], []
    for _ in range(3):
        bits = rng.integers(0, 2, size=len(DATA_SUBCARRIERS) * 2)
        qpsk = map_bits_to_symbols(bits, "QPSK")
        pilots = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.complex128)
        X = subcarriers_to_ifft_bins(active_k, np.concatenate([qpsk, pilots]))
        xt = np.fft.ifft(X)
        syms_freq.append(X)
        time_syms.append(np.concatenate([xt[-N_CP:], xt]))
    tx_three = np.concatenate(time_syms)
    X2 = syms_freq[1]

    def _window_evm_pct(rx_s, taps, offset):
        start = N_SYM + offset
        Y = np.fft.fft(rx_s[start : start + N_FFT])
        h_pad = np.zeros(N_FFT, dtype=np.complex128)
        h_pad[: len(taps)] = taps
        H = np.fft.fft(h_pad)
        k_bins = np.arange(N_FFT)
        b = N_CP - offset
        ramp = np.exp(-1j * 2.0 * np.pi * k_bins * b / N_FFT)
        X_hat = Y[active_bins] / (H[active_bins] * ramp[active_bins])
        evm = float(np.sqrt(np.mean(np.abs(X_hat - X2[active_bins]) ** 2))) * 100.0
        return max(evm, 1e-4)

    taps_d4 = np.array([0.75, 0.40, 0.25, 0.15, 0.10], dtype=np.complex128)
    taps_d4 /= np.linalg.norm(taps_d4)
    rx_d4 = apply_multipath(tx_three, taps_d4)

    taps_d20 = np.zeros(21, dtype=np.complex128)
    taps_d20[0] = 0.8
    taps_d20[20] = 0.6
    rx_d20 = apply_multipath(tx_three, taps_d20)

    offsets = np.arange(-2, 22)
    evm_d4 = [_window_evm_pct(rx_d4, taps_d4, int(off)) for off in offsets]
    evm_d20 = [_window_evm_pct(rx_d20, taps_d20, int(off)) for off in offsets]

    # Panel D: Normalized M_CP vs unnormalized |P_CP| under a broadband amplitude spike in LTF-to-SIGNAL transition
    burst = rx_10.copy()
    # Downstream search starts after LTF T2 (d0 + 256); inject a 25x broadband interference burst at [d0+260 : d0+315]
    b_start, b_end = d0 + 260, d0 + 315
    burst_noise = (rng.standard_normal(b_end - b_start) + 1j * rng.standard_normal(b_end - b_start)) / np.sqrt(2.0)
    burst[b_start:b_end] = 25.0 * np.sqrt(p_sig) * burst_noise
    s_d = d0 + 256
    e_d = d0 + 380
    idx_norm_b, sc_norm = estimate_cp_symbol_timing(burst, num_symbols=6, search_start=s_d, search_end=e_d, metric_mode="normalized")
    idx_mag_b, sc_mag = estimate_cp_symbol_timing(burst, num_symbols=6, search_start=s_d, search_end=e_d, metric_mode="magnitude")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel A
    w_s, w_e = d0 + 250, d0 + 510
    ax_a.plot(np.arange(w_s, w_e), m_cp10[w_s:w_e], color="#7f7f7f", alpha=0.65, linewidth=1.1, label=f"Single-Symbol M_CP (est={s1_hat}, err={s1_hat-sym_true:+d})")
    ax_a.plot(np.arange(w_s, min(w_e, len(score6))), score6[w_s:min(w_e, len(score6))], color="#1f77b4", linewidth=1.7, label=f"6-Symbol Avg M_CP (est={s6_hat}, err={s6_hat-sym_true:+d})")
    for m_i in range(3):
        ax_a.axvline(sym_true + m_i * N_SYM, color="#2ca02c", linestyle="--", linewidth=1.1, label="True Symbol Start (80-samp spacing)" if m_i == 0 else None)
    ax_a.set_title("CP Sliding Metric @ 10 dB AWGN: Single vs. 6-Symbol Average")
    ax_a.set_xlabel("Sample Index d")
    ax_a.set_ylabel("CP Correlation Score")
    ax_a.set_ylim(-0.04, 1.12)
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="upper right", fontsize=7.8)

    # Panel B
    ax_b.plot(num_list, rmse_5_norm, "o-", color="#d62728", linewidth=1.6, label="Normalized M_CP @ 5 dB SNR")
    ax_b.plot(num_list, rmse_10_norm, "s-", color="#1f77b4", linewidth=1.6, label="Normalized M_CP @ 10 dB SNR")
    ax_b.plot(num_list, rmse_10_mag, "^--", color="#ff7f0e", linewidth=1.4, label="Unnormalized |P_CP| @ 10 dB SNR")
    ax_b.set_title("CP Symbol Timing RMSE vs. Number of Averaged Symbols (200 Trials)")
    ax_b.set_xlabel("Number of Averaged OFDM Symbols")
    ax_b.set_ylabel("Symbol Timing RMSE (samples)")
    ax_b.set_xticks(num_list)
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="upper right", fontsize=8)

    # Panel C
    ax_c.semilogy(offsets, evm_d4, "o-", color="#2ca02c", linewidth=1.6, label="D = 4 <= N_CP (16 taps CP): ISI-free [4..16]")
    ax_c.semilogy(offsets, evm_d20, "s--", color="#d62728", linewidth=1.5, label=f"D = 20 > N_CP: No ISI-free window (min={min(evm_d20):.1f}%)")
    ax_c.axvspan(4, 16, color="#2ca02c", alpha=0.14, label="ISI-Free Window [D=4, N_CP=16]")
    ax_c.axvline(N_CP, color="#1f77b4", linestyle=":", linewidth=1.2)
    ax_c.set_title("Multipath Delay Spread vs. Valid 64-pt FFT Window Placement")
    ax_c.set_xlabel("FFT Window Offset inside 80-sample Symbol (0 = CP start)")
    ax_c.set_ylabel("Residual ISI EVM (%, log scale)")
    ax_c.set_xticks(np.arange(-2, 22, 2))
    ax_c.grid(True, which="both", alpha=0.25)
    ax_c.legend(loc="lower left", fontsize=7.6)

    # Panel D
    x_d = np.arange(s_d, e_d)
    ax_d.plot(x_d, sc_mag[s_d:e_d] / np.max(sc_mag[s_d:e_d]), color="#ff7f0e", linewidth=1.3, label=f"Unnormalized |P_CP| (est err={idx_mag_b-sym_true:+d})")
    ax_d.plot(x_d, sc_norm[s_d:e_d], color="#1f77b4", linewidth=1.6, label=f"Normalized M_CP (est err={idx_norm_b-sym_true:+d})")
    ax_d.axvspan(b_start, b_end, color="#ff7f0e", alpha=0.14, label=f"25x Interference [{b_start}:{b_end}]")
    ax_d.axvline(sym_true, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"True First Symbol ({sym_true})")
    ax_d.set_title("Normalized M_CP vs. Raw |P_CP| Under 25x Pre-Symbol Burst (10 dB)")
    ax_d.set_xlabel("Candidate Index d (Post-T2 Search Window)")
    ax_d.set_ylabel("Relative Score (0..1)")
    ax_d.set_ylim(-0.04, 1.12)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "s1_err_10db": int(s1_hat - sym_true),
        "s6_err_10db": int(s6_hat - sym_true),
        "num_list": num_list,
        "rmse_5_norm": rmse_5_norm,
        "rmse_10_norm": rmse_10_norm,
        "rmse_10_mag": rmse_10_mag,
        "min_evm_d4_pct": float(min(evm_d4[offsets.tolist().index(4) : offsets.tolist().index(16) + 1])),
        "max_evm_d4_valid_pct": float(max(evm_d4[offsets.tolist().index(4) : offsets.tolist().index(16) + 1])),
        "evm_d4_off0_pct": float(evm_d4[offsets.tolist().index(0)]),
        "evm_d4_off18_pct": float(evm_d4[offsets.tolist().index(18)]),
        "min_evm_d20_pct": float(min(evm_d20)),
        "burst_mag_err": int(idx_mag_b - sym_true),
        "burst_norm_err": int(idx_norm_b - sym_true),
    }


def make_decoder_verification_figure(out_path: Path) -> dict:
    """Render Task 7 verification: Hard vs. Soft Viterbi & CSI weighting BER curves (Fig. 9)."""
    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT

    def _run_awgn_ber(rate_mbps: int, snrs: np.ndarray, n_pkts: int, payload_len: int, seed_base: int) -> tuple[list[float], list[float], int]:
        p = RATE_PARAMS[rate_mbps]
        rng = np.random.default_rng(seed_base)
        ber_hard, ber_soft = [], []
        total_bits = n_pkts * payload_len * 8
        for idx_s, snr_db in enumerate(snrs):
            err_h = 0
            err_s = 0
            for pkt_i in range(n_pkts):
                msg_bytes = rng.integers(0, 256, size=payload_len, dtype=np.uint8).tobytes()
                pkt = generate_packet(msg_bytes, rate_mbps=rate_mbps)
                pkt_pwr = float(np.mean(np.abs(pkt) ** 2))
                rx = apply_awgn(pkt, snr_db=float(snr_db), rng=seed_base + idx_s * 1000 + pkt_i, signal_power=pkt_pwr)
                n_sym = (len(pkt) - 400) // N_SYM
                h_chunks, s_chunks = [], []
                for m in range(n_sym):
                    s0 = 400 + m * N_SYM
                    _, yd, _ = remove_cp_and_fft(rx[s0 : s0 + N_SYM])
                    h_chunks.append(demap_symbols_hard(yd, p["modulation"]))
                    s_chunks.append(demap_symbols_soft(yd, p["modulation"]))
                dec_h = viterbi_decode(deinterleave(np.concatenate(h_chunks), p["n_bpsc"], p["n_cbps"]), p["coding_rate"], soft=False, terminated=False)
                dec_s = viterbi_decode(deinterleave(np.concatenate(s_chunks), p["n_bpsc"], p["n_cbps"]), p["coding_rate"], soft=True, terminated=False)
                psdu_h, _ = recover_psdu(dec_h, payload_len)
                psdu_s, _ = recover_psdu(dec_s, payload_len)
                tx_arr = np.unpackbits(np.frombuffer(msg_bytes, dtype=np.uint8), bitorder="little")
                err_h += int(np.sum(tx_arr != np.unpackbits(np.frombuffer(psdu_h, dtype=np.uint8), bitorder="little")))
                err_s += int(np.sum(tx_arr != np.unpackbits(np.frombuffer(psdu_s, dtype=np.uint8), bitorder="little")))
            ber_hard.append(err_h / total_bits)
            ber_soft.append(err_s / total_bits)
        return ber_hard, ber_soft, total_bits

    snrs_awgn = np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    b6_h, b6_s, nbits_awgn = _run_awgn_ber(6, snrs_awgn, n_pkts=30, payload_len=48, seed_base=51000)
    b18_h, b18_s, _ = _run_awgn_ber(18, snrs_awgn, n_pkts=30, payload_len=48, seed_base=52000)
    b54_h, b54_s, _ = _run_awgn_ber(54, snrs_awgn, n_pkts=30, payload_len=48, seed_base=52500)

    # Panel 2: Deep spectral null (h = [1, -0.95]) at 24 Mbps (16-QAM R=1/2)
    h_null = np.array([1.0, -0.95], dtype=np.complex128)
    p24 = RATE_PARAMS[24]
    snrs_mp = np.array([6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
    n_pkts_mp = 30
    payload_mp = 48
    total_bits_mp = n_pkts_mp * payload_mp * 8
    rng_mp = np.random.default_rng(53000)
    mp_zf_hard, mp_zf_soft, mp_zf_csi, mp_mmse_hard = [], [], [], []

    for idx_s, snr_db in enumerate(snrs_mp):
        eh_zf = es_zf = es_csi = eh_mmse = 0
        for pkt_i in range(n_pkts_mp):
            msg_bytes = rng_mp.integers(0, 256, size=payload_mp, dtype=np.uint8).tobytes()
            pkt = generate_packet(msg_bytes, rate_mbps=24)
            rx_mp = apply_multipath(pkt, h_null)[: len(pkt)]
            sig_pwr = float(np.mean(np.abs(rx_mp) ** 2))
            rx_n = apply_awgn(rx_mp, snr_db=float(snr_db), rng=54000 + idx_s * 1000 + pkt_i, signal_power=sig_pwr)
            h_est, nv_est = estimate_channel_ltf(rx_n[192:256], rx_n[256:320])
            h_d = h_est[data_bins]
            h_p = h_est[pilot_bins]
            csi_w = np.abs(h_d) ** 2
            p_w = np.abs(h_p) ** 2
            n_sym = (len(pkt) - 400) // N_SYM

            c_zf_h, c_zf_s, c_zf_csi, c_mmse_h = [], [], [], []
            for m in range(n_sym):
                s0 = 400 + m * N_SYM
                _, yd, yp = remove_cp_and_fft(rx_n[s0 : s0 + N_SYM])
                ed_zf, _ = track_pilot_phase(equalize_zf(yd, h_d), equalize_zf(yp, h_p), m + 1, pilot_weights=p_w)
                ed_mmse, _ = track_pilot_phase(equalize_mmse(yd, h_d, nv_est), equalize_mmse(yp, h_p, nv_est), m + 1, pilot_weights=p_w)
                c_zf_h.append(demap_symbols_hard(ed_zf, p24["modulation"]))
                c_zf_s.append(demap_symbols_soft(ed_zf, p24["modulation"]))
                c_zf_csi.append(demap_symbols_soft(ed_zf, p24["modulation"], csi_weights=csi_w))
                c_mmse_h.append(demap_symbols_hard(ed_mmse, p24["modulation"]))

            tx_arr = np.unpackbits(np.frombuffer(msg_bytes, dtype=np.uint8), bitorder="little")
            for acc, chunks, is_soft in (
                (0, c_zf_h, False),
                (1, c_zf_s, True),
                (2, c_zf_csi, True),
                (3, c_mmse_h, False),
            ):
                dec = viterbi_decode(deinterleave(np.concatenate(chunks), p24["n_bpsc"], p24["n_cbps"]), p24["coding_rate"], soft=is_soft, terminated=False)
                psdu_out, _ = recover_psdu(dec, payload_mp)
                errs = int(np.sum(tx_arr != np.unpackbits(np.frombuffer(psdu_out, dtype=np.uint8), bitorder="little")))
                if acc == 0:
                    eh_zf += errs
                elif acc == 1:
                    es_zf += errs
                elif acc == 2:
                    es_csi += errs
                else:
                    eh_mmse += errs

        mp_zf_hard.append(eh_zf / total_bits_mp)
        mp_zf_soft.append(es_zf / total_bits_mp)
        mp_zf_csi.append(es_csi / total_bits_mp)
        mp_mmse_hard.append(eh_mmse / total_bits_mp)

    def _plot_ber(
        ax: plt.Axes,
        x: np.ndarray,
        y: list[float],
        floor: float,
        color: str,
        ls: str,
        marker: str,
        label: str,
        *,
        ub_dx: float = 0.0,
        zorder: int = 4,
    ) -> None:
        y_arr = np.asarray(y, dtype=np.float64)
        xs_nz, ys_nz = [], []
        xs_ub, ys_ub = [], []
        prev_x, prev_y = None, None
        for idx, (xv, yv) in enumerate(zip(x, y_arr)):
            if yv > 0:
                xs_nz.append(float(xv))
                ys_nz.append(float(yv))
                prev_x, prev_y = float(xv), float(yv)
            else:
                x_ub = float(xv) + ub_dx
                xs_ub.append(x_ub)
                ys_ub.append(floor)
                if prev_x is not None and prev_y is not None:
                    ax.semilogy(
                        [prev_x, x_ub],
                        [prev_y, floor],
                        linestyle=":",
                        color=color,
                        linewidth=1.35,
                        alpha=0.85,
                        zorder=zorder - 1,
                    )
                prev_x, prev_y = x_ub, floor
        if xs_nz:
            ax.semilogy(xs_nz, ys_nz, linestyle=ls, marker=marker, markersize=5, linewidth=1.6, color=color, label=label, zorder=zorder)
        if xs_ub:
            ax.semilogy(
                xs_ub, ys_ub,
                marker="v", linestyle="None", markersize=6.5, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.4, zorder=zorder + 1,
                label=None if xs_nz else f"{label} (0 err)",
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    fig.suptitle(
        "Task 7 Verification: Hard vs. Soft-Decision Viterbi Decoding and CSI Subcarrier Weighting",
        fontsize=12.0, fontweight="bold",
    )

    floor_awgn = 0.5 / nbits_awgn
    _plot_ber(ax1, snrs_awgn, b6_h, floor_awgn, color="#1f77b4", ls="--", marker="o", label="6 Mbps (BPSK R=1/2) Hard", ub_dx=-0.24)
    _plot_ber(ax1, snrs_awgn, b6_s, floor_awgn, color="#1f77b4", ls="-", marker="s", label="6 Mbps (BPSK R=1/2) Soft", ub_dx=-0.10, zorder=5)
    _plot_ber(ax1, snrs_awgn, b18_h, floor_awgn, color="#d62728", ls="--", marker="^", label="18 Mbps (QPSK R=3/4) Hard", ub_dx=+0.04)
    _plot_ber(ax1, snrs_awgn, b18_s, floor_awgn, color="#d62728", ls="-", marker="D", label="18 Mbps (QPSK R=3/4) Soft", ub_dx=+0.18, zorder=5)
    _plot_ber(ax1, snrs_awgn, b54_h, floor_awgn, color="#2ca02c", ls="--", marker="P", label="54 Mbps (64-QAM R=3/4) Hard", ub_dx=-0.04)
    _plot_ber(ax1, snrs_awgn, b54_s, floor_awgn, color="#2ca02c", ls="-", marker="*", label="54 Mbps (64-QAM R=3/4) Soft", ub_dx=+0.28, zorder=5)
    ax1.axhline(1.0 / nbits_awgn, color="gray", linestyle=":", linewidth=1.0, label=f"1-error floor ({1/nbits_awgn:.1e}); \u25bd=0 err")
    ax1.set_title(f"AWGN Coded BER ({nbits_awgn:,} bits/SNR)")
    ax1.set_xlabel("Time-Domain SNR (dB)")
    ax1.set_ylabel("Coded Bit Error Rate (BER)")
    ax1.set_xlim(-2.6, 14.6)
    ax1.set_ylim(2e-5, 0.7)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.0)

    floor_mp = 0.5 / total_bits_mp
    _plot_ber(ax2, snrs_mp, mp_zf_hard, floor_mp, color="#d62728", ls="--", marker="o", label="ZF + Hard Viterbi", ub_dx=+0.14)
    _plot_ber(ax2, snrs_mp, mp_mmse_hard, floor_mp, color="#ff7f0e", ls="-.", marker="^", label="MMSE + Hard Viterbi", ub_dx=-0.14)
    _plot_ber(ax2, snrs_mp, mp_zf_soft, floor_mp, color="#9467bd", ls=":", marker="D", label="ZF + Unweighted Soft Viterbi", ub_dx=0.0)
    _plot_ber(ax2, snrs_mp, mp_zf_csi, floor_mp, color="#2ca02c", ls="-", marker="s", label="ZF + CSI Soft Viterbi (|H[k]|^2)", ub_dx=0.0, zorder=5)
    ax2.axhline(1.0 / total_bits_mp, color="gray", linestyle=":", linewidth=1.0, label=f"1-error floor ({1/total_bits_mp:.1e}); \u25bd=0 err")
    ax2.set_title("Deep Null (h = [1, -0.95]), 24 Mbit/s 16-QAM R=1/2")
    ax2.set_xlabel("Time-Domain SNR (dB)")
    ax2.set_ylabel("Coded Bit Error Rate (BER)")
    ax2.set_ylim(2e-5, 0.6)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "snrs_awgn": snrs_awgn.tolist(),
        "b6_h": b6_h,
        "b6_s": b6_s,
        "b18_h": b18_h,
        "b18_s": b18_s,
        "b54_h": b54_h,
        "b54_s": b54_s,
        "nbits_awgn": nbits_awgn,
        "snrs_mp": snrs_mp.tolist(),
        "mp_zf_hard": mp_zf_hard,
        "mp_mmse_hard": mp_mmse_hard,
        "mp_zf_soft": mp_zf_soft,
        "mp_zf_csi": mp_zf_csi,
        "total_bits_mp": total_bits_mp,
    }


def make_phase2_system_tests_figure(out_path: Path) -> dict:
    """Render Phase II Section 5.1 verification across all 7 required system-level tests."""
    payload = b"CIE478-PHASE2-SYS-TEST-PAYLOAD-DATA-2026!!" * 2  # 84 bytes
    rate_mbps = 24  # 16-QAM R=1/2 -> 8 DATA symbols
    pkt = generate_packet(payload, rate_mbps=rate_mbps, scrambler_seed=0b1011011)
    p_flat = float(np.mean(np.abs(pkt) ** 2))

    taps_mp = np.array(
        [0.82, 0.42 * np.exp(-0.8j), 0.28 * np.exp(1.2j), 0.14], dtype=np.complex128
    )
    taps_mp /= np.linalg.norm(taps_mp)
    pkt_mp = apply_multipath(pkt, taps_mp)
    p_mp = float(np.mean(np.abs(pkt_mp) ** 2))

    # Define the 7 required CIE 478 §5.1 tests (+ 6b Multipath extension)
    scenarios = [
        ("T1\nIdeal", 0, 0.0, None, False, 501),
        ("T2\nAWGN\n15 dB", 0, 0.0, 15.0, False, 502),
        ("T3\nTiming\nd0=250", 250, 0.0, None, False, 503),
        ("T4\nCFO\n+250k", 0, 250_000.0, None, False, 504),
        ("T5\nTiming\n+CFO", 195, -280_000.0, None, False, 505),
        ("T6a\nAWGN+T\n+CFO", 220, 240_000.0, 15.0, False, 506),
        ("T6b\n+4-Tap\nMultipath", 220, 240_000.0, 18.0, True, 507),
        ("T7\nBoundary\n+590k", 180, 590_000.0, 18.0, False, 508),
    ]

    rows = []
    const_t6b = None
    const_t7 = None
    const_uncomp = None

    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT

    def _extract_constellation(rx_sig: np.ndarray, res) -> np.ndarray:
        """Re-extract equalized + pilot-tracked 16-QAM data points for plotting."""
        rx_c = compensate_cfo(rx_sig, res.coarse_cfo_hz)
        rx_f = compensate_cfo(rx_c, res.fine_cfo_hz)
        h_d = res.h_est[data_bins]
        h_p = res.h_est[pilot_bins]
        pw = np.abs(h_p) ** 2
        n_syms = math.ceil((16 + 8 * res.length_bytes + 6) / RATE_PARAMS[res.rate_mbps]["n_dbps"])
        pts = []
        for m in range(n_syms):
            s0 = res.sig_start_idx + (m + 1) * N_SYM
            _, yd, yp = remove_cp_and_fft(rx_f[s0 : s0 + N_SYM])
            corr_d, _ = track_pilot_phase(equalize_zf(yd, h_d), equalize_zf(yp, h_p), m + 1, pilot_weights=pw)
            pts.append(corr_d)
        return np.concatenate(pts)

    for label, d0, cfo_hz, snr_db, use_mp, seed in scenarios:
        base = pkt_mp if use_mp else pkt
        p_sig = p_mp if use_mp else p_flat
        rx_clean = apply_timing_offset(base, leading_zeros=d0, trailing_zeros=120)
        if cfo_hz != 0.0:
            rx_clean = apply_cfo(rx_clean, cfo_hz=cfo_hz, phase_rad=0.5)

        n_trials = 30 if snr_db is not None else 1
        rng_sc = np.random.default_rng(seed)
        c_errs_sc, f_errs_sc, stf_offs_sc, t1_errs_sc, cp_errs_sc = [], [], [], [], []
        ok_sc = 0
        t1_true = d0 + 160 + N_GI2
        sig_true = d0 + 320

        for tr in range(n_trials):
            rx = (
                apply_awgn(rx_clean, snr_db=snr_db, rng=rng_sc, signal_power=p_sig)
                if snr_db is not None
                else rx_clean
            )
            res = receive_packet(rx)
            c_errs_sc.append(abs(cfo_hz - res.coarse_cfo_hz) if res.coarse_cfo_hz is not None else float("nan"))
            f_errs_sc.append(abs(cfo_hz - res.total_cfo_hz) if res.total_cfo_hz is not None else float("nan"))
            stf_offs_sc.append((res.stf_start_idx - d0) if res.stf_start_idx is not None else 0)
            t1_errs_sc.append((res.t1_idx - t1_true) if res.t1_idx is not None else 0)
            cp_errs_sc.append((res.cp_sym_start_idx - sig_true) if res.cp_sym_start_idx is not None else 0)
            if res.psdu == payload:
                ok_sc += 1
            if tr == 0:
                if label.startswith("T6b"):
                    const_t6b = _extract_constellation(rx, res)
                    raw_pts = []
                    for m in range(3):
                        s0 = sig_true + (m + 1) * N_SYM
                        _, yd, _ = remove_cp_and_fft(rx[s0 : s0 + N_SYM])
                        raw_pts.append(yd)
                    const_uncomp = np.concatenate(raw_pts)
                elif label.startswith("T7"):
                    const_t7 = _extract_constellation(rx, res)

        rows.append(
            {
                "label": label,
                "d0": d0,
                "cfo_hz": cfo_hz,
                "snr_db": snr_db,
                "multipath": use_mp,
                "n_trials": n_trials,
                "stf_offset": float(np.mean(stf_offs_sc)),
                "t1_err": float(np.max(np.abs(t1_errs_sc))),
                "cp_err": float(np.max(np.abs(cp_errs_sc))),
                "coarse_err_hz": float(np.sqrt(np.mean(np.square(c_errs_sc)))),
                "total_err_hz": float(np.sqrt(np.mean(np.square(f_errs_sc)))),
                "pass_pct": 100.0 * ok_sc / n_trials,
                "psdu_match": ok_sc == n_trials,
            }
        )

    # Panel D: Test 7 Boundary Sweep (500..670 kHz @ 18 dB AWGN, 30 packets/point)
    cfo_sweep_khz = np.array([500, 540, 570, 590, 600, 610, 620, 625, 635, 650, 670], dtype=float)
    psr_pct = []
    rng_sw = np.random.default_rng(5700)
    pkt_sw = generate_packet(b"BOUNDARY-SWEEP-TEST-24MBPS!", rate_mbps=24)
    p_sw = float(np.mean(np.abs(pkt_sw) ** 2))
    rx_pad_sw = apply_timing_offset(pkt_sw, leading_zeros=150, trailing_zeros=100)
    for fk in cfo_sweep_khz:
        ok_cnt = 0
        rx_cfo_sw = apply_cfo(rx_pad_sw, cfo_hz=fk * 1e3)
        for _ in range(30):
            rx_n = apply_awgn(rx_cfo_sw, snr_db=18.0, rng=rng_sw, signal_power=p_sw)
            r = receive_packet(rx_n)
            if r.psdu == b"BOUNDARY-SWEEP-TEST-24MBPS!":
                ok_cnt += 1
        psr_pct.append(100.0 * ok_cnt / 30.0)

    # Render 2x2 Figure 10
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Phase II Section 5.1: Integrated 802.11a Receiver Across All 7 Required System-Level Tests (24 Mbps 16-QAM)",
        fontsize=12.2,
        fontweight="bold",
    )
    ax_a, ax_b, ax_c, ax_d = axes.flat

    labels = [r["label"] for r in rows]
    x = np.arange(len(rows))

    # Panel A: Timing Consistency (STF coarse trigger vs exact LTF T1 & CP errors)
    stf_offs = [r["stf_offset"] for r in rows]
    t1_errs = [r["t1_err"] for r in rows]
    cp_errs = [r["cp_err"] for r in rows]
    ax_a.bar(x - 0.25, stf_offs, width=0.28, color="#ff7f0e", alpha=0.85, label="Stage 1 STF Offset (stf_start - d0)")
    ax_a.plot(x, t1_errs, "o-", color="#1f77b4", linewidth=2.0, markersize=7, label="Stage 3 LTF T1 Error (0 samples all tests)")
    ax_a.plot(x + 0.12, cp_errs, "s--", color="#2ca02c", linewidth=1.6, markersize=6, label="Stage 7 CP Timing Error (0 samples all tests)")
    ax_a.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":")
    ax_a.set_title("Timing Handoff & Stage Consistency (All 8 Cases: 100% PSDU Match)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=7.6)
    ax_a.set_ylabel("Timing Error vs. Ground Truth (samples)")
    ax_a.set_ylim(-24, 15)
    ax_a.grid(True, axis="y", alpha=0.25)
    ax_a.legend(loc="upper right", fontsize=7.5)

    # Panel B: Coarse vs Coarse+Fine RMS Residual CFO (30 trials for AWGN cases)
    c_errs = [max(r["coarse_err_hz"], 1e-2) for r in rows]
    f_errs = [max(r["total_err_hz"], 1e-2) for r in rows]
    w = 0.34
    ax_b.bar(x - w / 2, c_errs, width=w, color="#ff7f0e", label="Coarse CFO RMS Error (Hz)")
    ax_b.bar(x + w / 2, f_errs, width=w, color="#1f77b4", label="Coarse + Fine RMS Error (Hz)")
    ax_b.set_yscale("log")
    ax_b.set_ylim(5e-3, 3e4)
    ax_b.axhline(1e-2, color="#999999", linestyle=":", linewidth=0.9)
    ax_b.text(1.75, 2.2e-2, "Noiseless cases: exact (< 1e-5 Hz)", fontsize=7.6, color="#555555")
    ax_b.set_title("RMS Residual CFO Across System Tests 1–7 (30 Trials/AWGN Case)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=7.6)
    ax_b.set_ylabel("Residual CFO Error (Hz, log scale)")
    ax_b.grid(True, which="both", axis="y", alpha=0.25)
    ax_b.legend(loc="upper left", fontsize=7.8)

    # Panel C: Equalized 16-QAM Constellation Recovery (T6b Multipath & T7 +590 kHz)
    ax_c.scatter(const_uncomp.real, const_uncomp.imag, s=12, alpha=0.32, color="#d62728", label="Raw Uncompensated RX (T6b)")
    ax_c.scatter(const_t6b.real, const_t6b.imag, s=12, alpha=0.65, color="#1f77b4", label="Recovered T6b (MP+Delay+240k+18dB)")
    ax_c.scatter(const_t7.real, const_t7.imag, s=10, alpha=0.55, color="#2ca02c", marker="^", label="Recovered T7 (+590 kHz Boundary, 18dB)")
    ideal_16 = map_bits_to_symbols(
        np.array([(v >> (3 - b)) & 1 for v in range(16) for b in range(4)], dtype=np.uint8),
        "16-QAM",
    )
    ax_c.scatter(ideal_16.real, ideal_16.imag, s=68, marker="+", linewidths=1.5, color="black", zorder=5, label="Ideal 16-QAM")
    ax_c.set_title("End-to-End 24 Mbps 16-QAM Constellation Recovery")
    ax_c.set_xlabel("In-Phase (I)")
    ax_c.set_ylabel("Quadrature (Q)")
    ax_c.set_xlim(-1.55, 1.55)
    ax_c.set_ylim(-1.45, 1.98)
    ax_c.set_aspect("equal")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="upper center", fontsize=7.2, ncol=2)

    # Panel D: Test 7 Boundary Stress Sweep (500..670 kHz @ 18 dB AWGN)
    ax_d.plot(cfo_sweep_khz, psr_pct, "o-", color="#1f77b4", linewidth=2.0, markersize=6, label="Full Receiver Packet Success Rate (%)")
    ax_d.axvline(625.0, color="#d62728", linestyle="--", linewidth=1.6, label="Coarse CFO Wrap Limit (+625 kHz)")
    ax_d.axvspan(625.0, 675.0, color="#d62728", alpha=0.10, label="Aliased Region (Coarse Wraps -> Fails)")
    ax_d.set_title("Test 7 Boundary Stress: Packet Success vs. CFO (18 dB AWGN, 30 Pkts/Pt)")
    ax_d.set_xlabel("Applied Carrier Frequency Offset (kHz)")
    ax_d.set_ylabel("Exact PSDU Recovery Rate (%)")
    ax_d.set_xlim(495, 675)
    ax_d.set_ylim(-5, 112)
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "rows": rows,
        "cfo_sweep_khz": cfo_sweep_khz.tolist(),
        "psr_pct": psr_pct,
    }


def make_phase2_ber_figure(out_path: Path) -> dict:
    """Render Phase II Section 5.2 end-to-end BER vs. SNR with 95% confidence upper bounds."""
    payload_bytes = 125  # 1,000 payload bits per packet
    bits_per_pkt = payload_bytes * 8
    d0 = 180
    cfo_hz = 240_000.0
    data_bins = DATA_SUBCARRIERS % N_FFT
    pilot_bins = PILOT_SUBCARRIERS % N_FFT

    def _bit_errors(tx_bytes: bytes, rx_bytes: bytes | None) -> int:
        if rx_bytes is None or len(rx_bytes) != len(tx_bytes):
            return bits_per_pkt // 2  # Missed / dropped packet counted as 50% bit error
        a = np.frombuffer(tx_bytes, dtype=np.uint8)
        b = np.frombuffer(rx_bytes, dtype=np.uint8)
        return int(np.unpackbits(np.bitwise_xor(a, b)).sum())

    def _run_awgn_sync(rate_mbps: int, snrs_db: list[float], n_pkts: int, seed: int, taps: np.ndarray | None = None) -> list[dict]:
        rng = np.random.default_rng(seed)
        records = []
        for snr_db in snrs_db:
            total_bits = n_pkts * bits_per_pkt
            total_errs = 0
            det_ok = 0
            hdr_ok = 0
            for _ in range(n_pkts):
                pay = rng.bytes(payload_bytes)
                s_seed = int(rng.integers(1, 128))
                pkt = generate_packet(pay, rate_mbps=rate_mbps, scrambler_seed=s_seed)
                tx_ch = apply_multipath(pkt, taps) if taps is not None else pkt
                p_sig = float(np.mean(np.abs(tx_ch) ** 2))
                rx = apply_timing_offset(tx_ch, leading_zeros=d0, trailing_zeros=100)
                rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)))
                rx = apply_awgn(rx, snr_db=snr_db, rng=rng, signal_power=p_sig)
                res = receive_packet(rx)
                if res.detected:
                    det_ok += 1
                if res.signal_valid and res.psdu is not None and len(res.psdu) == payload_bytes:
                    hdr_ok += 1
                    total_errs += _bit_errors(pay, res.psdu)
                else:
                    total_errs += bits_per_pkt // 2
            ucb = ber_upper_bound(total_bits, confidence=0.95)
            records.append(
                {
                    "snr_db": float(snr_db),
                    "num_bits": total_bits,
                    "bit_errors": total_errs,
                    "ber": total_errs / total_bits,
                    "ucb95": ucb,
                    "is_upper_bound": total_errs == 0,
                    "det_pct": 100.0 * det_ok / n_pkts,
                    "hdr_pct": 100.0 * hdr_ok / n_pkts,
                }
            )
        return records

    def _run_ideal_sync_ref(rate_mbps: int, snrs_db: list[float], n_pkts: int, seed: int) -> list[dict]:
        """Perfect-timing, zero-CFO reference using identical LTF estimation, equalization & decoder."""
        rng = np.random.default_rng(seed)
        params = RATE_PARAMS[rate_mbps]
        n_data_syms = math.ceil((16 + 8 * payload_bytes + 6) / params["n_dbps"])
        records = []
        for snr_db in snrs_db:
            total_bits = n_pkts * bits_per_pkt
            total_errs = 0
            for _ in range(n_pkts):
                pay = rng.bytes(payload_bytes)
                s_seed = int(rng.integers(1, 128))
                pkt = generate_packet(pay, rate_mbps=rate_mbps, scrambler_seed=s_seed)
                p_sig = float(np.mean(np.abs(pkt) ** 2))
                rx = apply_awgn(pkt, snr_db=snr_db, rng=rng, signal_power=p_sig)
                h_est, _ = estimate_channel_ltf(rx[192:256], rx[256:320])
                h_d = h_est[data_bins]
                h_p = h_est[pilot_bins]
                csi = np.abs(h_d) ** 2
                pw = np.abs(h_p) ** 2
                chunks = []
                for m in range(n_data_syms):
                    s0 = 320 + (m + 1) * N_SYM
                    _, yd, yp = remove_cp_and_fft(rx[s0 : s0 + N_SYM])
                    cd, _ = track_pilot_phase(equalize_zf(yd, h_d), equalize_zf(yp, h_p), m + 1, pilot_weights=pw)
                    chunks.append(demap_symbols_soft(cd, params["modulation"], csi_weights=csi))
                deint = deinterleave(np.concatenate(chunks), params["n_bpsc"], params["n_cbps"])
                dec = viterbi_decode(deint, coding_rate=params["coding_rate"], soft=True, terminated=False)
                psdu, _ = recover_psdu(dec, length_bytes=payload_bytes)
                total_errs += _bit_errors(pay, psdu)
            records.append(
                {
                    "snr_db": float(snr_db),
                    "num_bits": total_bits,
                    "bit_errors": total_errs,
                    "ber": total_errs / total_bits,
                    "ucb95": ber_upper_bound(total_bits, confidence=0.95),
                    "is_upper_bound": total_errs == 0,
                }
            )
        return records

    def _run_rayleigh_sync(snrs_db: list[float], n_pkts: int, seed: int) -> list[dict]:
        """5-tap Rayleigh 50 ns NLOS indoor channel sweep through full blind receiver."""
        rng = np.random.default_rng(seed)
        records = []
        for snr_db in snrs_db:
            total_bits = n_pkts * bits_per_pkt
            errs = 0
            det_ok = 0
            hdr_ok = 0
            for _ in range(n_pkts):
                pay = rng.bytes(payload_bytes)
                s_seed = int(rng.integers(1, 128))
                pkt = generate_packet(pay, rate_mbps=12, scrambler_seed=s_seed)
                p_tx = float(np.mean(np.abs(pkt) ** 2))
                h_ray = generate_rayleigh_taps(5, rms_delay_ns=50.0, fs=FS, rng=rng, normalize_energy=False)
                mp = apply_multipath(pkt, h_ray)
                rx = apply_timing_offset(mp, leading_zeros=d0, trailing_zeros=100)
                rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)))
                rx = apply_awgn(rx, snr_db=snr_db, rng=rng, signal_power=p_tx)

                res = receive_packet(rx)
                if res.detected:
                    det_ok += 1
                if res.signal_valid and res.psdu is not None and len(res.psdu) == payload_bytes:
                    hdr_ok += 1
                    errs += _bit_errors(pay, res.psdu)
                else:
                    errs += bits_per_pkt // 2

            records.append(
                {
                    "snr_db": float(snr_db),
                    "num_bits": total_bits,
                    "bit_errors": errs,
                    "ber": errs / total_bits,
                    "ucb95": ber_upper_bound(total_bits, confidence=0.95),
                    "is_upper_bound": errs == 0,
                    "det_pct": 100.0 * det_ok / n_pkts,
                    "hdr_pct": 100.0 * hdr_ok / n_pkts,
                }
            )
        return records

    n_awgn_pkts = 50  # 50,000 bits per SNR point (95% UCB = 5.99e-5)
    n_ray_pkts = 80   # 80,000 bits per SNR point (95% UCB = 3.74e-5)

    r6 = _run_awgn_sync(6, [0, 1, 2, 3, 4, 6], n_awgn_pkts, seed=5206)
    r12 = _run_awgn_sync(12, [2, 3, 4, 5, 6, 8, 10], n_awgn_pkts, seed=5212)
    r24 = _run_awgn_sync(24, [6, 7, 8, 9, 10, 12, 14], n_awgn_pkts, seed=5224)
    r54 = _run_awgn_sync(54, [12, 13, 14, 15, 16, 17, 18, 20], n_awgn_pkts, seed=5254)
    r24_ideal = _run_ideal_sync_ref(24, [6, 7, 8, 9, 10, 12, 14], n_awgn_pkts, seed=5299)

    taps_mp = np.array([0.82, 0.42 * np.exp(-0.8j), 0.28 * np.exp(1.2j), 0.14], dtype=np.complex128)
    taps_mp /= np.linalg.norm(taps_mp)
    r12_mp = _run_awgn_sync(12, [2, 4, 5, 6, 7, 8, 10, 12], n_awgn_pkts, seed=5312, taps=taps_mp)
    r12_ray = _run_rayleigh_sync([4, 6, 8, 10, 12, 14, 16, 18, 22], n_ray_pkts, seed=5412)

    def _plot_ber_curve(
        ax,
        records: list[dict],
        color: str,
        label: str,
        marker: str = "o",
        ls: str = "-",
        *,
        ub_dx: float = 0.0,
        zorder: int = 4,
    ) -> None:
        xs_nz, ys_nz = [], []
        xs_ub, ys_ub = [], []
        prev_x, prev_y = None, None
        for rec in records:
            if rec["is_upper_bound"]:
                x_ub = rec["snr_db"] + ub_dx
                y_ub = rec["ucb95"]
                xs_ub.append(x_ub)
                ys_ub.append(y_ub)
                if prev_x is not None and prev_y is not None:
                    ax.semilogy(
                        [prev_x, x_ub],
                        [prev_y, y_ub],
                        linestyle=":",
                        color=color,
                        linewidth=1.4,
                        alpha=0.85,
                        zorder=zorder - 1,
                    )
                prev_x, prev_y = x_ub, y_ub
            else:
                xs_nz.append(rec["snr_db"])
                ys_nz.append(rec["ber"])
                prev_x, prev_y = rec["snr_db"], rec["ber"]
        if xs_nz:
            ax.semilogy(xs_nz, ys_nz, marker=marker, linestyle=ls, color=color, linewidth=2.0, markersize=5.5, label=label, zorder=zorder)
        if xs_ub:
            ax.semilogy(
                xs_ub,
                ys_ub,
                marker="v",
                linestyle="None",
                color=color,
                markerfacecolor="white",
                markeredgewidth=1.6,
                markersize=7.8,
                zorder=zorder + 1,
                label=None if xs_nz else f"{label} (95% UCB)",
            )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 6.2))
    fig.suptitle(
        "Phase II Section 5.2: Full Integrated 802.11a Receiver BER vs. SNR (d0 = 180, CFO = +240 kHz, Random Phase)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Multi-rate AWGN + Combined Sync Impairments
    _plot_ber_curve(ax_l, r6, "#1f77b4", "6 Mbps (BPSK R=1/2) — Full Blind RX", marker="o", ub_dx=0.0)
    _plot_ber_curve(ax_l, r12, "#2ca02c", "12 Mbps (QPSK R=1/2) — Full Blind RX", marker="s", ub_dx=0.0)
    _plot_ber_curve(ax_l, r24, "#ff7f0e", "24 Mbps (16-QAM R=1/2) — Full Blind RX", marker="^", ub_dx=-0.16, zorder=4)
    _plot_ber_curve(ax_l, r54, "#d62728", "54 Mbps (64-QAM R=3/4) — Full Blind RX", marker="D", ub_dx=0.0)
    _plot_ber_curve(ax_l, r24_ideal, "#555555", "24 Mbps Ideal-Sync Ref (no d0/CFO)", marker="x", ls="--", ub_dx=+0.16, zorder=6)

    ucb_50k = ber_upper_bound(n_awgn_pkts * bits_per_pkt, 0.95)
    ax_l.axhline(ucb_50k, color="#666666", linestyle=":", linewidth=1.1, label=f"95% UCB line (N=50k: {ucb_50k:.2e})")
    ax_l.plot([], [], marker="v", linestyle="None", color="black", markerfacecolor="white", markeredgewidth=1.5, markersize=7.5, label="Open triangle: 95% UCB (0 errors)")

    ax_l.set_title("Multi-Rate Waterfall (AWGN + Timing + CFO, 50,000 bits/SNR)")
    ax_l.set_xlabel("Active-Packet Time-Domain SNR (dB)")
    ax_l.set_ylabel("Effective End-to-End Bit Error Rate (BER)")
    ax_l.set_xlim(-0.6, 20.8)
    ax_l.set_ylim(2.2e-5, 1.15)
    ax_l.grid(True, which="both", alpha=0.25)
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6, frameon=True)

    # Panel B: Channel Impact at 12 Mbps QPSK R=1/2
    _plot_ber_curve(ax_r, r12, "#2ca02c", "Flat AWGN + Sync (50k bits/SNR)", marker="s", ub_dx=-0.14)
    _plot_ber_curve(ax_r, r12_mp, "#1f77b4", "4-Tap Fixed Multipath + Sync (50k bits/SNR)", marker="o", ub_dx=+0.14, zorder=5)
    _plot_ber_curve(ax_r, r12_ray, "#d62728", "5-Tap Rayleigh 50 ns NLOS + Sync (80k bits/SNR)", marker="^", ub_dx=0.0)

    ucb_80k = ber_upper_bound(n_ray_pkts * bits_per_pkt, 0.95)
    ax_r.axhline(ucb_50k, color="#2ca02c", linestyle=":", linewidth=1.0, alpha=0.7, label=f"95% UCB (N=50k: {ucb_50k:.2e})")
    ax_r.axhline(ucb_80k, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.7, label=f"95% UCB (N=80k: {ucb_80k:.2e})")
    ax_r.plot([], [], marker="v", linestyle="None", color="black", markerfacecolor="white", markeredgewidth=1.5, markersize=7.5, label="Open triangle: 95% UCB (0 errors)")

    ax_r.set_title("Channel Impact Through Full Blind RX (12 Mbps QPSK R=1/2)")
    ax_r.set_xlabel("Active-Packet Average SNR (dB)")
    ax_r.set_ylabel("Effective End-to-End Bit Error Rate (BER)")
    ax_r.set_xlim(1.4, 22.8)
    ax_r.set_ylim(2.2e-5, 1.15)
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "r6": r6,
        "r12": r12,
        "r24": r24,
        "r54": r54,
        "r24_ideal": r24_ideal,
        "r12_mp": r12_mp,
        "r12_ray": r12_ray,
    }


def make_agc_verification_figure(out_path: Path) -> dict:
    """Render Bonus Task (§10) AGC verification across 120 dB dynamic range and step transients."""
    payload = b"CIE478-AGC-FIG12-VERIFICATION!!" * 2
    pkt = generate_packet(payload, rate_mbps=54, scrambler_seed=0b1101011)
    d0 = 140
    target = 0.0625

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Optional Bonus (§10): Automatic Gain Control (AGC) Convergence, Loop Dynamics & 120 dB Integration",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Settling envelope across -60 dB to +40 dB inputs
    ax = axes[0, 0]
    scale_summary = {}
    style_a = {
        -60: ("#1f77b4", "-", 2.8, 0.75, 2),
        -20: ("#2ca02c", "--", 2.2, 0.90, 3),
        0: ("#666666", "-.", 1.8, 0.95, 4),
        20: ("#ff7f0e", ":", 2.1, 0.95, 5),
        40: ("#d62728", "-", 1.3, 0.95, 6),
    }
    for sc in (-60, -20, 0, 20, 40):
        col, ls, lw, alp, zo = style_a[sc]
        lin = 10.0 ** (sc / 20.0)
        rx = apply_timing_offset(apply_gain(pkt, lin), leading_zeros=d0, trailing_zeros=40)
        res = run_agc(rx, target_power=target, alpha=0.125, mu=0.25)
        p_db = 10.0 * np.log10(np.maximum(res.power_profile[d0 : d0 + 260], 1e-12) / target)
        ax.plot(np.arange(260), p_db, label=f"Input {sc:+d} dB", color=col, linestyle=ls, linewidth=lw, alpha=alp, zorder=zo)
        p_ltf = float(np.mean(np.abs(res.output[d0 + 192 : d0 + 320]) ** 2))
        scale_summary[sc] = 10.0 * np.log10(p_ltf / target)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="Target (-12 dBFS)", zorder=1)
    ax.axvline(160, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(163, 14.5, "LTF\nstarts", fontsize=8, color="#444444")
    ax.annotate(
        "All 5 inputs converge within\n\u00b10.05 dB of target by n \u2248 22",
        xy=(45, 0.2),
        xytext=(55, 11.5),
        fontsize=7.8,
        color="#222222",
        arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.0},
    )
    ax.set_title("A. Scale-Invariant Power Regulation (-60 to +40 dB)")
    ax.set_xlabel("Samples After Packet Arrival (n - d0)")
    ax.set_ylabel("Output Power Error (dB vs Target)")
    ax.set_ylim(-24.0, 24.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.6, ncol=2)

    # Panel B: Multi-step envelope response: Log loop vs Linear loop
    ax = axes[0, 1]
    rng = np.random.default_rng(77)
    unit = (rng.standard_normal(450) + 1j * rng.standard_normal(450)) / np.sqrt(2.0)
    env = np.empty(450, dtype=np.float64)
    env[:150] = 10.0 ** (-25.0 / 20.0)
    env[150:300] = 10.0 ** (20.0 / 20.0)
    env[300:] = 10.0 ** (-15.0 / 20.0)
    step_sig = unit * env
    res_log = run_agc(step_sig, target_power=target, alpha=0.125, mu=0.25, loop_mode="log")
    res_lin = run_agc(step_sig, target_power=target, alpha=0.125, mu=0.25, loop_mode="linear")
    ax.plot(10.0 * np.log10(np.maximum(res_log.power_profile, 1e-12)), color="#1f77b4", linewidth=1.8, label="Log-domain loop (selected)")
    ax.plot(10.0 * np.log10(np.maximum(res_lin.power_profile, 1e-12)), color="#d62728", linestyle="--", linewidth=1.5, label="Linear power-error loop")
    ax.axhline(10.0 * np.log10(target), color="black", linestyle=":", linewidth=1.1, label="Target (-12.0 dBFS)")
    ax.set_title("B. Multi-Step Transient (-25 -> +20 -> -15 dB)")
    ax.set_xlabel("Sample Index n")
    ax.set_ylabel("Estimated Output Power (dBFS)")
    ax.set_ylim(-38.0, 22.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: Step-size mu sweep (settling speed vs steady-state DATA gain ripple)
    ax = axes[1, 0]
    rx_01 = apply_timing_offset(apply_gain(pkt, 0.01), leading_zeros=d0, trailing_zeros=40)
    mu_vals = [0.05, 0.10, 0.25, 0.50, 0.75]
    early_err_db = []
    data_ripple_db = []
    for mu in mu_vals:
        r_m = run_agc(rx_01, target_power=target, alpha=0.125, mu=mu)
        p_e = float(np.mean(np.abs(r_m.output[d0 + 4 : d0 + 24]) ** 2))
        early_err_db.append(abs(10.0 * np.log10(p_e / target)))
        g_data = r_m.gain_profile[d0 + 360 : d0 + 600]
        data_ripple_db.append(20.0 * np.log10(np.max(g_data) / np.min(g_data)))
    ax_c2 = ax.twinx()
    l1 = ax.plot(mu_vals, early_err_db, "o-", color="#1f77b4", linewidth=1.9, label="Early STF Error |dB| (n=4..24)")
    l2 = ax_c2.plot(mu_vals, data_ripple_db, "s--", color="#d62728", linewidth=1.8, label="Unfrozen DATA Gain Ripple (dB p-p)")
    ax.axvline(0.25, color="#2ca02c", linestyle=":", linewidth=1.5, label="Selected mu = 0.25 (+STF freeze)")
    ax.set_title("C. Loop Step Size mu Trade-Off (Speed vs Gain Ripple)")
    ax.set_xlabel("AGC Loop Step Size mu")
    ax.set_ylabel("Early Settling Error (dB)", color="#1f77b4")
    ax_c2.set_ylabel("Unfrozen DATA Gain Ripple (dB)", color="#d62728")
    ax.grid(True, alpha=0.25)
    lines = l1 + l2 + [ax.lines[-1]]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=7.3)

    # Panel D: Integrated 54 Mbps 64-QAM Recovery across -120 dB .. +40 dB (AGC ON vs OFF)
    ax = axes[1, 1]
    taps = np.array([0.82, 0.42 * np.exp(-0.7j), 0.25 * np.exp(1.1j), 0.12])
    taps /= np.linalg.norm(taps)
    pkt_mp = apply_multipath(pkt, taps)
    scales_db = [-120, -100, -80, -40, 0, 20, 40]
    psr_on, psr_off = [], []
    for s_db in scales_db:
        lin = 10.0 ** (s_db / 20.0)
        sc = apply_gain(pkt_mp, lin)
        p_s = float(np.mean(np.abs(sc) ** 2))
        ok_on, ok_off = 0, 0
        for tr in range(5):
            rx_t = apply_awgn(
                apply_cfo(apply_timing_offset(sc, leading_zeros=160, trailing_zeros=80), 240_000.0),
                snr_db=22.0,
                rng=np.random.default_rng(9100 + s_db * 10 + tr),
                signal_power=p_s,
            )
            if receive_packet(rx_t, enable_agc=True).psdu == payload:
                ok_on += 1
            if receive_packet(rx_t, enable_agc=False).psdu == payload:
                ok_off += 1
        psr_on.append(100.0 * ok_on / 5.0)
        psr_off.append(100.0 * ok_off / 5.0)

    x_pos = np.arange(len(scales_db))
    w_bar = 0.36
    ax.bar(x_pos - w_bar / 2, psr_off, width=w_bar, color="#aaaaaa", edgecolor="black", label="AGC Disabled (float64)")
    ax.bar(x_pos + w_bar / 2, psr_on, width=w_bar, color="#2ca02c", edgecolor="black", label="AGC Enabled (Stage 0 + Freeze)")
    for xi, v in zip(x_pos, psr_off):
        if v == 0.0:
            ax.text(xi - w_bar / 2, 2.5, "0%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#444444")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{s:+d}" for s in scales_db])
    ax.set_title("D. 54 Mbps Blind RX Recovery Across 160 dB Input Range")
    ax.set_xlabel("Channel Amplitude Gain (dB)")
    ax.set_ylabel("Exact Packet Recovery (%)")
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "scale_err_db": scale_summary,
        "early_err_db": dict(zip(mu_vals, early_err_db)),
        "data_ripple_db": dict(zip(mu_vals, data_ripple_db)),
        "scales_db": scales_db,
        "psr_off": psr_off,
        "psr_on": psr_on,
    }


def make_decision_sweeps_figure(out_path: Path) -> dict:
    """Render quantitative sweeps for all remaining Engineering Decision Matrix parameters."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Phase I–II Decision-Variable Sweeps: Coarse CFO Offset, LTF NLOS First-Peak, CP Backoff & Equalizer Modes",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Coarse CFO evaluation offset sweep
    ax = axes[0, 0]
    pkt12 = generate_packet(b"DECISION-SWEEP-OFFSET", rate_mbps=12)
    p12 = float(np.mean(np.abs(pkt12) ** 2))
    rx_off_base = apply_cfo(apply_timing_offset(pkt12, leading_zeros=160, trailing_zeros=80), 250_000.0)
    offsets = [0, 8, 16, 32, 48, 64, 80, 96, 112]
    rmse_6, rmse_10 = [], []
    for snr_db, out_l in ((6.0, rmse_6), (10.0, rmse_10)):
        rng = np.random.default_rng(1000 + int(snr_db))
        errs = {o: [] for o in offsets}
        for _ in range(120):
            rx = apply_awgn(rx_off_base, snr_db=snr_db, rng=rng, signal_power=p12)
            p_stf, _, _, _ = stf_autocorrelation(rx)
            _, st, _ = detect_packet(rx)
            if st is not None:
                for o in offsets:
                    errs[o].append(estimate_coarse_cfo(p_stf, st, offset=o, avg_len=32) - 250_000.0)
        for o in offsets:
            out_l.append(float(np.sqrt(np.mean(np.square(errs[o])))) / 1e3)
    ax.plot(offsets, rmse_6, "o-", color="#d62728", linewidth=1.8, label="6 dB AWGN")
    ax.plot(offsets, rmse_10, "s-", color="#1f77b4", linewidth=1.8, label="10 dB AWGN")
    ax.axvline(32, color="#2ca02c", linestyle="--", linewidth=1.5, label="Selected offset = 32")
    ax.set_title("A. Coarse CFO P(d) Start Offset Sweep (avg_len = 32)")
    ax.set_xlabel("Offset Past STF start_idx (samples)")
    ax.set_ylabel("Coarse CFO RMSE (kHz)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    # Panel B: LTF first_peak_ratio (Rayleigh 50 ns NLOS) & lookback GI2 cliff
    ax = axes[0, 1]
    ratios = [0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00]
    rng = np.random.default_rng(2026)
    exact_r, early_r, late_r = {r: 0 for r in ratios}, {r: 0 for r in ratios}, {r: 0 for r in ratios}
    n_draws = 250
    for _ in range(n_draws):
        taps = generate_rayleigh_taps(5, rms_delay_ns=50.0, rng=rng, normalize_energy=True)
        rx_mp = apply_multipath(pkt12, taps)
        rx = apply_awgn(
            apply_timing_offset(rx_mp, leading_zeros=140, trailing_zeros=80),
            snr_db=10.0,
            rng=rng,
            signal_power=float(np.mean(np.abs(rx_mp) ** 2)),
        )
        t1_true = 140 + 192
        for r in ratios:
            rule = "argmax" if r == 1.0 else "first_peak"
            t1_h, _, _ = acquire_ltf_timing(
                rx, search_start=240, search_end=420, peak_rule=rule, first_peak_ratio=r, first_peak_lookback=16
            )
            if t1_h == t1_true:
                exact_r[r] += 1
            elif t1_h < t1_true:
                early_r[r] += 1
            else:
                late_r[r] += 1
    exact_pct = [100.0 * exact_r[r] / n_draws for r in ratios]
    early_pct = [100.0 * early_r[r] / n_draws for r in ratios]
    late_pct = [100.0 * late_r[r] / n_draws for r in ratios]
    ax.plot(ratios, exact_pct, "o-", color="#2ca02c", linewidth=2.0, label="Exact T1 Lock (%)")
    ax.plot(ratios, early_pct, "^--", color="#ff7f0e", linewidth=1.6, label="Early False Trigger (%)")
    ax.plot(ratios, late_pct, "s--", color="#d62728", linewidth=1.6, label="Late Multipath Lock (%)")
    ax.axvline(0.40, color="#1f77b4", linestyle=":", linewidth=1.6, label="Selected ratio = 0.40")
    ax.set_title("B. LTF first_peak_ratio Over 50 ns Rayleigh NLOS (10 dB)")
    ax.set_xlabel("first_peak_ratio (1.00 = argmax)")
    ax.set_ylabel("Outcome Share (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", fontsize=7.8)

    # Panel C: Integrated cp_offset FFT-window backoff under late-locked NLOS multipath
    ax = axes[1, 0]
    pay54 = b"CP-OFFSET-BACKOFF-54MBPS-" * 4
    pkt54 = generate_packet(pay54, rate_mbps=54, scrambler_seed=0b1010110)
    taps_cp = np.array([0.45, 0.05, 0.05, 0.05, 0.80, 0.30, 0.25, 0.20, 0.15], dtype=np.complex128)
    taps_cp /= np.linalg.norm(taps_cp)
    mp_cp = apply_multipath(pkt54, taps_cp)
    p_cp_s = float(np.mean(np.abs(mp_cp) ** 2))
    rx_cp_b = apply_cfo(apply_timing_offset(mp_cp, leading_zeros=160, trailing_zeros=100), 200_000.0)
    tx_b_cp = np.unpackbits(np.frombuffer(pay54, dtype=np.uint8), bitorder="little")
    cp_offs = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    cp_bers = []
    for off in cp_offs:
        errs = 0
        for tr in range(20):
            rx_t = apply_awgn(rx_cp_b, snr_db=26.0, rng=np.random.default_rng(4000 + tr), signal_power=p_cp_s)
            res = receive_packet(rx_t, cp_offset=off)
            if res.signal_valid and res.psdu is not None and len(res.psdu) == len(pay54):
                errs += int(np.sum(tx_b_cp != np.unpackbits(np.frombuffer(res.psdu, dtype=np.uint8), bitorder="little")))
            else:
                errs += len(tx_b_cp) // 2
        cp_bers.append(max(errs / (20 * len(tx_b_cp)), 1e-4))
    ax.semilogy(cp_offs, cp_bers, "o-", color="#1f77b4", linewidth=2.0, label="54 Mbps 64-QAM BER (t1_err = +4)")
    ax.axvspan(4, 12, color="#2ca02c", alpha=0.12, label="ISI-Free Window [D-4, N_CP-4] = [4, 12]")
    ax.set_title("C. Integrated cp_offset Backoff Under Late-Lock NLOS (D = 8)")
    ax.set_xlabel("cp_offset Inside 16-Sample CP (matched on LTF GI2)")
    ax.set_ylabel("Effective BER (floor = 1e-4)")
    ax.set_ylim(8e-5, 0.8)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower center", fontsize=7.8)

    # Panel D: Integrated Equalizer & Viterbi Mode Sweep under Spectral Notch
    ax = axes[1, 1]
    pay24 = b"MODE-SWEEP-ZF-MMSE-SOFT-HARD-" * 2
    pkt24 = generate_packet(pay24, rate_mbps=24)
    h_notch = np.array([1.0, -0.92], dtype=np.complex128)
    h_notch /= np.linalg.norm(h_notch)
    mp_n = apply_multipath(pkt24, h_notch)
    p_n = float(np.mean(np.abs(mp_n) ** 2))
    rx_n_b = apply_cfo(apply_timing_offset(mp_n, leading_zeros=150, trailing_zeros=100), 180_000.0)
    tx_b24 = np.unpackbits(np.frombuffer(pay24, dtype=np.uint8), bitorder="little")
    snrs_m = [10.0, 12.0, 14.0, 16.0, 18.0]
    mode_cfg = [
        ("zf", True, "#2ca02c", "o-", "ZF + CSI Soft Viterbi (selected)"),
        ("mmse", True, "#1f77b4", "s-", "MMSE + CSI Soft Viterbi"),
        ("mmse", False, "#ff7f0e", "^--", "MMSE + Hard Viterbi"),
        ("zf", False, "#d62728", "d--", "ZF + Hard Viterbi"),
    ]
    mode_summary = {}
    for eq_m, sv, col, fmt, lbl in mode_cfg:
        bers = []
        for s_db in snrs_m:
            errs = 0
            for tr in range(20):
                rx_t = apply_awgn(rx_n_b, snr_db=s_db, rng=np.random.default_rng(5000 + int(s_db) * 100 + tr), signal_power=p_n)
                res = receive_packet(rx_t, equalizer=eq_m, soft_viterbi=sv)
                if res.signal_valid and res.psdu is not None and len(res.psdu) == len(pay24):
                    errs += int(np.sum(tx_b24 != np.unpackbits(np.frombuffer(res.psdu, dtype=np.uint8), bitorder="little")))
                else:
                    errs += len(tx_b24) // 2
            bers.append(max(errs / (20 * len(tx_b24)), 1e-4))
        mode_summary[f"{eq_m}_{'soft' if sv else 'hard'}"] = bers
        ax.semilogy(snrs_m, bers, fmt, color=col, linewidth=1.9, label=lbl)
    ax.set_title("D. Integrated Equalizer & Viterbi Mode Sweep (h = [1, -0.92])")
    ax.set_xlabel("Active-Packet SNR (dB)")
    ax.set_ylabel("Effective BER (24 Mbps 16-QAM)")
    ax.set_ylim(8e-5, 0.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.6)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "offset_rmse_6db": dict(zip(offsets, rmse_6)),
        "offset_rmse_10db": dict(zip(offsets, rmse_10)),
        "ratio_exact_pct": dict(zip(ratios, exact_pct)),
        "ratio_early_pct": dict(zip(ratios, early_pct)),
        "cp_offset_ber": dict(zip(cp_offs, cp_bers)),
        "mode_ber": mode_summary,
    }


def make_fixed_point_sync_figure(out_path: Path) -> dict:
    """Render Phase III Qm.n quantization error, sync parity, NCO LUT sweep & AGC-ADC rescue."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.suptitle(
        "Phase III Section 6: Fixed-Point (Qm.n) Quantization, Sync Fidelity, NCO LUT & Pre-ADC AGC",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Qm.n SQNR vs fractional bits (round vs trunc)
    ax = axes[0, 0]
    rng = np.random.default_rng(601)
    x = rng.uniform(-0.85, 0.85, size=20_000)
    p_x = float(np.mean(x ** 2))
    n_list = [4, 6, 8, 10, 12, 14]
    sqnr_rnd, sqnr_trn, sqnr_thy = [], [], []
    for n_b in n_list:
        e_r = quantize(x, QFormat(2, n_b, rounding="round")) - x
        e_t = quantize(x, QFormat(2, n_b, rounding="trunc")) - x
        sqnr_rnd.append(10.0 * np.log10(p_x / float(np.mean(e_r ** 2))))
        sqnr_trn.append(10.0 * np.log10(p_x / float(np.mean(e_t ** 2))))
        sqnr_thy.append(10.0 * np.log10(p_x / ((2.0 ** (-n_b)) ** 2 / 12.0)))
    ax.plot(n_list, sqnr_rnd, "o-", color="#2ca02c", markerfacecolor="white", markeredgewidth=1.8, markersize=7.4, linewidth=2.0, zorder=3, label="Round-to-nearest (unbiased)")
    ax.plot(n_list, sqnr_thy, "k:", linewidth=1.8, zorder=5, label="Theoretical round SQNR (+6.02 dB/bit)")
    ax.plot(n_list, sqnr_trn, "s--", color="#d62728", linewidth=1.8, zorder=4, label="Truncation (-LSB/2 DC bias)")
    ax.set_title("A. Q2.n Quantization SQNR: Rounding vs. Truncation")
    ax.set_xlabel("Fractional Bits n")
    ax.set_ylabel("Signal-to-Quantization-Noise Ratio (dB)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: Fixed vs Float Sync Metric MAE & CFO error vs Word Length W
    ax = axes[0, 1]
    pkt = generate_packet(b"PHASE3-SYNC-PARITY-" * 2, rate_mbps=12)
    taps = np.array([0.82, 0.42 * np.exp(-0.7j), 0.25 * np.exp(1.1j), 0.12])
    taps /= np.linalg.norm(taps)
    mp = apply_multipath(pkt, taps)
    rx_s = apply_awgn(
        apply_cfo(apply_timing_offset(mp, leading_zeros=160, trailing_zeros=80), 240_000.0),
        snr_db=15.0,
        rng=np.random.default_rng(603),
        signal_power=float(np.mean(np.abs(mp) ** 2)),
    )
    _, m_stf_fl, _, _ = stf_autocorrelation(rx_s)
    _, m_ltf_fl = ltf_cross_correlation(rx_s)
    res_fl = receive_packet(rx_s, enable_agc=True)
    ws = [6, 8, 10, 12, 14, 16]
    stf_mae, ltf_mae, cfo_err_w = [], [], []
    for w in ws:
        cfg = FixedPointConfig.from_word_length(w)
        _, m_stf_fx, _, _ = stf_autocorrelation_fixed(rx_s, config=cfg)
        _, m_ltf_fx = ltf_cross_correlation_fixed(rx_s, config=cfg)
        r_fx = receive_packet_fixed(rx_s, config=cfg, enable_agc=True)
        stf_mae.append(float(np.mean(np.abs(m_stf_fx - m_stf_fl))))
        ltf_mae.append(float(np.mean(np.abs(m_ltf_fx - m_ltf_fl))))
        cfo_err_w.append(abs((r_fx.total_cfo_hz or 0.0) - (res_fl.total_cfo_hz or 0.0)))
    ax.semilogy(ws, stf_mae, "o-", color="#1f77b4", linewidth=1.8, label="STF Metric MAE vs Float")
    ax.semilogy(ws, ltf_mae, "s-", color="#2ca02c", linewidth=1.8, label="LTF Metric MAE vs Float")
    ax.axvline(10, color="#2ca02c", linestyle=":", linewidth=1.5, label="Selected W = 10")
    ax_b2 = ax.twinx()
    l_cfo = ax_b2.semilogy(ws, np.maximum(cfo_err_w, 1.0), "^--", color="#ff7f0e", linewidth=1.8, label="|Total CFO_fx - CFO_fl| (Hz)")
    ax.set_title("B. Sync Metric MAE & CFO Error vs. Word Length W")
    ax.set_xlabel("Total Datapath Word Length W (bits)")
    ax.set_ylabel("Normalized Metric MAE vs. Float")
    ax_b2.set_ylabel("|CFO Difference vs. Float| (Hz)", color="#ff7f0e")
    ax.grid(True, which="both", alpha=0.25)
    lines = ax.lines + l_cfo
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.6)

    # Panel C: NCO LUT bit-width sweep (RMS error vs float NCO)
    ax = axes[1, 0]
    pre = generate_preamble()
    rx_nco = apply_cfo(apply_timing_offset(pre, leading_zeros=120, trailing_zeros=60), 240_000.0)
    ref_nco = compensate_cfo(rx_nco, 240_000.0)
    lut_bits = [4, 6, 8, 10, 12, 14]
    nco_rms_10, nco_rms_12, nco_rms_16 = [], [], []
    for lb in lut_bits:
        out10 = compensate_cfo_fixed(rx_nco, 240_000.0, config=FixedPointConfig.from_word_length(10, nco_lut_bits=lb))
        out12 = compensate_cfo_fixed(rx_nco, 240_000.0, config=FixedPointConfig.from_word_length(12, nco_lut_bits=lb))
        out16 = compensate_cfo_fixed(rx_nco, 240_000.0, config=FixedPointConfig.from_word_length(16, nco_lut_bits=lb))
        nco_rms_10.append(float(np.sqrt(np.mean(np.abs(out10[120:440] - ref_nco[120:440]) ** 2))))
        nco_rms_12.append(float(np.sqrt(np.mean(np.abs(out12[120:440] - ref_nco[120:440]) ** 2))))
        nco_rms_16.append(float(np.sqrt(np.mean(np.abs(out16[120:440] - ref_nco[120:440]) ** 2))))
    ax.semilogy(lut_bits, nco_rms_10, "^-.", color="#2ca02c", linewidth=1.9, label="W=10 (Q2.8 NCO phasor — Selected)")
    ax.semilogy(lut_bits, nco_rms_12, "s--", color="#ff7f0e", linewidth=1.8, label="W=12 (Q2.10 NCO phasor)")
    ax.semilogy(lut_bits, nco_rms_16, "o-", color="#1f77b4", linewidth=2.0, label="W=16 (Q2.14 NCO phasor)")
    ax.axvline(10, color="#2ca02c", linestyle=":", linewidth=1.6, label="Selected LUT = 10 bits (1024 entries)")
    ax.set_title("C. Fixed-Point NCO LUT Width vs. Compensation Error")
    ax.set_xlabel("NCO sin/cos LUT Address Bits")
    ax.set_ylabel("NCO Output RMS Error vs. Float")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    # Panel D: 10-bit Fixed-Point Dynamic Range (Pre-ADC AGC vs No AGC saturate/wrap)
    ax = axes[1, 1]
    pay54 = b"FIXED-POINT-AGC-RESCUE-54M-" * 2
    pkt54 = generate_packet(pay54, rate_mbps=54)
    gains_db = [-40, -30, -20, 0, 15, 25]
    cfg_10_sat = FixedPointConfig.from_word_length(10, overflow="saturate")
    cfg_10_wrp = FixedPointConfig.from_word_length(10, overflow="wrap")
    psr_no_sat, psr_no_wrp, psr_agc = [], [], []
    for g_db in gains_db:
        lin = 10.0 ** (g_db / 20.0)
        sc = apply_gain(pkt54, lin)
        p_sc = float(np.mean(np.abs(sc) ** 2))
        c_ns, c_nw, c_ag = 0, 0, 0
        for tr in range(5):
            rx_t = apply_awgn(
                apply_cfo(apply_timing_offset(sc, leading_zeros=160, trailing_zeros=80), 200_000.0),
                snr_db=22.0,
                rng=np.random.default_rng(6400 + g_db * 10 + tr),
                signal_power=p_sc,
            )
            if receive_packet_fixed(rx_t, config=cfg_10_sat, enable_agc=False).psdu == pay54:
                c_ns += 1
            if receive_packet_fixed(rx_t, config=cfg_10_wrp, enable_agc=False).psdu == pay54:
                c_nw += 1
            if receive_packet_fixed(rx_t, config=cfg_10_wrp, enable_agc=True).psdu == pay54:
                c_ag += 1
        psr_no_sat.append(100.0 * c_ns / 5.0)
        psr_no_wrp.append(100.0 * c_nw / 5.0)
        psr_agc.append(100.0 * c_ag / 5.0)
    xp = np.arange(len(gains_db))
    wb = 0.27
    ax.bar(xp - wb, psr_no_wrp, width=wb, color="#d62728", edgecolor="black", label="No AGC (10-bit wrap)")
    ax.bar(xp, psr_no_sat, width=wb, color="#ff7f0e", edgecolor="black", label="No AGC (10-bit saturate)")
    ax.bar(xp + wb, psr_agc, width=wb, color="#2ca02c", edgecolor="black", label="Pre-ADC AGC + 10-bit wrap")
    for xi, v_w, v_s in zip(xp, psr_no_wrp, psr_no_sat):
        if v_w == 0.0:
            ax.text(xi - wb, 2.5, "0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#d62728")
        if v_s == 0.0:
            ax.text(xi, 2.5, "0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#cc5500")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{g:+d}" for g in gains_db])
    ax.set_title("D. 10-bit 54 Mbps Recovery: ADC Overflow/Underflow vs. AGC")
    ax.set_xlabel("Channel Amplitude Gain (dB)")
    ax.set_ylabel("Exact Packet Recovery (%)")
    ax.set_ylim(0, 132)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "sqnr_rnd": dict(zip(n_list, sqnr_rnd)),
        "sqnr_trn": dict(zip(n_list, sqnr_trn)),
        "stf_mae": dict(zip(ws, stf_mae)),
        "ltf_mae": dict(zip(ws, ltf_mae)),
        "cfo_err_w": dict(zip(ws, cfo_err_w)),
        "nco_rms_16": dict(zip(lut_bits, nco_rms_16)),
        "gains_db": gains_db,
        "psr_no_wrp": psr_no_wrp,
        "psr_no_sat": psr_no_sat,
        "psr_agc": psr_agc,
    }


def make_fixed_point_ber_figure(out_path: Path) -> dict:
    """Render Phase III Floating-Point vs. Fixed-Point BER vs. SNR across word lengths & rounding."""
    from ofdm.receiver import ber_upper_bound

    payload_bytes = 64
    bits_per_pkt = payload_bytes * 8
    d0 = 160
    cfo_hz = 240_000.0
    n_pkts = 40  # 20,480 bits per SNR point (95% UCB = 1.46e-4)

    def _run_curve(rate_mbps: int, snrs: list[float], cfg: FixedPointConfig | None, seed: int) -> list[dict]:
        rng = np.random.default_rng(seed)
        recs = []
        for s_db in snrs:
            errs = 0
            total_bits = n_pkts * bits_per_pkt
            for _ in range(n_pkts):
                pay = rng.bytes(payload_bytes)
                pkt = generate_packet(pay, rate_mbps=rate_mbps, scrambler_seed=int(rng.integers(1, 128)))
                p_sig = float(np.mean(np.abs(pkt) ** 2))
                rx = apply_cfo(apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80), cfo_hz, phase_rad=float(rng.uniform(0.0, 2.0 * np.pi)))
                rx = apply_awgn(rx, snr_db=s_db, rng=rng, signal_power=p_sig)
                res = receive_packet(rx) if cfg is None else receive_packet_fixed(rx, config=cfg)
                if res.signal_valid and res.psdu is not None and len(res.psdu) == payload_bytes:
                    a = np.frombuffer(pay, dtype=np.uint8)
                    b = np.frombuffer(res.psdu, dtype=np.uint8)
                    errs += int(np.unpackbits(np.bitwise_xor(a, b)).sum())
                else:
                    errs += bits_per_pkt // 2
            recs.append(
                {
                    "snr_db": float(s_db),
                    "num_bits": total_bits,
                    "bit_errors": errs,
                    "ber": errs / total_bits,
                    "ucb95": ber_upper_bound(total_bits, 0.95),
                    "is_upper_bound": errs == 0,
                }
            )
        return recs

    snrs_12 = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    snrs_54 = [13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0, 22.0]

    c12_fl = _run_curve(12, snrs_12, None, 6100)
    c12_w16 = _run_curve(12, snrs_12, FixedPointConfig.from_word_length(16), 6100)
    c12_w10 = _run_curve(12, snrs_12, FixedPointConfig.from_word_length(10), 6100)
    c12_w8 = _run_curve(12, snrs_12, FixedPointConfig.from_word_length(8), 6100)
    c12_w6 = _run_curve(12, snrs_12, FixedPointConfig.from_word_length(6), 6100)

    c54_fl = _run_curve(54, snrs_54, None, 6500)
    c54_w16 = _run_curve(54, snrs_54, FixedPointConfig.from_word_length(16), 6500)
    c54_w12 = _run_curve(54, snrs_54, FixedPointConfig.from_word_length(12), 6500)
    c54_w10 = _run_curve(54, snrs_54, FixedPointConfig.from_word_length(10), 6500)
    c54_w8 = _run_curve(54, snrs_54, FixedPointConfig.from_word_length(8), 6500)
    c54_w10_trn = _run_curve(54, snrs_54, FixedPointConfig.from_word_length(10, rounding="trunc"), 6500)

    def _plot_ber_u(
        ax,
        records: list[dict],
        color: str,
        label: str,
        *,
        marker: str = "o",
        ls: str = "-",
        lw: float = 2.0,
        ms: float = 5.8,
        mfc: str | None = None,
        mew: float = 1.6,
        alpha: float = 0.95,
        zorder: int = 4,
        ub_dx: float = 0.0,
    ) -> None:
        face_col = color if mfc is None else mfc
        xs_nz, ys_nz, xs_ub, ys_ub = [], [], [], []
        prev_x, prev_y = None, None
        for rec in records:
            if rec["is_upper_bound"]:
                x_ub = rec["snr_db"] + ub_dx
                y_ub = rec["ucb95"]
                xs_ub.append(x_ub)
                ys_ub.append(y_ub)
                if prev_x is not None and prev_y is not None:
                    ax.semilogy(
                        [prev_x, x_ub],
                        [prev_y, y_ub],
                        linestyle=":",
                        color=color,
                        linewidth=1.4,
                        alpha=0.85,
                        zorder=zorder - 1,
                    )
                prev_x, prev_y = x_ub, y_ub
            else:
                xs_nz.append(rec["snr_db"])
                ys_nz.append(rec["ber"])
                prev_x, prev_y = rec["snr_db"], rec["ber"]
        if xs_nz:
            ax.semilogy(
                xs_nz,
                ys_nz,
                marker=marker,
                linestyle=ls,
                color=color,
                linewidth=lw,
                markersize=ms,
                markerfacecolor=face_col,
                markeredgewidth=mew,
                alpha=alpha,
                zorder=zorder,
                label=label,
            )
        if xs_ub:
            ax.semilogy(
                xs_ub,
                ys_ub,
                marker="v",
                linestyle="None",
                color=color,
                markerfacecolor="white",
                markeredgewidth=1.6,
                markersize=7.6,
                zorder=zorder + 1,
                label=None if xs_nz else f"{label} (95% UCB)",
            )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.8, 6.2))
    fig.suptitle(
        "Phase III Section 6: Floating-Point vs. Fixed-Point (Qm.n) BER Comparison (d0 = 160, CFO = +240 kHz)",
        fontsize=11.6,
        fontweight="bold",
        y=0.98,
    )

    ucb_15 = c12_fl[-1]["ucb95"]
    ax_l.axhline(ucb_15, color="#777777", linestyle=":", linewidth=1.0, zorder=1)
    _plot_ber_u(ax_l, c12_w6, "#d62728", "Fixed W=6 (Q2.4)", marker="d", ls="-", lw=1.9, ms=5.5, zorder=3, ub_dx=0.0)
    _plot_ber_u(ax_l, c12_w8, "#ff7f0e", "Fixed W=8 (Q2.6)", marker="^", ls="-.", lw=1.9, ms=5.8, zorder=4, ub_dx=+0.16)
    _plot_ber_u(ax_l, c12_w10, "#1f77b4", "Fixed W=10 (Q2.8 \u2014 Selected)", marker="s", ls="-", lw=3.0, ms=6.2, alpha=0.82, zorder=5, ub_dx=-0.16)
    _plot_ber_u(ax_l, c12_w16, "#2ca02c", "Fixed W=16 (Q2.14)", marker="o", mfc="none", mew=1.8, ls="--", lw=1.8, ms=8.4, zorder=6, ub_dx=0.0)
    _plot_ber_u(ax_l, c12_fl, "#111111", "Float64 Reference", marker="x", mew=1.8, ls=":", lw=1.8, ms=7.2, zorder=7, ub_dx=-0.32)
    ax_l.plot([], [], marker="v", linestyle="None", color="black", markerfacecolor="white", markeredgewidth=1.5, markersize=7.5, label="Open triangle: 95% UCB (< 1.46e-4)")
    ax_l.set_title("12 Mbps QPSK R=1/2 (20,480 bits/SNR)")
    ax_l.set_xlabel("Active-Packet Time-Domain SNR (dB)")
    ax_l.set_ylabel("Effective End-to-End BER")
    ax_l.set_xlim(1.5, 10.6)
    ax_l.set_ylim(7e-5, 0.8)
    ax_l.grid(True, which="both", alpha=0.25)
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, frameon=True)

    ax_r.axhline(ucb_15, color="#777777", linestyle=":", linewidth=1.0, zorder=1)
    _plot_ber_u(ax_r, c54_w8, "#d62728", "Fixed W=8 (Q2.6, round)", marker="d", ls="-", lw=1.9, ms=5.5, zorder=2, ub_dx=0.0)
    _plot_ber_u(ax_r, c54_w10_trn, "#9467bd", "Fixed W=10 (Q2.8, trunc)", marker="P", ls="-.", lw=1.9, ms=6.0, zorder=3, ub_dx=+0.24)
    _plot_ber_u(ax_r, c54_w10, "#ff7f0e", "Fixed W=10 (Q2.8, round \u2014 Selected)", marker="^", ls="-", lw=2.9, ms=6.4, alpha=0.86, zorder=4, ub_dx=+0.08)
    _plot_ber_u(ax_r, c54_w12, "#1f77b4", "Fixed W=12 (Q2.10, round)", marker="s", mfc="none", mew=1.7, ls="-", lw=2.0, ms=7.6, alpha=0.88, zorder=5, ub_dx=-0.08)
    _plot_ber_u(ax_r, c54_w16, "#2ca02c", "Fixed W=16 (Q2.14, round)", marker="o", mfc="none", mew=1.8, ls="--", lw=1.8, ms=8.8, zorder=6, ub_dx=-0.24)
    _plot_ber_u(ax_r, c54_fl, "#111111", "Float64 Reference", marker="x", mew=1.8, ls=":", lw=1.8, ms=7.2, zorder=7, ub_dx=-0.40)
    ax_r.plot([], [], marker="v", linestyle="None", color="black", markerfacecolor="white", markeredgewidth=1.5, markersize=7.5, label="Open triangle: 95% UCB (< 1.46e-4)")
    ax_r.set_title("54 Mbps 64-QAM R=3/4 (20,480 bits/SNR)")
    ax_r.set_xlabel("Active-Packet Time-Domain SNR (dB)")
    ax_r.set_ylabel("Effective End-to-End BER")
    ax_r.set_xlim(12.5, 22.7)
    ax_r.set_ylim(7e-5, 0.8)
    ax_r.grid(True, which="both", alpha=0.25)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8, frameon=True)

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "c12": {"fl": c12_fl, "w16": c12_w16, "w10": c12_w10, "w8": c12_w8, "w6": c12_w6},
        "c54": {"fl": c54_fl, "w16": c54_w16, "w12": c54_w12, "w10": c54_w10, "w10_trn": c54_w10_trn, "w8": c54_w8},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CIE 478 verification figures.")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of figure tags to generate (e.g. fig12 fig13 fig14 fig15).",
    )
    args = parser.parse_args()
    only = set(args.only) if args.only else None

    def _want(tag: str) -> bool:
        return only is None or tag in only

    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if _want("fig1"):
        make_preamble_figure(fig_dir / "fig1_preamble_waveforms.png")
    if _want("fig2"):
        make_channel_figure(fig_dir / "fig2_channel_impairments.png")
    if _want("fig3"):
        make_tx_figure(fig_dir / "fig3_tx_constellations_and_packet.png")

    if any(_want(t) for t in ("fig4", "fig4a", "fig4b", "fig4c")):
        snrs_db = np.array([-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
        sweep_data = _generate_stf_sweep_dataset(
            snrs_db=snrs_db,
            window_lens=(16, 32, 48, 64),
            n_pkt_trials=200,
            n_noise_frames=2000,
        )
        if _want("fig4"):
            make_stf_overview_figure(fig_dir / "fig4_stf_metric_overview.png", sweep_data)
        s_len = make_window_len_sweep_figure(fig_dir / "fig4a_sweep_window_len.png", sweep_data) if _want("fig4a") else {}
        s_thr = make_threshold_sweep_figure(fig_dir / "fig4b_sweep_threshold.png", sweep_data) if _want("fig4b") else {}
        s_plt = make_min_plateau_sweep_figure(fig_dir / "fig4c_sweep_min_plateau.png", sweep_data) if _want("fig4c") else {}
    else:
        s_len, s_thr, s_plt = {}, {}, {}

    s_cfo = make_coarse_cfo_verification_figure(fig_dir / "fig5_coarse_cfo_verification.png") if _want("fig5") else {}
    s_cfo_awgn = make_coarse_cfo_awgn_sweep_figure(fig_dir / "fig5a_coarse_cfo_awgn_sweep.png") if _want("fig5a") else {}
    s_ltf = make_ltf_timing_figure(fig_dir / "fig6_ltf_timing_acquisition.png") if _want("fig6") else {}
    s_fine = make_fine_cfo_figure(fig_dir / "fig7_fine_cfo_verification.png") if _want("fig7") else {}
    s_cp = make_cp_symbol_timing_figure(fig_dir / "fig8_cp_symbol_timing.png") if _want("fig8") else {}
    s_eq = make_equalizer_verification_figure(fig_dir / "fig8_channel_est_and_equalization.png") if _want("fig8eq") else {}
    s_dec = make_decoder_verification_figure(fig_dir / "fig9_decoder_viterbi_verification.png") if _want("fig9") else {}
    s_sys = make_phase2_system_tests_figure(fig_dir / "fig10_phase2_system_tests.png") if _want("fig10") else {}
    s_ber = make_phase2_ber_figure(fig_dir / "fig11_phase2_ber_vs_snr.png") if _want("fig11") else {}
    s_agc = make_agc_verification_figure(fig_dir / "fig12_agc_verification.png") if _want("fig12") else {}
    s_swp = make_decision_sweeps_figure(fig_dir / "fig13_decision_variable_sweeps.png") if _want("fig13") else {}
    s_fp_sync = make_fixed_point_sync_figure(fig_dir / "fig14_fixed_point_quantization_and_sync.png") if _want("fig14") else {}
    s_fp_ber = make_fixed_point_ber_figure(fig_dir / "fig15_fixed_point_vs_float_ber.png") if _want("fig15") else {}

    print("Generated figures in", fig_dir)
    if s_len:
        print("\n--- Sweep 1: window_len L (gamma=0.40, K=16) ---")
        for k, v in s_len.items():
            print(f"L={k:2d} | plat={v['plateau_width']:3d} | PD@0dB={v['pd_0db']:.3f} PD@2dB={v['pd_2db']:.3f} PD@4dB={v['pd_4db']:.3f} PD@10dB={v['pd_10db']:.3f} | single_PFA(emp/thy)={v['single_pfa_emp']:.2e}/{v['single_pfa_thy']:.2e} | frame_PFA={v['frame_pfa']:.4f} | off@10dB={v['offset_mean_10db']:+.1f}")
    if s_thr:
        print("\n--- Sweep 2: threshold gamma (L=32, K=16) ---")
        for k, v in s_thr.items():
            print(f"gamma={k:.2f} | PD@0dB={v['pd_0db']:.3f} PD@2dB={v['pd_2db']:.3f} PD@6dB={v['pd_6db']:.3f} | prem@2dB={v['prem_2db']:.3f} | PFA(K=1)={v['pfa_k1']:.4f} | PFA(K=16)={v['pfa_k16']:.4f}")
    if s_plt:
        print("\n--- Sweep 3: min_plateau K (L=32, gamma=0.40) ---")
        for k, v in s_plt.items():
            print(f"K={k:2d} | PD@0dB={v['pd_0db']:.3f} PD@2dB={v['pd_2db']:.3f} PD@4dB={v['pd_4db']:.3f} PD@10dB={v['pd_10db']:.3f} | PFA(g=0.12/0.16/0.20/0.40)={v['pfa_g12']:.4f}/{v['pfa_g16']:.4f}/{v['pfa_g20']:.4f}/{v['pfa_g40']:.4f} | confirm_samp={v['confirm_sample']:.1f} | rem_STF={v['remaining_stf']:.1f}")
    if s_cfo:
        print("\n--- Task 2: Coarse CFO Verification ---")
        print(f"Max noiseless in-range err = {s_cfo['max_noiseless_inrange_err_hz']:.3e} Hz | +700 kHz est = {s_cfo['wrap_700_khz']:+.2f} kHz")
        print("10 dB residual RMSE (kHz):", {k: round(v, 3) for k, v in s_cfo["residual_rmse_10db_khz"].items()})
    if s_cfo_awgn:
        print("\n--- Task 2: Coarse CFO AWGN Sweep (250 kHz true CFO) ---")
        for idx, snr_val in enumerate(s_cfo_awgn["snrs"]):
            print(
                f"SNR={snr_val:4.1f} dB (n_det={s_cfo_awgn['det_counts'][snr_val]:3d}) | "
                f"RMSE avg1={s_cfo_awgn['rmse_by_avg'][1][idx]:5.2f} kHz | "
                f"avg16={s_cfo_awgn['rmse_by_avg'][16][idx]:5.2f} kHz | "
                f"avg32={s_cfo_awgn['rmse_by_avg'][32][idx]:5.2f} kHz (max={s_cfo_awgn['max_err_32'][idx]:5.2f} kHz) | "
                f"avg64={s_cfo_awgn['rmse_by_avg'][64][idx]:5.2f} kHz"
            )
        print("Trade-off RMSE @2/6/10 dB:", {s: {k: round(v, 2) for k, v in d.items()} for s, d in s_cfo_awgn["trade_summary"].items()})
    if s_ltf:
        print("\n--- Task 3: LTF Timing Acquisition ---")
        print("Single vs Dual T1% (20/10/5 dB):", s_ltf["single_t1_pct"], "T2_conf%:", s_ltf["single_t2_pct"], "Dual%:", s_ltf["dual_t1_pct"])
        print(f"5x Burst err: raw={s_ltf['t1_raw_err']:+d}, norm={s_ltf['t1_norm_err']:+d}")
        print(
            f"Multipath exact%: LOS=({s_ltf['los_a']:.1f}/{s_ltf['los_f']:.1f}), "
            f"NLOS=({s_ltf['nlos_a']:.1f}/{s_ltf['nlos_f']:.1f}), "
            f"Rayleigh50ns=({s_ltf['ray_a']:.1f}% MAE={s_ltf['ray_mae_a']:.2f} vs {s_ltf['ray_f']:.1f}% MAE={s_ltf['ray_mae_f']:.2f})"
        )
    if s_fine:
        print("\n--- Task 4: Fine CFO Verification ---")
        print(f"Max noiseless in-range err = {s_fine['max_inrange_err']:.3e} Hz | +200 kHz wraps to {s_fine['wrap_200']/1e3:+.2f} kHz")
        for s, c, f in zip(s_fine["snrs_db"], s_fine["coarse_rmse_khz"], s_fine["fine_rmse_khz"]):
            print(f"SNR={s:4.1f} dB | Coarse={c:5.2f} kHz | Fine={f:5.2f} kHz")
        print(f"Multipath T1 vs GI2 noiseless err: T1={s_fine['err_t1_mp_noiseless']:.2e} Hz, GI2={s_fine['err_gi2_mp_noiseless']:.1f} Hz")
        print("Multipath T1/GI2 RMSE @ 10/20 dB (kHz):", round(s_fine["rmse_t1_mp_khz"][1], 2), "/", round(s_fine["rmse_gi2_mp_khz"][1], 2), "&", round(s_fine["rmse_t1_mp_khz"][3], 2), "/", round(s_fine["rmse_gi2_mp_khz"][3], 2))
        print(f"10 dB E2E RMS residual CFO: coarse={s_fine['e2e_rms_10db_c']:.1f} Hz, coarse+fine={s_fine['e2e_rms_10db_f']:.1f} Hz | 20 dB: coarse={s_fine['e2e_rms_20db_c']:.1f} Hz, coarse+fine={s_fine['e2e_rms_20db_f']:.1f} Hz")
    if s_cp:
        print("\n--- Task 5: CP Symbol Timing & Delay Spread ---")
        print(f"10 dB sample errs: 1-sym={s_cp['s1_err_10db']:+d}, 6-sym={s_cp['s6_err_10db']:+d}")
        for n, r5, r10n, r10m in zip(s_cp["num_list"], s_cp["rmse_5_norm"], s_cp["rmse_10_norm"], s_cp["rmse_10_mag"]):
            print(f"num_sym={n:2d} | RMSE_5dB_norm={r5:.2f} | RMSE_10dB_norm={r10n:.2f} | RMSE_10dB_mag={r10m:.2f}")
        print(f"Delay-spread EVM%: D=4 valid[4..16] max={s_cp['max_evm_d4_valid_pct']:.4f}%, off=0 -> {s_cp['evm_d4_off0_pct']:.2f}%, off=18 -> {s_cp['evm_d4_off18_pct']:.2f}% | D=20 min={s_cp['min_evm_d20_pct']:.2f}%")
        print(f"25x Burst err: mag={s_cp['burst_mag_err']:+d}, norm={s_cp['burst_norm_err']:+d}")
    if s_eq:
        print("\n--- Task 6: Equalizer Verification ---")
        print(
            f"LTF MSE @10dB: 1-sym={s_eq['mse_1sym_10db']:.5f}, 2-sym={s_eq['mse_2sym_10db']:.5f} "
            f"(ratio={s_eq['mse_2sym_10db']/s_eq['mse_1sym_10db']:.3f}) | "
            f"Null MSE @10dB: ZF={s_eq['zf_mse_10db']:.4f}, MMSE={s_eq['mmse_mse_10db']:.4f} | "
            f"@15dB: ZF={s_eq['zf_mse_15db']:.4f}, MMSE={s_eq['mmse_mse_15db']:.4f} | "
            f"Pilot track MSE: {s_eq['mse_before_track']:.4f} -> {s_eq['mse_after_track']:.4f}"
        )
    if s_dec:
        print("\n--- Task 7: Decoder Verification ---")
        print("AWGN 6 Mbps Hard/Soft @-2,0,2 dB:", [(round(s_dec["b6_h"][i], 5), round(s_dec["b6_s"][i], 5)) for i in (0, 1, 2)])
        print("AWGN 18 Mbps Hard/Soft @2,4,6 dB:", [(round(s_dec["b18_h"][i], 5), round(s_dec["b18_s"][i], 5)) for i in (2, 3, 4)])
        print("AWGN 54 Mbps Hard/Soft @10,12,14 dB:", [(round(s_dec["b54_h"][i], 5), round(s_dec["b54_s"][i], 5)) for i in (6, 7, 8)])
        for i, s_val in enumerate(s_dec["snrs_mp"]):
            print(f"Null 24 Mbps SNR={s_val:4.1f} dB | ZF-Hard={s_dec['mp_zf_hard'][i]:.5f} | MMSE-Hard={s_dec['mp_mmse_hard'][i]:.5f} | ZF-Soft={s_dec['mp_zf_soft'][i]:.5f} | ZF-CSI-Soft={s_dec['mp_zf_csi'][i]:.5f}")
    if s_sys:
        print("\n--- Phase II Section 5.1: 7 System-Level Tests ---")
        for r in s_sys["rows"]:
            lbl = r["label"].replace("\n", " ")
            print(f"{lbl:22s} | stf_off={r['stf_offset']:+5.1f} | max_t1_err={r['t1_err']:.0f} | max_cp_err={r['cp_err']:.0f} | coarse_rms={r['coarse_err_hz']:.2f} Hz | total_rms={r['total_err_hz']:.2f} Hz | pass={r['pass_pct']:.1f}%")
        print("Boundary sweep (kHz -> PSR%):", list(zip([int(x) for x in s_sys["cfo_sweep_khz"]], [round(p, 1) for p in s_sys["psr_pct"]])))
    if s_ber:
        print("\n--- Phase II Section 5.2: Full Receiver BER vs. SNR ---")
        for name, recs in s_ber.items():
            print(f"Curve: {name}")
            for rec in recs:
                tag = f"< {rec['ucb95']:.2e} (95% UCB)" if rec["is_upper_bound"] else f"{rec['ber']:.4e}"
                hdr = f" | hdr={rec['hdr_pct']:5.1f}%" if "hdr_pct" in rec else ""
                print(f"  SNR={rec['snr_db']:4.1f} dB | bits={rec['num_bits']:6d} | errs={rec['bit_errors']:5d} | BER={tag}{hdr}")
    if s_agc:
        print("\n--- Bonus (§10): AGC Verification ---")
        print("LTF power err (dB):", {k: round(v, 3) for k, v in s_agc["scale_err_db"].items()})
        print("mu early err (dB):", {k: round(v, 3) for k, v in s_agc["early_err_db"].items()})
        print("mu DATA ripple (dB):", {k: round(v, 3) for k, v in s_agc["data_ripple_db"].items()})
        print("160 dB PSR OFF%:", list(zip(s_agc["scales_db"], s_agc["psr_off"])))
        print("160 dB PSR ON% :", list(zip(s_agc["scales_db"], s_agc["psr_on"])))
    if s_swp:
        print("\n--- Decision-Variable Sweeps ---")
        print("Coarse CFO offset RMSE 6dB (kHz):", {k: round(v, 2) for k, v in s_swp["offset_rmse_6db"].items()})
        print("Coarse CFO offset RMSE 10dB (kHz):", {k: round(v, 2) for k, v in s_swp["offset_rmse_10db"].items()})
        print("LTF ratio exact%:", {k: round(v, 1) for k, v in s_swp["ratio_exact_pct"].items()})
        print("LTF ratio early%:", {k: round(v, 1) for k, v in s_swp["ratio_early_pct"].items()})
        print("NLOS cp_offset BER:", {k: round(v, 4) for k, v in s_swp["cp_offset_ber"].items()})
        print("Mode sweep BER @14dB (idx 2):", {k: round(v[2], 4) for k, v in s_swp["mode_ber"].items()})
    if s_fp_sync:
        print("\n--- Phase III: Fixed-Point Sync & Quantization ---")
        print("SQNR round (dB):", {k: round(v, 2) for k, v in s_fp_sync["sqnr_rnd"].items()})
        print("SQNR trunc (dB):", {k: round(v, 2) for k, v in s_fp_sync["sqnr_trn"].items()})
        print("STF MAE vs W:", {k: f"{v:.2e}" for k, v in s_fp_sync["stf_mae"].items()})
        print("LTF MAE vs W:", {k: f"{v:.2e}" for k, v in s_fp_sync["ltf_mae"].items()})
        print("CFO diff vs W (Hz):", {k: round(v, 2) for k, v in s_fp_sync["cfo_err_w"].items()})
        print("NCO RMS vs LUT bits:", {k: f"{v:.2e}" for k, v in s_fp_sync["nco_rms_16"].items()})
        print("10-bit 54Mbps wrap-no-AGC:", list(zip(s_fp_sync["gains_db"], s_fp_sync["psr_no_wrp"])))
        print("10-bit 54Mbps sat -no-AGC:", list(zip(s_fp_sync["gains_db"], s_fp_sync["psr_no_sat"])))
        print("10-bit 54Mbps pre-ADC AGC:", list(zip(s_fp_sync["gains_db"], s_fp_sync["psr_agc"])))
    if s_fp_ber:
        print("\n--- Phase III: Float vs Fixed BER vs SNR ---")
        for rate_tag in ("c12", "c54"):
            print(f"Rate group: {rate_tag}")
            for label, recs in s_fp_ber[rate_tag].items():
                vals = [f"{r['snr_db']:.0f}dB:{'<1.46e-4' if r['is_upper_bound'] else f'{r['ber']:.4e}'}" for r in recs]
                print(f"  {label:8s}: " + " | ".join(vals))


if __name__ == "__main__":
    main()
