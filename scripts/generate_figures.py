"""
Generate publication-grade figures for docs/project_report.md.
Run from project root: .\\.venv\\Scripts\\python.exe scripts\\generate_figures.py
"""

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
import numpy as np

from ofdm.channel import apply_awgn, apply_cfo, apply_timing_offset
from ofdm.constants import (
    DATA_SUBCARRIERS,
    FS,
    N_FFT,
    N_GI2,
    N_LTF_SYM,
    N_STF_PERIOD,
    PILOT_SUBCARRIERS,
)
from ofdm.preamble import generate_ltf, generate_preamble, generate_stf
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


def main() -> None:
    fig_dir = ROOT / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_preamble_figure(fig_dir / "fig1_preamble_waveforms.png")
    make_channel_figure(fig_dir / "fig2_channel_impairments.png")
    make_tx_figure(fig_dir / "fig3_tx_constellations_and_packet.png")
    print("Generated figures in", fig_dir)


if __name__ == "__main__":
    main()
