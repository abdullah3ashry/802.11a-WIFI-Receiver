"""
Controlled parameter-sweep tests for every remaining receiver decision variable
not already covered by earlier Phase I sweeps (supporting Section 5.4 & Section 7
Engineering Decision Matrix justifications).

Sweeps covered:
  1. Coarse CFO evaluation `offset` (pre-packet rising-edge noise vs GI2 spillover)
  2. LTF `first_peak_ratio` over 50 ns Rayleigh NLOS channels
  3. LTF `first_peak_lookback` (missed leading tap vs GI2 -64 sidelobe trap)
  4. LTF Stage-3 bounded search window `[stf_start+100, stf_start+280)` vs unbounded
  5. Correlator `energy_eps` guard floor (`1e-18 .. 1.0`)
  6. Integrated `cp_offset` FFT-window backoff under NLOS late-lock multipath
  7. Integrated `(equalizer, soft_viterbi)` modes & MRC pilot weights (`|H_p|^2`)
"""

import numpy as np
from ofdm.channel import (
    apply_awgn,
    apply_cfo,
    apply_gain,
    apply_multipath,
    apply_timing_offset,
    generate_rayleigh_taps,
)
from ofdm.constants import DATA_SUBCARRIERS, FS, N_FFT, N_GI2, N_LTF_SYM, N_SYM, PILOT_BASE, PILOT_POLARITY_SEQ
from ofdm.equalizer import equalize_zf, remove_cp_and_fft, track_pilot_phase
from ofdm.preamble import generate_ltf, generate_preamble
from ofdm.receiver import receive_packet
from ofdm.sync import (
    acquire_ltf_timing,
    detect_packet,
    estimate_coarse_cfo,
    ltf_cross_correlation,
    stf_autocorrelation,
)
from ofdm.tx import generate_packet


def test_sweep_coarse_cfo_eval_offset():
    """Coarse CFO `offset=32` avoids rising-edge noise (offset=0) and GI2 spillover (offset>=72)."""
    pkt = generate_packet(b"OFFSET-SWEEP-TEST", rate_mbps=12)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 160
    cfo_true = 250_000.0
    rx_base = apply_cfo(apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80), cfo_hz=cfo_true)

    offsets = (0, 8, 16, 32, 48, 64, 112)
    for snr_db in (6.0, 10.0):
        rng = np.random.default_rng(1000 + int(snr_db))
        errs_by_off: dict[int, list[float]] = {off: [] for off in offsets}
        for _ in range(60):
            rx = apply_awgn(rx_base, snr_db=snr_db, rng=rng, signal_power=p_sig)
            p_stf, _, _, _ = stf_autocorrelation(rx)
            det, st, _ = detect_packet(rx)
            assert det is True and st is not None
            for off in offsets:
                est = estimate_coarse_cfo(p_stf, st, offset=off, avg_len=32)
                errs_by_off[off].append(est - cfo_true)

        rmse = {off: float(np.sqrt(np.mean(np.square(v)))) for off, v in errs_by_off.items()}
        assert rmse[32] < rmse[0]
        assert rmse[32] < rmse[112]


def test_sweep_ltf_first_peak_ratio_rayleigh_nlos():
    """`first_peak_ratio=0.40` maximizes exact T1 lock vs early-trigger (0.15) & argmax (1.00)."""
    pkt = generate_packet(b"RAYLEIGH-RATIO-SWEEP", rate_mbps=12)
    d0 = 140
    t1_true = d0 + 160 + N_GI2
    ratios = (0.15, 0.25, 0.40, 0.60, 0.80, 1.00)

    rng = np.random.default_rng(2026)
    exact_cnt = {r: 0 for r in ratios}
    early_cnt = {r: 0 for r in ratios}
    late_cnt = {r: 0 for r in ratios}

    n_draws = 120
    for _ in range(n_draws):
        taps = generate_rayleigh_taps(5, rms_delay_ns=50.0, rng=rng, normalize_energy=True)
        rx_mp = apply_multipath(pkt, taps)
        p_sig = float(np.mean(np.abs(rx_mp) ** 2))
        rx = apply_timing_offset(rx_mp, leading_zeros=d0, trailing_zeros=80)
        rx = apply_awgn(rx, snr_db=10.0, rng=rng, signal_power=p_sig)

        for r in ratios:
            rule = "argmax" if r == 1.0 else "first_peak"
            t1_hat, _, _ = acquire_ltf_timing(
                rx,
                search_start=d0 + 100,
                search_end=d0 + 280,
                peak_rule=rule,
                first_peak_ratio=r,
                first_peak_lookback=16,
            )
            if t1_hat == t1_true:
                exact_cnt[r] += 1
            elif t1_hat < t1_true:
                early_cnt[r] += 1
            else:
                late_cnt[r] += 1

    # Low ratio (0.15) leaks early noise/sidelobe triggers; argmax (1.00) locks late on delayed echoes
    assert early_cnt[0.15] > early_cnt[0.40]
    assert late_cnt[1.00] > late_cnt[0.40]
    assert early_cnt[0.40] / n_draws <= 0.02
    assert exact_cnt[0.40] > exact_cnt[1.00]
    assert exact_cnt[0.40] / n_draws >= 0.78


def test_sweep_ltf_first_peak_lookback_gi2_sidelobe():
    """Lookback=16 recovers 2-tap delayed NLOS T1, whereas lookback=64 hits the GI2 -64 sidelobe."""
    pkt = generate_packet(b"LOOKBACK-GI2-SWEEP", rate_mbps=6)
    d0 = 150
    t1_true = d0 + 160 + N_GI2

    # Strongest tap sits 2 samples late; first tap power |0.62|^2/|0.80|^2 = 0.60 > 0.40
    taps = np.array([0.62, 0.25j, 0.80, 0.20], dtype=np.complex128)
    taps /= np.linalg.norm(taps)
    rx = apply_timing_offset(apply_multipath(pkt, taps), leading_zeros=d0, trailing_zeros=80)

    errs = {}
    for lb in (0, 4, 8, 16, 32, 64):
        t1_hat, _, _ = acquire_ltf_timing(
            rx,
            search_start=d0 + 100,
            search_end=d0 + 280,
            peak_rule="first_peak",
            first_peak_ratio=0.4,
            first_peak_lookback=lb,
        )
        errs[lb] = t1_hat - t1_true

    assert errs[0] == 2       # misses leading taps completely
    assert errs[4] == 0
    assert errs[8] == 0
    assert errs[16] == 0      # N_CP lookback recovers exact T1
    assert errs[64] < -40     # triggers early on GI2 partial-overlap sidelobe (-64 region)


def test_sweep_ltf_bounded_search_window_margins():
    """Stage-3 window `[stf+100, stf+280)` locks at 4-20 dB and rejects out-of-window fake LTF."""
    pkt = generate_packet(b"WINDOW-BOUNDS-TEST", rate_mbps=12)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 260
    t1_true = d0 + 160 + N_GI2
    _, ltf64 = generate_ltf()

    # Inject a fake clean LTF copy at sample 20 (well before packet arrival d0=260)
    rx_clean = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80)
    rx_clean[20 : 20 + 128] = np.concatenate([ltf64, ltf64])

    # Unbounded search gets hijacked by the fake pre-packet LTF at index 20
    t1_unbounded, _, _ = acquire_ltf_timing(rx_clean, search_start=0, search_end=None)
    assert t1_unbounded == 20

    # Stage 1 -> bounded Stage 3 `[stf+100, stf+280)` stays locked onto true T1 across 4..20 dB SNR
    rng = np.random.default_rng(303)
    for snr_db in (4.0, 10.0, 20.0):
        hits = 0
        for _ in range(25):
            rx_n = apply_awgn(rx_clean, snr_db=snr_db, rng=rng, signal_power=p_sig)
            det, st, _ = detect_packet(rx_n)
            if det and st is not None:
                t1_b, _, _ = acquire_ltf_timing(
                    rx_n, search_start=max(0, st + 100), search_end=st + 280
                )
                if t1_b == t1_true:
                    hits += 1
        assert hits == 25

    # Overly tight window `[stf+195, stf+205)` misses T1 when STF triggers ~20 samples early (st+195=d0+175, T1=d0+192 -> wait: T1-st ~ 212 > st+205!)
    det, st, _ = detect_packet(rx_clean)
    assert det and st is not None
    t1_narrow, _, _ = acquire_ltf_timing(rx_clean, search_start=st + 195, search_end=st + 205)
    assert t1_narrow != t1_true


def test_sweep_correlator_energy_eps_guard_floor():
    """`energy_eps=1e-12` zeros digital/numerical silence while passing -40 dB un-AGC packets."""
    pre = generate_preamble()
    d0 = 100
    rx_nom = apply_timing_offset(pre, leading_zeros=d0, trailing_zeros=40)
    rx_att = apply_timing_offset(apply_gain(pre, 0.01), leading_zeros=d0, trailing_zeros=40)
    rx_tiny = apply_timing_offset(apply_gain(pre, 1e-7), leading_zeros=d0, trailing_zeros=40)

    eps_vals = (1e-18, 1e-12, 1e-6, 1e-2, 1.0)
    nom_peaks = {}
    att_peaks = {}
    tiny_peaks = {}
    for eps in eps_vals:
        _, m_stf_nom, _, _ = stf_autocorrelation(rx_nom, energy_eps=eps)
        _, m_stf_att, _, _ = stf_autocorrelation(rx_att, energy_eps=eps)
        _, m_stf_tiny, _, _ = stf_autocorrelation(rx_tiny, energy_eps=eps)
        _, m_ltf_nom = ltf_cross_correlation(rx_nom, energy_eps=eps)
        nom_peaks[eps] = (float(np.max(m_stf_nom)), float(np.max(m_ltf_nom)))
        att_peaks[eps] = float(np.max(m_stf_att))
        tiny_peaks[eps] = float(np.max(m_stf_tiny))

    # Too-large energy_eps=1.0 suppresses even the nominal packet (E1 ~ 0.406 < 1.0)!
    assert nom_peaks[1.0] == (0.0, 0.0)
    # 1e-12 preserves both nominal and -40 dB packets while zeroing 1e-7 (-140 dB) residual
    assert nom_peaks[1e-12][0] > 0.999 and nom_peaks[1e-12][1] > 0.999
    assert att_peaks[1e-12] > 0.999
    assert tiny_peaks[1e-12] == 0.0
    assert tiny_peaks[1e-18] > 0.999  # 1e-18 is too permissive for numerical noise floor


def test_sweep_integrated_cp_offset_backoff_under_nlos_multipath():
    """Matched `cp_offset=8..12` backoff rescues late-locked NLOS multipath where `0` & `16` fail."""
    payload = b"CP-OFFSET-BACKOFF-54MBPS-" * 4
    pkt = generate_packet(payload, rate_mbps=54, scrambler_seed=0b1010110)

    # Weak Tap 0 (|0.45|^2/|0.80|^2 = 0.316 < 0.40) -> LTF first_peak(0.4) locks +4 samples late!
    # Total delay spread D = 8 samples -> valid ISI-free FFT window is [D - 4, N_CP - 4] = [4, 12].
    taps = np.array(
        [0.45, 0.05, 0.05, 0.05, 0.80, 0.30, 0.25, 0.20, 0.15], dtype=np.complex128
    )
    taps /= np.linalg.norm(taps)
    pkt_mp = apply_multipath(pkt, taps)
    p_sig = float(np.mean(np.abs(pkt_mp) ** 2))
    rx_base = apply_cfo(
        apply_timing_offset(pkt_mp, leading_zeros=160, trailing_zeros=100),
        cfo_hz=200_000.0,
    )

    tx_bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")
    offsets = (0, 4, 8, 12, 14, 16)
    ber_by_off = {}

    for cp_off in offsets:
        errs = 0
        n_trials = 10
        for trial in range(n_trials):
            rx = apply_awgn(
                rx_base, snr_db=26.0, rng=np.random.default_rng(4000 + trial), signal_power=p_sig
            )
            res = receive_packet(rx, cp_offset=cp_off)
            if res.signal_valid and res.psdu is not None and len(res.psdu) == len(payload):
                rx_bits = np.unpackbits(np.frombuffer(res.psdu, dtype=np.uint8), bitorder="little")
                errs += int(np.sum(tx_bits != rx_bits))
            else:
                errs += len(tx_bits) // 2
        ber_by_off[cp_off] = errs / (n_trials * len(tx_bits))

    # Both edges fail (0 hits previous-symbol post-cursor ISI; 16 hits next-symbol pre-cursor ISI)
    assert ber_by_off[0] > 0.03
    assert ber_by_off[16] > 0.10
    # Matched early backoff cp_offset in {8, 12} lands inside the ISI-free plateau
    assert ber_by_off[12] < 0.01
    assert ber_by_off[8] < 0.01


def test_sweep_integrated_equalizer_pilot_weights_and_viterbi_modes():
    """Compare ZF/MMSE x Soft/Hard modes in `receive_packet` and MRC vs uniform pilot tracking."""
    payload = b"MODE-SWEEP-ZF-MMSE-SOFT-HARD-" * 2
    pkt = generate_packet(payload, rate_mbps=24)
    h_notch = np.array([1.0, -0.92], dtype=np.complex128)
    h_notch /= np.linalg.norm(h_notch)
    pkt_mp = apply_multipath(pkt, h_notch)
    p_sig = float(np.mean(np.abs(pkt_mp) ** 2))
    rx_base = apply_cfo(
        apply_timing_offset(pkt_mp, leading_zeros=150, trailing_zeros=100),
        cfo_hz=180_000.0,
    )
    tx_bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")

    modes = (("zf", True), ("mmse", True), ("mmse", False), ("zf", False))
    ber = {}
    for eq_mode, soft_v in modes:
        errs = 0
        n_trials = 20
        for trial in range(n_trials):
            rx = apply_awgn(
                rx_base, snr_db=14.0, rng=np.random.default_rng(5000 + trial), signal_power=p_sig
            )
            res = receive_packet(rx, equalizer=eq_mode, soft_viterbi=soft_v)
            if res.signal_valid and res.psdu is not None and len(res.psdu) == len(payload):
                rx_bits = np.unpackbits(np.frombuffer(res.psdu, dtype=np.uint8), bitorder="little")
                errs += int(np.sum(tx_bits != rx_bits))
            else:
                errs += len(tx_bits) // 2
        ber[(eq_mode, soft_v)] = errs / (n_trials * len(tx_bits))

    # CSI-weighted Soft Viterbi (ZF or MMSE) strictly beats Hard Viterbi under spectral notch
    assert ber[("zf", True)] < ber[("zf", False)]
    assert ber[("mmse", True)] < ber[("mmse", False)]

    # Verify MRC pilot weights |H_p|^2 improve CPE tracking over uniform weights under faded pilot
    h_fade = np.array([0.08, 1.0, 1.0, 1.0], dtype=np.complex128)
    p_ref = PILOT_POLARITY_SEQ[1] * PILOT_BASE
    dummy_data = np.ones(48, dtype=np.complex128)
    rng = np.random.default_rng(91)
    err_unif, err_mrc = [], []
    for _ in range(150):
        noise = 0.12 * (rng.standard_normal(4) + 1j * rng.standard_normal(4)) / np.sqrt(2.0)
        eq_p = (h_fade * p_ref * np.exp(1j * 0.35) + noise) / h_fade
        _, phi_u = track_pilot_phase(dummy_data, eq_p, symbol_index=1, pilot_weights=None)
        _, phi_w = track_pilot_phase(
            dummy_data, eq_p, symbol_index=1, pilot_weights=np.abs(h_fade) ** 2
        )
        err_unif.append((phi_u - 0.35) ** 2)
        err_mrc.append((phi_w - 0.35) ** 2)
    assert np.sqrt(np.mean(err_mrc)) < 0.5 * np.sqrt(np.mean(err_unif))
