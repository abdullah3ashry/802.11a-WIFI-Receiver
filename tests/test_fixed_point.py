"""
Comparative verification tests for Phase III Fixed-Point (`Qm.n`) implementation
(`src/ofdm/fixed_point.py`) vs. Floating-Point reference (`src/ofdm/sync.py`,
`src/ofdm/receiver.py`). Reference: CIE 478 Project Specification, Section 6.
"""

import numpy as np
import pytest
from ofdm.channel import apply_awgn, apply_cfo, apply_gain, apply_multipath, apply_timing_offset
from ofdm.constants import FS, N_GI2, N_LTF_SYM
from ofdm.fixed_point import (
    FixedPointConfig,
    QFormat,
    QuantStats,
    acquire_ltf_timing_fixed,
    compensate_cfo_fixed,
    cp_correlation_fixed,
    detect_packet_fixed,
    estimate_coarse_cfo_fixed,
    estimate_cp_symbol_timing_fixed,
    estimate_fine_cfo_fixed,
    ltf_cross_correlation_fixed,
    quantize,
    receive_packet_fixed,
    stf_autocorrelation_fixed,
)
from ofdm.preamble import generate_preamble
from ofdm.receiver import receive_packet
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
from ofdm.tx import generate_packet


def test_qformat_sqnr_rounding_bias_and_overflow_handling():
    """Verify Qm.n +6.02 dB/bit SQNR slope, rounding bias, and saturate vs wrap behavior."""
    rng = np.random.default_rng(601)
    x = rng.uniform(-0.85, 0.85, size=20_000)
    sig_power = float(np.mean(x ** 2))

    # 1. SQNR grows ~6.02 dB per fractional bit (n = 4, 8, 12, 14)
    sqnrs = {}
    for n_frac in (4, 8, 12, 14):
        fmt = QFormat(2, n_frac, rounding="round", overflow="saturate")
        xq = quantize(x, fmt)
        err = xq - x
        assert np.max(np.abs(err)) <= 0.5 * fmt.lsb + 1e-12
        assert abs(float(np.mean(err))) < 0.02 * fmt.lsb
        sqnrs[n_frac] = 10.0 * np.log10(sig_power / float(np.mean(err ** 2)))

    assert 22.0 < sqnrs[8] - sqnrs[4] < 26.0
    assert 22.0 < sqnrs[12] - sqnrs[8] < 26.0

    # 2. Truncation introduces -LSB/2 DC bias and ~6 dB worse MSE than rounding
    fmt_trunc = QFormat(2, 6, rounding="trunc", overflow="saturate")
    fmt_round = QFormat(2, 6, rounding="round", overflow="saturate")
    e_trunc = quantize(x, fmt_trunc) - x
    e_round = quantize(x, fmt_round) - x
    assert abs(float(np.mean(e_trunc)) + 0.5 * fmt_trunc.lsb) < 0.05 * fmt_trunc.lsb
    assert float(np.mean(e_round ** 2)) < 0.35 * float(np.mean(e_trunc ** 2))

    # 3. Overflow: saturate clamps cleanly vs two's-complement wrap sign inversion
    fmt_sat = QFormat(2, 6, overflow="saturate")  # [-2.0, +1.984375]
    fmt_wrap = QFormat(2, 6, overflow="wrap")
    stats_sat = QuantStats()
    stats_wrap = QuantStats()
    probe = np.array([2.25, -2.25, 0.5], dtype=np.float64)
    out_sat = quantize(probe, fmt_sat, stats=stats_sat)
    out_wrap = quantize(probe, fmt_wrap, stats=stats_wrap)

    assert stats_sat.overflow_count == 2 and stats_sat.total_elements == 3
    assert stats_wrap.overflow_count == 2 and stats_wrap.total_elements == 3
    assert out_sat[0] == fmt_sat.max_val and out_sat[1] == fmt_sat.min_val
    assert out_wrap[0] < 0.0  # +2.25 wraps modulo 4.0 to -1.75!
    assert np.isclose(out_wrap[0], -1.75)

    # Validation checks
    with pytest.raises(ValueError):
        QFormat(0, 8)
    with pytest.raises(ValueError):
        QFormat(2, 8, rounding="ceil")
    with pytest.raises(ValueError):
        QFormat(2, 8, overflow="clip")
    with pytest.raises(ValueError):
        FixedPointConfig.from_word_length(3)


def test_fixed_point_numerical_range_overflow_and_agc_interaction():
    """Verify accumulator guard bits, Q3 vs Q2 phase range, and pre-ADC AGC rescue."""
    pkt = generate_packet(b"FIXED-POINT-RANGE-CHECK-" * 2, rate_mbps=54)
    d0 = 160
    rx_nom = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80)

    # 1. Under-allocated accumulator integer width (Q4.6 -> [-8, +8)) overflows on 64-tap LTF MAC,
    # whereas default W=10 Q10.8 (8 guard bits) has 0 accumulator overflows
    cfg_tight_acc = FixedPointConfig(
        sample_fmt=QFormat(2, 8),
        acc_fmt=QFormat(4, 6, overflow="wrap"),
    )
    cfg_ok = FixedPointConfig()
    stats_tight: dict[str, QuantStats] = {}
    stats_ok: dict[str, QuantStats] = {}
    ltf_cross_correlation_fixed(apply_gain(rx_nom, 3.0), config=cfg_tight_acc, stats=stats_tight)
    ltf_cross_correlation_fixed(apply_gain(rx_nom, 3.0), config=cfg_ok, stats=stats_ok)
    assert stats_tight["acc"].overflow_count > 0
    assert stats_ok["acc"].overflow_count == 0

    # 2. Phase format range: Q2.8 ([-2, +2) rad) clips +550 kHz coarse CFO (2.76 rad -> 2.0 rad = 398 kHz),
    # whereas Q3.7 (W=10 default) and Q3.13 (W=16) cover (-pi, +pi] with 0 phase clipping
    # Scale to nominal -12 dBFS ADC level (1.6x, RMS ~ 0.25) so 10-bit Q2.8 products use full dynamic range
    rx_550 = apply_cfo(apply_gain(rx_nom, 1.6), cfo_hz=550_000.0)
    cfg_q2_phase = FixedPointConfig(phase_fmt=QFormat(2, 8, overflow="saturate"))
    st_q2: dict[str, QuantStats] = {}
    p_stf, _, _, _ = stf_autocorrelation_fixed(rx_550, config=cfg_q2_phase, stats=st_q2)
    _, st_idx, _ = detect_packet_fixed(rx_550, config=cfg_q2_phase)
    assert st_idx is not None
    cfo_q2 = estimate_coarse_cfo_fixed(p_stf, st_idx, config=cfg_q2_phase, stats=st_q2)
    cfo_q3_w10 = estimate_coarse_cfo_fixed(p_stf, st_idx, config=cfg_ok)
    p_stf_16, _, _, _ = stf_autocorrelation_fixed(rx_550, config=FixedPointConfig.from_word_length(16))
    cfo_q3_w16 = estimate_coarse_cfo_fixed(p_stf_16, st_idx, config=FixedPointConfig.from_word_length(16))
    assert st_q2["phase"].overflow_count == 1
    assert abs(cfo_q2 - 397_887.0) < 2_000.0
    assert abs(cfo_q3_w10 - 550_000.0) < 4_000.0
    assert abs(cfo_q3_w16 - 550_000.0) < 150.0

    # 3. 10-bit fixed-point receiver under +20 dB saturation and -36 dB underflow:
    # Without AGC, +20 dB saturates/wraps ADC and -36 dB starves in 10-bit LSBs (64-QAM fails);
    # with pre-ADC AGC, both recover 100% of bits with 0 ADC overflows!
    cfg_10_wrap = FixedPointConfig.from_word_length(10, overflow="wrap")
    cfg_10_sat = FixedPointConfig.from_word_length(10, overflow="saturate")

    rx_loud = apply_timing_offset(apply_gain(pkt, 10.0), leading_zeros=d0, trailing_zeros=80)
    res_loud_no_agc, st_loud_no_agc = receive_packet_fixed(
        rx_loud, config=cfg_10_wrap, enable_agc=False, return_stats=True
    )
    res_loud_agc, st_loud_agc = receive_packet_fixed(
        rx_loud, config=cfg_10_wrap, enable_agc=True, return_stats=True
    )
    assert st_loud_no_agc["adc"].overflow_count > 0
    assert res_loud_no_agc.psdu != b"FIXED-POINT-RANGE-CHECK-" * 2
    assert st_loud_agc["adc"].overflow_count == 0
    assert res_loud_agc.psdu == b"FIXED-POINT-RANGE-CHECK-" * 2

    rx_weak = apply_timing_offset(apply_gain(pkt, 10.0 ** (-36.0 / 20.0)), leading_zeros=d0, trailing_zeros=80)
    res_weak_no_agc = receive_packet_fixed(rx_weak, config=cfg_10_sat, enable_agc=False)
    res_weak_agc = receive_packet_fixed(rx_weak, config=cfg_10_sat, enable_agc=True)
    assert res_weak_no_agc.psdu != b"FIXED-POINT-RANGE-CHECK-" * 2
    assert res_weak_agc.psdu == b"FIXED-POINT-RANGE-CHECK-" * 2


def test_fixed_point_sync_detection_and_timing_vs_floating_point():
    """Compare fixed-point vs float STF/LTF/CP metrics & timing across W in {6, 8, 10, 12, 16}."""
    pkt = generate_packet(b"SYNC-FIXED-VS-FLOAT-" * 2, rate_mbps=12)
    taps = np.array([0.82, 0.42 * np.exp(-0.7j), 0.25 * np.exp(1.1j), 0.12])
    taps /= np.linalg.norm(taps)
    pkt_mp = apply_multipath(pkt, taps)
    p_sig = float(np.mean(np.abs(pkt_mp) ** 2))
    d0 = 160
    t1_true = d0 + 160 + N_GI2
    rx = apply_awgn(
        apply_timing_offset(pkt_mp, leading_zeros=d0, trailing_zeros=80),
        snr_db=15.0,
        rng=np.random.default_rng(603),
        signal_power=p_sig,
    )

    _, m_stf_fl, _, _ = stf_autocorrelation(rx)
    det_fl, st_fl, _ = detect_packet(rx)
    _, m_ltf_fl = ltf_cross_correlation(rx)
    t1_fl, t2_fl, _ = acquire_ltf_timing(rx, search_start=d0 + 100, search_end=d0 + 280)
    _, m_cp_fl = cp_correlation(rx)
    cp_fl, _ = estimate_cp_symbol_timing(rx, num_symbols=6, search_start=d0 + 290, search_end=d0 + 350)
    assert det_fl is True and t1_fl == t1_true and t2_fl == t1_true + N_LTF_SYM and cp_fl == d0 + 320

    stf_maes = {}
    ltf_maes = {}
    cp_maes = {}
    for w in (6, 8, 10, 12, 16):
        cfg = FixedPointConfig.from_word_length(w)
        _, m_stf_fx, _, _ = stf_autocorrelation_fixed(rx, config=cfg)
        det_fx, st_fx, _ = detect_packet_fixed(rx, config=cfg)
        _, m_ltf_fx = ltf_cross_correlation_fixed(rx, config=cfg)
        t1_fx, t2_fx, _ = acquire_ltf_timing_fixed(
            rx, config=cfg, search_start=d0 + 100, search_end=d0 + 280
        )
        _, m_cp_fx = cp_correlation_fixed(rx, config=cfg)
        cp_fx, _ = estimate_cp_symbol_timing_fixed(
            rx, config=cfg, num_symbols=6, search_start=d0 + 290, search_end=d0 + 350
        )
        stf_maes[w] = float(np.mean(np.abs(m_stf_fx - m_stf_fl)))
        ltf_maes[w] = float(np.mean(np.abs(m_ltf_fx - m_ltf_fl)))
        cp_maes[w] = float(np.mean(np.abs(m_cp_fx - m_cp_fl)))
        if w >= 10:
            assert cp_maes[w] < 0.05
            assert det_fx is True and abs(st_fx - st_fl) <= 2
            assert t1_fx == t1_fl and t2_fx == t2_fl
            assert cp_fx == cp_fl
        if w == 16:
            assert st_fx == st_fl

    assert stf_maes[16] < stf_maes[10] < stf_maes[6]
    assert ltf_maes[16] < ltf_maes[10] < ltf_maes[6]
    assert cp_maes[16] < cp_maes[10] < cp_maes[6]
    assert stf_maes[16] < 1e-3 and ltf_maes[16] < 1e-4 and cp_maes[16] < 1e-3


def test_fixed_point_cfo_estimation_and_nco_lut_vs_floating_point():
    """Verify fixed-point coarse/fine CFO & NCO LUT accuracy vs floating-point."""
    pre = generate_preamble()
    d0 = 120
    t1_true = d0 + 160 + N_GI2
    rx_base = apply_timing_offset(pre, leading_zeros=d0, trailing_zeros=60)
    cfg10 = FixedPointConfig()  # W=10 selected default
    cfg16 = FixedPointConfig.from_word_length(16)

    # 1. Coarse & Fine CFO parity vs float across wide range (both W=10 @ -12 dBFS & W=16)
    rx_base_agc = apply_gain(rx_base, 1.6)
    for cfo_hz in (-590_000.0, -240_000.0, 0.0, 250_000.0, 580_000.0):
        rx_16 = apply_cfo(rx_base, cfo_hz=cfo_hz, fs=FS)
        rx_10 = apply_cfo(rx_base_agc, cfo_hz=cfo_hz, fs=FS)
        p_fl, _, _, _ = stf_autocorrelation(rx_16)
        _, st_fl, _ = detect_packet(rx_16)
        assert st_fl is not None
        c_fl = estimate_coarse_cfo(p_fl, st_fl)
        f_fl = estimate_fine_cfo(compensate_cfo(rx_16, c_fl), t1_idx=t1_true)

        for rx_in, cfg, c_tol, tot_tol in (
            (rx_10, cfg10, 4_000.0, 1_000.0),
            (rx_16, cfg16, 350.0, 150.0),
        ):
            p_fx, _, _, _ = stf_autocorrelation_fixed(rx_in, config=cfg)
            _, st_fx, _ = detect_packet_fixed(rx_in, config=cfg)
            assert st_fx is not None
            c_fx = estimate_coarse_cfo_fixed(p_fx, st_fx, config=cfg)
            assert abs(c_fx - c_fl) < c_tol
            rx_c_fx = compensate_cfo_fixed(rx_in, c_fx, config=cfg)
            f_fx = estimate_fine_cfo_fixed(rx_c_fx, t1_idx=t1_true, config=cfg)
            assert abs((c_fx + f_fx) - (c_fl + f_fl)) < tot_tol

    # 2. NCO LUT bit-width sweep: isolate LUT width at W=16, plus check W=10 default NCO
    cfo_test = 240_000.0
    rx_cfo = apply_cfo(rx_base, cfo_hz=cfo_test)
    ref_fl = compensate_cfo(rx_cfo, cfo_test)

    nco_rmses = {}
    for lut_b in (5, 7, 10, 12):
        cfg_lut = FixedPointConfig.from_word_length(16, nco_fcw_bits=20, nco_lut_bits=lut_b)
        out_fx = compensate_cfo_fixed(rx_cfo, cfo_test, config=cfg_lut)
        nco_rmses[lut_b] = float(np.sqrt(np.mean(np.abs(out_fx[d0 : d0 + 320] - ref_fl[d0 : d0 + 320]) ** 2)))
    assert nco_rmses[12] < nco_rmses[10] < nco_rmses[7] < nco_rmses[5]
    assert nco_rmses[10] < 1e-3  # < -60 dB RMS relative error at 10-bit LUT

    out_fx_w10 = compensate_cfo_fixed(rx_cfo, cfo_test, config=cfg10)
    nco_rms_w10 = float(np.sqrt(np.mean(np.abs(out_fx_w10[d0 : d0 + 320] - ref_fl[d0 : d0 + 320]) ** 2)))
    assert nco_rms_w10 < 3.5e-3

    # 3. Direct trig NCO (nco_lut_bits=None) + FCW precision check (isolated at W=16)
    cfg_fcw12 = FixedPointConfig.from_word_length(16, nco_fcw_bits=12, nco_lut_bits=None)
    cfg_fcw20 = FixedPointConfig.from_word_length(16, nco_fcw_bits=20, nco_lut_bits=None)
    rx_small = apply_cfo(rx_base, cfo_hz=2_441.0)
    res_12 = estimate_fine_cfo_fixed(
        compensate_cfo_fixed(rx_small, 2_441.0, config=cfg_fcw12), t1_idx=t1_true, config=cfg_fcw12
    )
    res_20 = estimate_fine_cfo_fixed(
        compensate_cfo_fixed(rx_small, 2_441.0, config=cfg_fcw20), t1_idx=t1_true, config=cfg_fcw20
    )
    assert abs(res_20) < abs(res_12)
    assert abs(res_20) < 100.0


def test_fixed_point_receiver_all_7_system_tests_parity_with_float():
    """Verify W=10 (selected default) and W=16 fixed-point receivers match float across all 7 §5.1 tests."""
    payload = b"CIE478-PHASE3-FIXED-VS-FLOAT-PARITY!"
    pkt = generate_packet(payload, rate_mbps=24, scrambler_seed=0b1011011)
    p_flat = float(np.mean(np.abs(pkt) ** 2))
    taps = np.array([0.82, 0.42 * np.exp(-0.8j), 0.28 * np.exp(1.2j), 0.14])
    taps /= np.linalg.norm(taps)
    pkt_mp = apply_multipath(pkt, taps)
    p_mp = float(np.mean(np.abs(pkt_mp) ** 2))

    scenarios = [
        ("T1_ideal", pkt),
        ("T2_awgn_15dB", apply_awgn(pkt, 15.0, rng=np.random.default_rng(71), signal_power=p_flat)),
        ("T3_timing_250", apply_timing_offset(pkt, leading_zeros=250, trailing_zeros=100)),
        ("T4_cfo_+250k", apply_cfo(pkt, cfo_hz=250_000.0, phase_rad=0.5)),
        (
            "T5_timing_cfo",
            apply_cfo(apply_timing_offset(pkt, leading_zeros=195, trailing_zeros=100), -280_000.0, phase_rad=0.5),
        ),
        (
            "T6a_comb_awgn",
            apply_awgn(
                apply_cfo(apply_timing_offset(pkt, leading_zeros=220, trailing_zeros=100), 240_000.0, phase_rad=0.4),
                15.0,
                rng=np.random.default_rng(72),
                signal_power=p_flat,
            ),
        ),
        (
            "T6b_comb_mp",
            apply_awgn(
                apply_cfo(apply_timing_offset(pkt_mp, leading_zeros=220, trailing_zeros=100), 240_000.0, phase_rad=-0.5),
                18.0,
                rng=np.random.default_rng(73),
                signal_power=p_mp,
            ),
        ),
        (
            "T7_near_bound_+590k",
            apply_awgn(
                apply_cfo(apply_timing_offset(pkt, leading_zeros=180, trailing_zeros=100), 590_000.0, phase_rad=0.3),
                18.0,
                rng=np.random.default_rng(74),
                signal_power=p_flat,
            ),
        ),
    ]

    cfg10 = FixedPointConfig()  # W=10 selected default
    cfg16 = FixedPointConfig.from_word_length(16)
    for name, rx in scenarios:
        res_fl = receive_packet(rx)
        assert res_fl.psdu == payload, f"float failed {name}"
        for label, cfg, cfo_tol in (("W10", cfg10, 300.0), ("W16", cfg16, 150.0)):
            res_fx, stats = receive_packet_fixed(rx, config=cfg, return_stats=True)
            assert res_fx.psdu == payload, f"fixed {label} failed {name}"
            assert res_fx.t1_idx == res_fl.t1_idx, f"t1 mismatch on {name} ({label})"
            assert res_fx.cp_sym_start_idx == res_fl.cp_sym_start_idx, f"cp mismatch on {name} ({label})"
            assert res_fx.total_cfo_hz is not None and res_fl.total_cfo_hz is not None
            assert abs(res_fx.total_cfo_hz - res_fl.total_cfo_hz) < cfo_tol, f"cfo diff on {name} ({label})"
            for key in ("adc", "acc", "phase", "llr"):
                assert stats[key].overflow_count == 0, f"{key} overflow on {name} ({label})"

    # Verify +660 kHz wrap-around limitation behaves identically in fixed-point
    rx_over = apply_cfo(apply_timing_offset(pkt, leading_zeros=180, trailing_zeros=100), 660_000.0)
    res_over_fx = receive_packet_fixed(rx_over, config=cfg10)
    assert res_over_fx.detected is True
    assert res_over_fx.coarse_cfo_hz is not None and res_over_fx.coarse_cfo_hz < -500_000.0
    assert res_over_fx.psdu != payload


def test_fixed_point_vs_floating_point_ber_across_word_lengths_and_rounding():
    """Compare float vs fixed-point BER across W in {6, 8, 10, 12, 16} and round vs trunc."""
    rng = np.random.default_rng(606)
    payload_len = 64
    n_pkts = 10
    d0 = 150
    cfo_hz = 240_000.0

    def _run_ber(rate_mbps: int, snr_db: float, cfg: FixedPointConfig | None) -> float:
        errs = 0
        total_bits = n_pkts * payload_len * 8
        for idx in range(n_pkts):
            local_rng = np.random.default_rng(8000 + rate_mbps * 100 + idx)
            pay = local_rng.bytes(payload_len)
            pkt = generate_packet(pay, rate_mbps=rate_mbps, scrambler_seed=int(local_rng.integers(1, 128)))
            p_sig = float(np.mean(np.abs(pkt) ** 2))
            rx = apply_cfo(apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80), cfo_hz, phase_rad=0.4)
            rx = apply_awgn(rx, snr_db=snr_db, rng=local_rng, signal_power=p_sig)
            res = receive_packet(rx) if cfg is None else receive_packet_fixed(rx, config=cfg)
            if res.signal_valid and res.psdu is not None and len(res.psdu) == payload_len:
                a = np.frombuffer(pay, dtype=np.uint8)
                b = np.frombuffer(res.psdu, dtype=np.uint8)
                errs += int(np.unpackbits(np.bitwise_xor(a, b)).sum())
            else:
                errs += (payload_len * 8) // 2
        return errs / total_bits

    # 1. 54 Mbps (64-QAM R=3/4) @ 20 dB: W=6 fails severely, W=10..16 matches float (0 errors)
    ber_54_fl = _run_ber(54, 20.0, None)
    ber_54_w6 = _run_ber(54, 20.0, FixedPointConfig.from_word_length(6))
    ber_54_w8 = _run_ber(54, 20.0, FixedPointConfig.from_word_length(8))
    ber_54_w10 = _run_ber(54, 20.0, FixedPointConfig())
    ber_54_w12 = _run_ber(54, 20.0, FixedPointConfig.from_word_length(12))
    ber_54_w16 = _run_ber(54, 20.0, FixedPointConfig.from_word_length(16))

    assert ber_54_fl == 0.0
    assert ber_54_w6 > 0.15
    assert ber_54_w10 == 0.0
    assert ber_54_w12 == 0.0
    assert ber_54_w16 == 0.0
    assert ber_54_w6 >= ber_54_w8 >= ber_54_w16

    # 2. 12 Mbps (QPSK R=1/2) @ 6 dB: W=16 tracks float closely; trunc at W=7 hurts vs round
    ber_12_fl = _run_ber(12, 6.0, None)
    ber_12_w16 = _run_ber(12, 6.0, FixedPointConfig.from_word_length(16))
    ber_12_w7_rnd = _run_ber(12, 6.0, FixedPointConfig.from_word_length(7, rounding="round"))
    ber_12_w7_trn = _run_ber(12, 6.0, FixedPointConfig.from_word_length(7, rounding="trunc"))
    assert abs(ber_12_w16 - ber_12_fl) <= 0.002
    assert ber_12_w7_rnd <= ber_12_w7_trn
