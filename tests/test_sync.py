"""
Independent unit tests for synchronization front-end (Phase I Tasks 1 & 2).
Covers STF detection (zero/low-energy safety, CFO invariance, noiseless plateau,
AWGN SNR progression, noise-only P_FA, parameter sweeps) and Coarse CFO estimation
& NCO compensation (sign/magnitude, near-boundary, wrap-around, AWGN, avg_len gain).
"""

import numpy as np
import pytest
from ofdm.channel import apply_awgn, apply_cfo, apply_gain, apply_multipath, apply_timing_offset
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
    subcarriers_to_ifft_bins,
)
from ofdm.preamble import generate_ltf, generate_preamble, generate_stf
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


def test_stf_autocorrelation_zero_low_energy_and_cfo_invariance():
    # 1. All-zeros input produces exact zeros with no NaN/Inf
    zeros = np.zeros(200, dtype=np.complex128)
    p_z, m_z, e1_z, e2_z = stf_autocorrelation(zeros, window_len=32)
    assert len(m_z) == 200 - 32 - N_STF_PERIOD + 1
    assert not np.any(np.isnan(m_z)) and not np.any(np.isinf(m_z))
    np.testing.assert_array_equal(m_z, 0.0)
    np.testing.assert_array_equal(e1_z, 0.0)
    np.testing.assert_array_equal(e2_z, 0.0)

    # 2. Ultra-low energy below energy_eps=1e-12 is safely suppressed
    preamble = generate_preamble()
    tiny = 1e-9 * preamble
    _, m_tiny, _, _ = stf_autocorrelation(tiny, window_len=32, energy_eps=1e-12)
    np.testing.assert_array_equal(m_tiny, 0.0)

    # 3. Noiseless preamble with idle padding: exact 113-sample plateau [120, 233)
    d0 = 120
    rx = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=60)
    _, m, _, _ = stf_autocorrelation(rx, window_len=32)
    # Leading-zero window ends at d + 32 + 16 - 1 < 120 -> d <= 72
    np.testing.assert_array_equal(m[:73], 0.0)
    np.testing.assert_allclose(m[d0 : d0 + 113], 1.0, atol=1e-12)

    # 4. CFO invariance of |M(d)| and expected phase slope in P(d)
    for cfo_hz in (250_000.0, -400_000.0):
        rx_cfo = apply_cfo(rx, cfo_hz=cfo_hz, fs=FS)
        p_cfo, m_cfo, _, _ = stf_autocorrelation(rx_cfo, window_len=32)
        np.testing.assert_allclose(m_cfo[d0 : d0 + 113], 1.0, atol=1e-12)
        expected_angle = 2.0 * np.pi * cfo_hz * N_STF_PERIOD / FS
        np.testing.assert_allclose(np.angle(p_cfo[d0 : d0 + 113]), expected_angle, atol=1e-12)

    # 5. Input validation
    with pytest.raises(ValueError):
        stf_autocorrelation(np.zeros((2, 100), dtype=np.complex128))
    with pytest.raises(ValueError):
        stf_autocorrelation(zeros, window_len=0)
    with pytest.raises(ValueError):
        stf_autocorrelation(zeros, lag=0)
    with pytest.raises(ValueError):
        stf_autocorrelation(np.zeros(40, dtype=np.complex128), window_len=32)


def test_detect_packet_noiseless_and_short_burst_rejection():
    pkt = generate_packet(b"CIE478-SYNC-TEST", rate_mbps=6)
    d0 = 150
    rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80)

    # Verify default parameters (L=32, threshold=0.4, min_plateau=16)
    detected, start_idx, metric = detect_packet(rx)
    assert detected is True
    assert start_idx is not None
    # On the rising edge into STF, start_idx lies in [d0 - L, d0]
    assert d0 - 32 <= start_idx <= d0
    np.testing.assert_allclose(metric[d0 : d0 + 113], 1.0, atol=1e-12)

    # A short 30-sample periodic burst embedded in random background triggers a
    # single-sample peak (min_plateau=1) but is rejected by plateau confirmation (min_plateau=16)
    rng = np.random.default_rng(7)
    stf = generate_stf()
    bg = (rng.standard_normal(260) + 1j * rng.standard_normal(260)) / np.sqrt(2.0) * np.sqrt(
        float(np.mean(np.abs(stf) ** 2))
    )
    bg[100:130] = stf[:30]
    det_peak, _, _ = detect_packet(bg, window_len=32, threshold=0.4, min_plateau=1)
    detected_short, start_short, _ = detect_packet(
        bg, window_len=32, threshold=0.4, min_plateau=16
    )
    assert det_peak is True
    assert detected_short is False
    assert start_short is None

    # Input validation
    with pytest.raises(ValueError):
        detect_packet(rx, threshold=0.0)
    with pytest.raises(ValueError):
        detect_packet(rx, threshold=1.0)
    with pytest.raises(ValueError):
        detect_packet(rx, min_plateau=0)
    with pytest.raises(ValueError):
        detect_packet(rx, lag=0)


def test_detect_packet_awgn_snr_progression():
    pkt = generate_packet(b"CIE478-AWGN-SYNC", rate_mbps=12)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 120
    clean = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80)

    rng = np.random.default_rng(123)
    n_trials = 30
    snrs = (20.0, 10.0, 5.0, 0.0, -5.0)
    pd_by_snr: dict[float, float] = {}

    for snr_db in snrs:
        valid_hits = 0
        for _ in range(n_trials):
            rx = apply_awgn(clean, snr_db=snr_db, rng=rng, signal_power=p_sig)
            detected, start_idx, _ = detect_packet(
                rx, window_len=32, threshold=0.4, min_plateau=16
            )
            if detected and start_idx is not None and (d0 - 32 <= start_idx <= d0 + 80):
                valid_hits += 1
        pd_by_snr[snr_db] = valid_hits / n_trials

    assert pd_by_snr[20.0] == 1.0
    assert pd_by_snr[10.0] == 1.0
    assert pd_by_snr[5.0] >= 0.85
    assert pd_by_snr[20.0] >= pd_by_snr[5.0] >= pd_by_snr[-5.0]


def test_detect_packet_noise_only_false_alarm():
    rng = np.random.default_rng(456)
    n_frames = 200
    frame_len = 400
    false_alarms = 0
    metric_means = []

    for _ in range(n_frames):
        noise = (
            rng.standard_normal(frame_len) + 1j * rng.standard_normal(frame_len)
        ) / np.sqrt(2.0)
        detected, start_idx, metric = detect_packet(
            noise, window_len=32, threshold=0.4, min_plateau=16
        )
        metric_means.append(float(np.mean(metric)))
        if detected:
            assert start_idx is not None
            false_alarms += 1

    p_fa = false_alarms / n_frames
    assert p_fa == 0.0
    # Under complex AWGN, E[M(d)] = 1 / L = 1 / 32 = 0.03125
    assert abs(float(np.mean(metric_means)) - (1.0 / 32.0)) < 0.003


def test_stf_parameter_sweeps():
    preamble = generate_preamble()
    p_sig = float(np.mean(np.abs(preamble) ** 2))
    d0 = 120
    clean = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=60)
    rng = np.random.default_rng(789)

    # 1. Sweep window_len L in {16, 32, 48, 64}
    noise_sample = (
        rng.standard_normal(4000) + 1j * rng.standard_normal(4000)
    ) / np.sqrt(2.0)
    noise_means = []
    noisy_10db = apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig)

    for win_len in (16, 32, 48, 64):
        _, m_clean, _, _ = stf_autocorrelation(clean, window_len=win_len)
        plateau_width = int(np.sum(m_clean > 0.999))
        assert plateau_width == 160 - N_STF_PERIOD - win_len + 1

        _, m_noise, _, _ = stf_autocorrelation(noise_sample, window_len=win_len)
        noise_means.append(float(np.mean(m_noise)))

        det, s_idx, _ = detect_packet(
            noisy_10db, window_len=win_len, threshold=0.5, min_plateau=16
        )
        assert det is True and s_idx is not None and (d0 - win_len <= s_idx <= d0 + 60)

    # Noise floor E[M] = 1/L strictly decreases with L
    assert noise_means[0] > noise_means[1] > noise_means[2] > noise_means[3]

    # 2. Sweep threshold gamma in {0.20, 0.35, 0.50, 0.65, 0.80}
    n_trials = 30
    noisy_2db_metrics = [
        stf_autocorrelation(
            apply_awgn(clean, snr_db=2.0, rng=rng, signal_power=p_sig), window_len=32
        )[1]
        for _ in range(n_trials)
    ]
    pd_by_thresh = {}
    for thresh in (0.20, 0.35, 0.50, 0.65, 0.80):
        hits = 0
        for m in noisy_2db_metrics:
            # Check within STF region to separate genuine detection from premature noise triggers
            stf_region = m[d0 - 16 : d0 + 113]
            if any(
                np.all(stf_region[k : k + 16] >= thresh)
                for k in range(len(stf_region) - 16 + 1)
            ):
                hits += 1
        pd_by_thresh[thresh] = hits / n_trials

    assert pd_by_thresh[0.20] >= pd_by_thresh[0.50] >= pd_by_thresh[0.80]

    noise_frames = [
        (rng.standard_normal(300) + 1j * rng.standard_normal(300)) / np.sqrt(2.0)
        for _ in range(100)
    ]
    fa_thresh_low = sum(
        detect_packet(nf, window_len=32, threshold=0.20, min_plateau=1)[0]
        for nf in noise_frames
    )
    fa_thresh_mid = sum(
        detect_packet(nf, window_len=32, threshold=0.50, min_plateau=1)[0]
        for nf in noise_frames
    )
    assert fa_thresh_low > fa_thresh_mid

    # 3. Sweep min_plateau K in {1, 4, 8, 16, 32, 64}
    fa_k1 = sum(
        detect_packet(nf, window_len=32, threshold=0.22, min_plateau=1)[0]
        for nf in noise_frames
    )
    fa_k16 = sum(
        detect_packet(nf, window_len=32, threshold=0.22, min_plateau=16)[0]
        for nf in noise_frames
    )
    assert fa_k1 > fa_k16

    for k_plat in (1, 4, 8, 16, 32, 64):
        det_k, _, _ = detect_packet(
            noisy_10db, window_len=32, threshold=0.5, min_plateau=k_plat
        )
        assert det_k is True

    # Requiring more consecutive samples than the STF plateau + ramp fails cleanly
    det_too_long, s_too_long, _ = detect_packet(
        clean, window_len=32, threshold=0.5, min_plateau=150
    )
    assert det_too_long is False
    assert s_too_long is None


def test_coarse_cfo_noiseless_sign_magnitude_and_near_boundary():
    d0 = 120
    clean = apply_timing_offset(generate_preamble(), leading_zeros=d0, trailing_zeros=60)
    test_cfos = (
        0.0,
        50_000.0,
        -120_000.0,
        250_000.0,
        -400_000.0,
        600_000.0,
        -600_000.0,
        620_000.0,
        -620_000.0,
    )

    for cfo_hz in test_cfos:
        rx = apply_cfo(clean, cfo_hz=cfo_hz, fs=FS)
        p, _, _, _ = stf_autocorrelation(rx)
        detected, start_idx, _ = detect_packet(rx)
        assert detected is True and start_idx is not None

        est_32 = estimate_coarse_cfo(p, start_idx)
        est_1 = estimate_coarse_cfo(p, start_idx, avg_len=1)
        np.testing.assert_allclose(est_32, cfo_hz, atol=1e-6)
        np.testing.assert_allclose(est_1, cfo_hz, atol=1e-6)

    # All-zero autocorrelation input safely returns 0.0
    zeros_p = np.zeros(200, dtype=np.complex128)
    assert estimate_coarse_cfo(zeros_p, start_idx=0) == 0.0

    # Input validation
    with pytest.raises(ValueError):
        estimate_coarse_cfo(np.zeros((2, 100), dtype=np.complex128), start_idx=0)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=-1)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=0, offset=-1)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=0, avg_len=0)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=0, lag=0)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=0, fs=0.0)
    with pytest.raises(ValueError):
        estimate_coarse_cfo(zeros_p, start_idx=150, offset=32, avg_len=32)


def test_coarse_cfo_wrap_around_outside_unambiguous_range():
    d0 = 120
    clean = apply_timing_offset(generate_preamble(), leading_zeros=d0, trailing_zeros=60)
    # Unambiguous range is +-625 kHz; aliasing period is fs / N = 1,250,000 Hz
    out_of_range_cases = (
        (700_000.0, -550_000.0),
        (-700_000.0, 550_000.0),
        (800_000.0, -450_000.0),
        (-800_000.0, 450_000.0),
        (1_250_000.0, 0.0),
        (-1_250_000.0, 0.0),
    )

    for true_hz, expected_aliased_hz in out_of_range_cases:
        rx = apply_cfo(clean, cfo_hz=true_hz, fs=FS)
        p, _, _, _ = stf_autocorrelation(rx)
        detected, start_idx, _ = detect_packet(rx)
        assert detected is True and start_idx is not None
        est = estimate_coarse_cfo(p, start_idx)
        np.testing.assert_allclose(est, expected_aliased_hz, atol=1e-6)

    # Verify the physical consequence of wrap-around at +700 kHz:
    # STF periodicity masks the 1,250 kHz residual, leaving a +1,250 kHz phase slope
    rx_700 = apply_cfo(clean, cfo_hz=700_000.0, fs=FS)
    p_700, _, _, _ = stf_autocorrelation(rx_700)
    _, s_700, _ = detect_packet(rx_700)
    assert s_700 is not None
    cfo_hat_700 = estimate_coarse_cfo(p_700, s_700)
    rx_comp_700 = compensate_cfo(rx_700, cfo_hat_700, fs=FS)

    phase_err = np.unwrap(np.angle(rx_comp_700[d0 : d0 + 320] * np.conj(clean[d0 : d0 + 320])))
    slopes = np.diff(phase_err)
    expected_residual_slope = 2.0 * np.pi * 1_250_000.0 / FS
    np.testing.assert_allclose(slopes, expected_residual_slope, atol=1e-9)
    assert not np.allclose(rx_comp_700, clean, atol=1e-3)


def test_compensate_cfo_reduces_residual_and_validates_inputs():
    d0 = 120
    clean = apply_timing_offset(
        generate_packet(b"CIE478-CFO-TEST", rate_mbps=6),
        leading_zeros=d0,
        trailing_zeros=60,
    )

    for cfo_hz in (0.0, 250_000.0, -400_000.0, 600_000.0, -600_000.0):
        rx = apply_cfo(clean, cfo_hz=cfo_hz, fs=FS)
        p, _, _, _ = stf_autocorrelation(rx)
        detected, start_idx, _ = detect_packet(rx)
        assert detected is True and start_idx is not None

        cfo_hat = estimate_coarse_cfo(p, start_idx)
        rx_comp = compensate_cfo(rx, cfo_hat, fs=FS)
        np.testing.assert_allclose(rx_comp, clean, atol=1e-9)

        p_comp, _, _, _ = stf_autocorrelation(rx_comp)
        residual_hz = estimate_coarse_cfo(p_comp, start_idx)
        assert abs(residual_hz) < 1e-6

    # Check initial_phase offset shifts the output by exp(-j * initial_phase)
    rx_0 = compensate_cfo(clean, cfo_hz=100_000.0, fs=FS, initial_phase=0.0)
    rx_phi = compensate_cfo(clean, cfo_hz=100_000.0, fs=FS, initial_phase=np.pi / 3.0)
    np.testing.assert_allclose(rx_phi, rx_0 * np.exp(-1j * np.pi / 3.0), atol=1e-12)

    # Input validation
    with pytest.raises(ValueError):
        compensate_cfo(np.zeros((2, 50), dtype=np.complex128), cfo_hz=0.0)
    with pytest.raises(ValueError):
        compensate_cfo(clean, cfo_hz=0.0, fs=0.0)


def test_coarse_cfo_awgn_accuracy_and_averaging_gain():
    d0 = 120
    preamble = generate_preamble()
    p_sig = float(np.mean(np.abs(preamble) ** 2))
    clean = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=80)
    rng = np.random.default_rng(2026)

    n_trials = 40
    snrs = (20.0, 10.0, 5.0, 0.0)
    true_cfo = 250_000.0
    rmse_32: dict[float, float] = {}
    rmse_1: dict[float, float] = {}

    for snr_db in snrs:
        errs_32 = []
        errs_1 = []
        det_count = 0
        for _ in range(n_trials):
            rx = apply_awgn(
                apply_cfo(clean, cfo_hz=true_cfo, fs=FS),
                snr_db=snr_db,
                rng=rng,
                signal_power=p_sig,
            )
            p, _, _, _ = stf_autocorrelation(rx)
            detected, start_idx, _ = detect_packet(rx)
            if detected and start_idx is not None:
                det_count += 1
                s_use = min(start_idx, d0 + 40)
            else:
                # At 0 dB some packets miss STF plateau; evaluate estimator at d0 to keep RMSE unbiased
                s_use = d0

            est_32 = estimate_coarse_cfo(p, s_use, avg_len=32)
            est_1 = estimate_coarse_cfo(p, s_use, avg_len=1)
            errs_32.append(est_32 - true_cfo)
            errs_1.append(est_1 - true_cfo)

            if snr_db >= 5.0:
                # Must stay well inside Task 4 LTF fine-CFO capture range (+-156.25 kHz)
                assert abs(true_cfo - est_32) < 156_250.0

            # Verify NCO compensation cancels the estimated offset on the received stream
            rx_comp = compensate_cfo(rx, est_32, fs=FS)
            p_comp, _, _, _ = stf_autocorrelation(rx_comp)
            assert abs(estimate_coarse_cfo(p_comp, s_use, avg_len=32)) < 1e-6

        if snr_db >= 10.0:
            assert det_count == n_trials
        elif snr_db == 5.0:
            assert det_count >= int(0.85 * n_trials)

        rmse_32[snr_db] = float(np.sqrt(np.mean(np.square(errs_32))))
        rmse_1[snr_db] = float(np.sqrt(np.mean(np.square(errs_1))))

    assert rmse_32[20.0] < 3_500.0
    assert rmse_32[10.0] < 10_000.0
    assert rmse_32[0.0] < 35_000.0
    assert rmse_32[20.0] < rmse_32[10.0] < rmse_32[5.0] < rmse_32[0.0]
    for snr_db in (10.0, 5.0, 0.0):
        assert rmse_32[snr_db] < rmse_1[snr_db]

    # Quick negative-CFO AWGN check (-300 kHz at 10 dB)
    neg_cfo = -300_000.0
    neg_ests = []
    for _ in range(20):
        rx = apply_awgn(
            apply_cfo(clean, cfo_hz=neg_cfo, fs=FS),
            snr_db=10.0,
            rng=rng,
            signal_power=p_sig,
        )
        p, _, _, _ = stf_autocorrelation(rx)
        det, s_idx, _ = detect_packet(rx)
        assert det is True and s_idx is not None
        est = estimate_coarse_cfo(p, s_idx)
        assert abs(neg_cfo - est) < 25_000.0
        neg_ests.append(est)
    assert abs(float(np.mean(neg_ests)) - neg_cfo) < 2_500.0


def test_ltf_cross_correlation_peaks_at_t1_and_t2():
    preamble = generate_preamble()  # 160 STF + 32 GI2 + 64 T1 + 64 T2
    d0 = 100
    rx = apply_timing_offset(preamble, leading_zeros=d0, trailing_zeros=50)

    corr, metric = ltf_cross_correlation(rx)
    assert corr.shape == (len(rx) - N_LTF_SYM + 1,)
    assert metric.shape == corr.shape

    t1_true = d0 + 160 + N_GI2  # d0 + 192
    t2_true = t1_true + N_LTF_SYM  # d0 + 256

    # Exact unit normalized peaks at T1 and T2 (invariant to amplitude scaling)
    np.testing.assert_allclose(metric[t1_true], 1.0, atol=1e-12)
    np.testing.assert_allclose(metric[t2_true], 1.0, atol=1e-12)
    # GI2 overlaps 32/64 samples of T1 (~0.25-0.29 sidelobe); true peaks are 1.0
    assert np.max(metric[: t1_true - 1]) < 0.35

    # Zero-energy signal returns exact 0.0 without NaN/Inf
    _, zero_metric = ltf_cross_correlation(np.zeros(200, dtype=np.complex128))
    np.testing.assert_array_equal(zero_metric, np.zeros_like(zero_metric))


def test_acquire_ltf_timing_known_offsets_and_t2_spacing():
    packet = generate_packet(b"CIE478-M3-TEST-PAYLOAD", rate_mbps=6)
    for d0 in (0, 50, 120, 400):
        rx = apply_timing_offset(packet, leading_zeros=d0, trailing_zeros=60)
        t1_true = d0 + 160 + N_GI2  # d0 + 192
        t2_true = t1_true + N_LTF_SYM

        t1_hat, t2_hat, metric = acquire_ltf_timing(rx)
        assert t1_hat == t1_true
        assert t2_hat == t1_hat + N_LTF_SYM == t2_true
        assert metric[t1_hat] == pytest.approx(1.0, abs=1e-12)
        assert metric[t2_hat] == pytest.approx(1.0, abs=1e-12)

    # Search-window restriction also recovers exact T1 and T2
    rx_win = apply_timing_offset(packet, leading_zeros=200, trailing_zeros=60)
    t1_w, t2_w, _ = acquire_ltf_timing(rx_win, search_start=300, search_end=450)
    assert t1_w == 200 + 192
    assert t2_w == t1_w + 64

    with pytest.raises(ValueError):
        acquire_ltf_timing(rx_win, search_start=-1)
    with pytest.raises(ValueError):
        acquire_ltf_timing(rx_win, search_start=100, search_end=100)
    with pytest.raises(ValueError):
        acquire_ltf_timing(rx_win, method="unknown")


def test_acquire_ltf_timing_awgn_and_method_comparison():
    packet = generate_packet(b"LTF-TIMING-AWGN-CHECK", rate_mbps=12)
    p_sig = float(np.mean(np.abs(packet) ** 2))
    d0 = 150
    t1_true = d0 + 160 + N_GI2
    clean = apply_timing_offset(packet, leading_zeros=d0, trailing_zeros=80)
    rng = np.random.default_rng(2026)

    # Under AWGN >= 5 dB, dual_normalized achieves exact 0-sample timing error
    for snr_db in (20.0, 10.0, 5.0):
        errors = []
        for _ in range(30):
            rx = apply_awgn(clean, snr_db=snr_db, rng=rng, signal_power=p_sig)
            t1_hat, t2_hat, _ = acquire_ltf_timing(rx, method="dual_normalized")
            assert t2_hat == t1_hat + N_LTF_SYM
            errors.append(abs(t1_hat - t1_true))
        assert max(errors) == 0

    # Demonstrate limitation of single-peak vs dual-peak: single_normalized confuses T2 for T1
    single_t2_confusions = 0
    for _ in range(40):
        rx = apply_awgn(clean, snr_db=10.0, rng=rng, signal_power=p_sig)
        t1_single, _, _ = acquire_ltf_timing(rx, method="single_normalized")
        if t1_single == t1_true + N_LTF_SYM:
            single_t2_confusions += 1
    assert single_t2_confusions > 0

    # Demonstrate interference-burst vulnerability of dual_raw vs scale-invariant dual_normalized
    noisy_burst = clean.copy()
    # Inject a high-energy non-LTF interference burst before the packet
    noisy_burst[10:150] = apply_gain(packet[:140], 10.0)
    t1_raw, _, _ = acquire_ltf_timing(noisy_burst, method="dual_raw")
    t1_norm, _, _ = acquire_ltf_timing(noisy_burst, method="dual_normalized")
    assert t1_norm == t1_true
    assert t1_raw != t1_true


def test_acquire_ltf_timing_cfo_limitation_and_coarse_cfo_handoff():
    packet = generate_packet(b"COARSE-TO-LTF-HANDOFF", rate_mbps=6)
    p_sig = float(np.mean(np.abs(packet) ** 2))
    d0 = 140
    t1_true = d0 + 160 + N_GI2
    clean = apply_timing_offset(packet, leading_zeros=d0, trailing_zeros=80)

    # Limitation: large uncompensated CFO (+250 kHz) destroys LTF matched-filter peak
    rx_big_cfo = apply_cfo(clean, cfo_hz=250_000.0, fs=FS)
    t1_uncomp, _, metric_uncomp = acquire_ltf_timing(rx_big_cfo)
    assert t1_uncomp != t1_true
    assert metric_uncomp[t1_true] < 0.2

    # Handoff: Task 1 + Task 2 coarse CFO compensation restores exact 1-sample LTF timing
    rng = np.random.default_rng(77)
    rx = apply_awgn(rx_big_cfo, snr_db=10.0, rng=rng, signal_power=p_sig)
    p, _, _, _ = stf_autocorrelation(rx)
    detected, start_idx, _ = detect_packet(rx)
    assert detected is True and start_idx is not None
    cfo_coarse = estimate_coarse_cfo(p, start_idx)
    rx_c = compensate_cfo(rx, cfo_coarse, fs=FS)

    t1_hat, t2_hat, _ = acquire_ltf_timing(
        rx_c, search_start=start_idx + 140, search_end=start_idx + 320
    )
    assert t1_hat == t1_true
    assert t2_hat == t1_true + N_LTF_SYM


def test_acquire_ltf_timing_argmax_vs_first_peak_multipath():
    packet = generate_packet(b"MULTIPATH-PEAK-RULE", rate_mbps=6)
    d0 = 120
    t1_true = d0 + 160 + N_GI2

    # Non-minimum-phase channel where tap 1 (0.80) > tap 0 (0.55)
    taps_nlos = np.array([0.55, 0.80 * np.exp(1j * 0.7), 0.25 * np.exp(-1j * 0.4)])
    rx = apply_timing_offset(apply_multipath(packet, taps_nlos), leading_zeros=d0, trailing_zeros=80)

    t1_arg, _, _ = acquire_ltf_timing(rx, peak_rule="argmax")
    t1_fp, _, _ = acquire_ltf_timing(rx, peak_rule="first_peak", first_peak_ratio=0.4)

    assert t1_arg == t1_true + 1  # argmax locks onto stronger delayed tap 1
    assert t1_fp == t1_true       # first_peak recovers true first-arriving path

    with pytest.raises(ValueError):
        acquire_ltf_timing(rx, peak_rule="invalid")
    with pytest.raises(ValueError):
        acquire_ltf_timing(rx, first_peak_ratio=0.0)


# ---------------------------------------------------------------------------
# Task 4: Fine CFO Estimation and Compensation Using LTF
# ---------------------------------------------------------------------------


def test_estimate_fine_cfo_noiseless_and_wraparound():
    """Fine CFO recovers residual frequencies in [-156.25, +156.25] kHz and wraps outside."""
    tx = generate_packet(b"FINE-CFO-TEST-01", rate_mbps=6)
    d0 = 120
    t1_idx = d0 + 160 + N_GI2
    rx_base = apply_timing_offset(tx, leading_zeros=d0, trailing_zeros=80)

    for cfo_hz in [0.0, 2_500.0, -4_200.0, 145_000.0, -150_000.0]:
        rx = apply_cfo(rx_base, cfo_hz=cfo_hz)
        f_hat = estimate_fine_cfo(rx, t1_idx=t1_idx)
        assert np.isclose(f_hat, cfo_hz, atol=1e-6)

    # Beyond +fs / (2 * 64) = +156.25 kHz, phase wraps modulo 312.5 kHz
    rx_wrap = apply_cfo(rx_base, cfo_hz=200_000.0)
    f_wrap = estimate_fine_cfo(rx_wrap, t1_idx=t1_idx)
    assert np.isclose(f_wrap, -112_500.0, atol=1e-6)


def test_estimate_fine_cfo_t1_vs_gi2_under_multipath():
    """Starting at T1 skips GI2 echoes and beats starting inside GI2 under multipath."""
    tx = generate_packet(b"FINE-CFO-MULTIPATH", rate_mbps=6)
    d0 = 100
    t1_idx = d0 + 160 + N_GI2
    taps = np.array([0.75, 0.45 * np.exp(-1j * 0.7), 0.30 * np.exp(1j * 1.1), 0.15])
    cfo_true = 3_200.0

    rx = apply_timing_offset(tx, leading_zeros=d0, trailing_zeros=80)
    rx = apply_multipath(rx, taps)
    rx = apply_cfo(rx, cfo_hz=cfo_true)

    f_at_t1 = estimate_fine_cfo(rx, t1_idx=t1_idx)
    # Starting inside GI2 (d0 + 160) absorbs trailing STF echoes, breaking LTF periodicity
    f_at_gi2 = estimate_fine_cfo(rx, t1_idx=d0 + 160)

    assert np.isclose(f_at_t1, cfo_true, atol=1e-6)
    assert abs(f_at_gi2 - cfo_true) > 10.0


def test_estimate_fine_cfo_awgn_accuracy():
    """Fine CFO estimator improves with SNR and achieves sub-kHz RMSE at >=10 dB."""
    tx = generate_packet(b"FINE-CFO-AWGN-SWEEP", rate_mbps=6)
    p_sig = float(np.mean(np.abs(tx) ** 2))
    d0 = 150
    t1_idx = d0 + 160 + N_GI2
    rx_base = apply_timing_offset(tx, leading_zeros=d0, trailing_zeros=80)
    cfo_true = 4_800.0
    rx_cfo = apply_cfo(rx_base, cfo_hz=cfo_true)

    rmses = {}
    for snr_db in (0.0, 5.0, 10.0, 20.0):
        rng = np.random.default_rng(100 + int(snr_db))
        errs = []
        for _ in range(40):
            rx_noisy = apply_awgn(rx_cfo, snr_db=snr_db, rng=rng, signal_power=p_sig)
            f_hat = estimate_fine_cfo(rx_noisy, t1_idx=t1_idx)
            errs.append(f_hat - cfo_true)
        rmses[snr_db] = float(np.sqrt(np.mean(np.square(errs))))

    assert rmses[20.0] < rmses[10.0] < rmses[5.0] < rmses[0.0]
    assert rmses[10.0] < 2_200.0
    assert rmses[20.0] < 700.0


def test_end_to_end_sync_pipeline_tasks_1_to_4():
    """Full Tasks 1 -> 2 -> 3 -> 4 chain handles large CFOs (+250 kHz, -480 kHz)."""
    tx = generate_packet(b"E2E-SYNC-PIPELINE-TEST", rate_mbps=12)
    d0_true = 240
    t1_true = d0_true + 160 + N_GI2

    for cfo_true in (250_000.0, -480_000.0):
        rng = np.random.default_rng(2026)
        rx = apply_timing_offset(tx, leading_zeros=d0_true, trailing_zeros=80)
        gain_lin = 10.0 ** (-10.0 / 20.0)
        rx = apply_gain(rx, gain_lin)
        p_rx = float(np.mean(np.abs(apply_gain(tx, gain_lin)) ** 2))
        rx = apply_cfo(rx, cfo_hz=cfo_true)
        rx = apply_awgn(rx, snr_db=20.0, rng=rng, signal_power=p_rx)

        # Task 1: Coarse packet detection
        det, d_hat, _ = detect_packet(rx)
        assert det is True and d_hat is not None
        assert d0_true - 32 <= d_hat <= d0_true

        # Task 2: Coarse CFO estimation & compensation
        p_stf, _, _, _ = stf_autocorrelation(rx)
        f_coarse = estimate_coarse_cfo(p_stf, d_hat)
        r_c = compensate_cfo(rx, f_coarse)
        coarse_resid = abs(cfo_true - f_coarse)
        assert coarse_resid < 10_000.0

        # Task 3: Exact LTF T1 timing acquisition
        t1_hat, t2_hat, _ = acquire_ltf_timing(
            r_c, search_start=max(0, d_hat + 120), search_end=d_hat + 280
        )
        assert t1_hat == t1_true
        assert t2_hat == t1_true + N_LTF_SYM

        # Task 4: Fine CFO estimation & compensation
        f_fine = estimate_fine_cfo(r_c, t1_idx=t1_hat)
        f_total = f_coarse + f_fine
        total_resid = abs(cfo_true - f_total)
        assert total_resid < 2_000.0
        assert total_resid < coarse_resid

        r_fine = compensate_cfo(r_c, f_fine)
        resid_check = estimate_fine_cfo(r_fine, t1_idx=t1_hat)
        assert abs(resid_check) < 1e-6


def test_estimate_fine_cfo_validation_and_zero_signal():
    """Fine CFO validates inputs and returns 0.0 cleanly on zero-energy slices."""
    zeros = np.zeros(400, dtype=np.complex128)
    assert estimate_fine_cfo(zeros, t1_idx=192) == 0.0

    with pytest.raises(ValueError):
        estimate_fine_cfo(np.zeros((2, 200)), t1_idx=0)
    with pytest.raises(ValueError):
        estimate_fine_cfo(zeros, t1_idx=-1)
    with pytest.raises(ValueError):
        estimate_fine_cfo(zeros, t1_idx=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        estimate_fine_cfo(zeros, t1_idx=300)  # 300 + 128 > 400
    with pytest.raises(ValueError):
        estimate_fine_cfo(zeros, t1_idx=0, ltf_len=0)
    with pytest.raises(ValueError):
        estimate_fine_cfo(zeros, t1_idx=0, fs=0.0)


# ---------------------------------------------------------------------------
# Task 5: CP-Based OFDM Symbol Timing & Delay-Spread Analysis
# ---------------------------------------------------------------------------


def test_cp_correlation_and_known_symbol_boundaries():
    """CP correlation peaks at true 80-sample OFDM symbol boundaries starting at d0 + 320."""
    tx = generate_packet(b"A" * 24, rate_mbps=6)  # 1 SIGNAL + 8 DATA = 9 OFDM symbols
    d0 = 180
    rx = apply_timing_offset(tx, leading_zeros=d0, trailing_zeros=80)

    p_cp, metric_cp = cp_correlation(rx)
    assert len(p_cp) == len(rx) - N_CP - N_FFT + 1
    assert len(metric_cp) == len(p_cp)
    assert np.all((metric_cp >= 0.0) & (metric_cp <= 1.0))

    # Preamble length is 320, so first OFDM data symbol starts at d0 + 320
    sym_true = d0 + 320
    sym_hat, score = estimate_cp_symbol_timing(
        rx, num_symbols=6, search_start=d0 + 280, search_end=d0 + 380
    )
    assert sym_hat == sym_true
    assert np.isclose(score[sym_true], 1.0, atol=1e-9)

    # Multi-symbol timing remains consistent with magnitude mode
    sym_mag, _ = estimate_cp_symbol_timing(
        rx,
        num_symbols=6,
        search_start=d0 + 280,
        search_end=d0 + 380,
        metric_mode="magnitude",
    )
    assert sym_mag == sym_true


def test_cp_symbol_timing_multisymbol_averaging_gain():
    """Averaging CP correlation across >=6 symbols significantly cuts timing RMSE vs 1 symbol."""
    tx = generate_packet(b"A" * 30, rate_mbps=6)  # 1 SIGNAL + 10 DATA = 11 OFDM symbols
    p_sig = float(np.mean(np.abs(tx) ** 2))
    d0 = 120
    rx_base = apply_timing_offset(tx, leading_zeros=d0, trailing_zeros=80)
    sym_true = d0 + 320

    for snr_db in (5.0, 10.0):
        rng = np.random.default_rng(500 + int(snr_db))
        errs_1, errs_6 = [], []
        for _ in range(50):
            rx_noisy = apply_awgn(rx_base, snr_db=snr_db, rng=rng, signal_power=p_sig)
            s1, _ = estimate_cp_symbol_timing(
                rx_noisy, num_symbols=1, search_start=d0 + 280, search_end=d0 + 360
            )
            s6, _ = estimate_cp_symbol_timing(
                rx_noisy, num_symbols=6, search_start=d0 + 280, search_end=d0 + 360
            )
            errs_1.append(s1 - sym_true)
            errs_6.append(s6 - sym_true)

        rmse_1 = float(np.sqrt(np.mean(np.square(errs_1))))
        rmse_6 = float(np.sqrt(np.mean(np.square(errs_6))))
        assert rmse_6 < rmse_1
        assert rmse_6 <= 1.0


def test_cp_delay_spread_and_valid_fft_window_isi():
    """Verify exact ISI-free FFT window [D, N_CP] for D<=N_CP and unavoidable ISI for D>N_CP."""
    rng = np.random.default_rng(52)
    active_k = np.concatenate([DATA_SUBCARRIERS, PILOT_SUBCARRIERS])
    active_bins = np.mod(active_k, N_FFT)

    def build_qpsk_symbols(count: int):
        syms_freq = []
        time_syms = []
        for _ in range(count):
            bits = rng.integers(0, 2, size=len(DATA_SUBCARRIERS) * 2)
            data_qpsk = map_bits_to_symbols(bits, "QPSK")
            pilot_vals = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.complex128)
            X = subcarriers_to_ifft_bins(
                active_k,
                np.concatenate([data_qpsk, pilot_vals]),
            )
            x_time = np.fft.ifft(X)
            x_cp = np.concatenate([x_time[-N_CP:], x_time])
            syms_freq.append(X)
            time_syms.append(x_cp)
        return syms_freq, np.concatenate(time_syms)

    syms_freq, tx_three = build_qpsk_symbols(3)
    X2 = syms_freq[1]

    def window_evm(rx_sig: np.ndarray, taps: np.ndarray, fft_offset: int) -> float:
        # Target symbol 2 starts at N_SYM
        start = N_SYM + fft_offset
        y = rx_sig[start : start + N_FFT]
        Y = np.fft.fft(y)
        # True channel frequency response + circular timing shift b = N_CP - fft_offset
        h_pad = np.zeros(N_FFT, dtype=np.complex128)
        h_pad[: len(taps)] = taps
        H = np.fft.fft(h_pad)
        k_bins = np.arange(N_FFT)
        b = N_CP - fft_offset
        phase_ramp = np.exp(-1j * 2.0 * np.pi * k_bins * b / N_FFT)
        # Ideal single-tap ZF equalization removes H * phase_ramp; residual is pure ISI/ICI
        X_hat = Y[active_bins] / (H[active_bins] * phase_ramp[active_bins])
        return float(np.sqrt(np.mean(np.abs(X_hat - X2[active_bins]) ** 2)))

    # Case 1: Causal FIR with L_ch = 5 taps -> max echo lag D = 4 <= N_CP (16)
    taps_short = np.array([0.75, 0.40, 0.25, 0.15, 0.10], dtype=np.complex128)
    taps_short /= np.linalg.norm(taps_short)
    rx_short = apply_multipath(tx_three, taps_short)
    D_short = len(taps_short) - 1  # 4

    for offset in range(D_short, N_CP + 1):
        assert window_evm(rx_short, taps_short, offset) < 1e-12

    # Too early (offset < D) suffers ISI from previous symbol
    assert window_evm(rx_short, taps_short, 0) > 0.05
    # Too late (offset > N_CP) spills into next symbol
    assert window_evm(rx_short, taps_short, N_CP + 2) > 0.05

    # Case 2: Excessive delay spread L_ch = 21 taps -> D = 20 > N_CP (16): NO ISI-free window exists
    taps_long = np.zeros(21, dtype=np.complex128)
    taps_long[0] = 0.8
    taps_long[20] = 0.6
    rx_long = apply_multipath(tx_three, taps_long)
    min_evm = min(window_evm(rx_long, taps_long, off) for off in range(0, N_SYM - N_FFT + 1))
    assert min_evm > 0.10


def test_cp_correlation_and_timing_validation():
    """CP correlation and symbol timing reject invalid inputs and handle zero signal."""
    zeros = np.zeros(200, dtype=np.complex128)
    p_cp, m_cp = cp_correlation(zeros)
    assert np.all(p_cp == 0.0)
    assert np.all(m_cp == 0.0)

    with pytest.raises(ValueError):
        cp_correlation(np.zeros((2, 100)))
    with pytest.raises(ValueError):
        cp_correlation(np.zeros(50, dtype=np.complex128))
    with pytest.raises(ValueError):
        estimate_cp_symbol_timing(zeros, num_symbols=0)
    with pytest.raises(ValueError):
        estimate_cp_symbol_timing(zeros, metric_mode="bad")
    with pytest.raises(ValueError):
        estimate_cp_symbol_timing(zeros, search_start=150, search_end=100)
    with pytest.raises(ValueError):
        estimate_cp_symbol_timing(zeros, num_symbols=5)  # exceeds signal length
