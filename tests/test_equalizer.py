"""
Independent unit tests for channel estimation, frequency-domain equalization,
and pilot phase tracking (Phase I Task 6).
"""

import numpy as np
import pytest
from ofdm.channel import apply_awgn, apply_cfo, apply_multipath
from ofdm.constants import (
    DATA_SUBCARRIERS,
    FS,
    N_CP,
    N_FFT,
    N_SYM,
    PILOT_BASE,
    PILOT_POLARITY_SEQ,
    PILOT_SUBCARRIERS,
)
from ofdm.equalizer import (
    ACTIVE_SUBCARRIERS,
    equalize_mmse,
    equalize_zf,
    estimate_channel_ltf,
    remove_cp_and_fft,
    track_pilot_phase,
)
from ofdm.preamble import generate_ltf
from ofdm.tx import generate_packet, map_bits_to_symbols, modulate_ofdm_symbol


def test_remove_cp_and_fft_roundtrip_cp_offset_and_validation():
    rng = np.random.default_rng(10)
    tx_data = rng.standard_normal(48) + 1j * rng.standard_normal(48)
    sym = modulate_ofdm_symbol(tx_data, symbol_index=5)

    fft_bins, data_out, pilot_out = remove_cp_and_fft(sym)
    assert fft_bins.shape == (N_FFT,)
    np.testing.assert_allclose(data_out, tx_data, atol=1e-12)
    expected_pilots = PILOT_POLARITY_SEQ[5] * PILOT_BASE
    np.testing.assert_allclose(pilot_out, expected_pilots, atol=1e-12)

    guard_bins = np.setdiff1d(np.arange(N_FFT), ACTIVE_SUBCARRIERS % N_FFT)
    np.testing.assert_allclose(fft_bins[guard_bins], 0.0, atol=1e-12)

    # Shifting FFT window earlier by 4 samples inside CP adds exact linear phase ramp
    shift = 4
    fft_early, _, _ = remove_cp_and_fft(sym, cp_offset=N_CP - shift)
    active_bins = ACTIVE_SUBCARRIERS % N_FFT
    expected_ramp = np.exp(-1j * 2.0 * np.pi * ACTIVE_SUBCARRIERS * shift / N_FFT)
    np.testing.assert_allclose(
        fft_early[active_bins], fft_bins[active_bins] * expected_ramp, atol=1e-12
    )

    with pytest.raises(ValueError):
        remove_cp_and_fft(np.zeros((2, N_SYM), dtype=np.complex128))
    with pytest.raises(ValueError):
        remove_cp_and_fft(sym, cp_offset=-1)
    with pytest.raises(ValueError):
        remove_cp_and_fft(sym, cp_offset=N_CP + 1)
    with pytest.raises(ValueError):
        remove_cp_and_fft(sym, cp_offset=True)
    with pytest.raises(ValueError):
        remove_cp_and_fft(sym[: N_CP + N_FFT - 1], cp_offset=N_CP)


def test_estimate_channel_ltf_flat_multipath_and_cp_shift():
    ltf, t64 = generate_ltf()
    active_bins = ACTIVE_SUBCARRIERS % N_FFT
    guard_bins = np.setdiff1d(np.arange(N_FFT), active_bins)

    # 1. Ideal noiseless LTF
    h_flat, nv_flat = estimate_channel_ltf(t64, t64)
    np.testing.assert_allclose(h_flat[active_bins], 1.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(h_flat[guard_bins], 0.0, atol=1e-12)
    assert nv_flat < 1e-24

    # 2. Known 4-tap multipath FIR channel
    h_taps = np.array(
        [
            0.85,
            0.45 * np.exp(-1j * 0.8),
            0.25 * np.exp(1j * 1.4),
            0.12 * np.exp(-1j * 2.1),
        ],
        dtype=np.complex128,
    )
    rx_ltf = apply_multipath(ltf, h_taps)
    h_mp, nv_mp = estimate_channel_ltf(rx_ltf[32:96], rx_ltf[96:160])
    h_true = np.fft.fft(h_taps, n=N_FFT)
    np.testing.assert_allclose(h_mp[active_bins], h_true[active_bins], atol=1e-12)
    np.testing.assert_allclose(h_mp[guard_bins], 0.0, atol=1e-12)
    assert nv_mp < 1e-24

    # 3. Matched early FFT window shift in GI2 and CP absorbs timing offset into H_est
    pkt = generate_packet(b"CP-SHIFT-MULTIPATH", rate_mbps=12)
    rx_pkt = apply_multipath(pkt, h_taps)[: len(pkt)]
    shift = 4
    h_shifted, _ = estimate_channel_ltf(
        rx_pkt[192 - shift : 256 - shift],
        rx_pkt[256 - shift : 320 - shift],
    )
    data_bins = DATA_SUBCARRIERS % N_FFT
    _, tx_data_1, _ = remove_cp_and_fft(pkt[400:480], cp_offset=N_CP)
    _, rx_data_shifted, _ = remove_cp_and_fft(
        rx_pkt[400:480], cp_offset=N_CP - shift
    )
    eq_data = equalize_zf(rx_data_shifted, h_shifted[data_bins])
    np.testing.assert_allclose(eq_data, tx_data_1, atol=1e-12)

    with pytest.raises(ValueError):
        estimate_channel_ltf(t64[:63], t64)
    with pytest.raises(ValueError):
        estimate_channel_ltf(t64, np.zeros((2, N_FFT), dtype=np.complex128))


def test_estimate_channel_ltf_awgn_mse_and_noise_var():
    ltf, _ = generate_ltf()
    active_bins = ACTIVE_SUBCARRIERS % N_FFT
    h_taps = np.array([0.8, 0.5 * np.exp(-1j * 0.6), 0.331662479 * np.exp(1j * 1.1)])
    h_taps /= np.sqrt(np.sum(np.abs(h_taps) ** 2))
    rx_clean = apply_multipath(ltf, h_taps)[: len(ltf)]
    h_true_active = np.fft.fft(h_taps, n=N_FFT)[active_bins]
    sig_power = float(np.mean(np.abs(rx_clean) ** 2))

    mse_by_snr: dict[float, float] = {}
    for snr_db in (5.0, 10.0, 20.0):
        mse_avg_list = []
        mse_single_list = []
        nv_list = []
        for trial in range(60):
            rx_noisy = apply_awgn(rx_clean, snr_db=snr_db, rng=5000 + int(snr_db) * 100 + trial)
            t1 = rx_noisy[32:96]
            t2 = rx_noisy[96:160]
            h_est, nv_est = estimate_channel_ltf(t1, t2)
            h_single, _ = estimate_channel_ltf(t1, t1)
            mse_avg_list.append(np.mean(np.abs(h_est[active_bins] - h_true_active) ** 2))
            mse_single_list.append(np.mean(np.abs(h_single[active_bins] - h_true_active) ** 2))
            nv_list.append(nv_est)

        mse_avg = float(np.mean(mse_avg_list))
        mse_single = float(np.mean(mse_single_list))
        mse_by_snr[snr_db] = mse_avg
        # Averaging T1 and T2 gives ~3 dB (0.5x) noise variance reduction
        assert mse_avg < 0.7 * mse_single

        expected_nv = N_FFT * sig_power / (10.0 ** (snr_db / 10.0))
        assert abs(np.mean(nv_list) - expected_nv) / expected_nv < 0.15

    assert mse_by_snr[20.0] < mse_by_snr[10.0] < mse_by_snr[5.0]


def test_equalize_zf_and_mmse_multipath_and_deep_null():
    rng = np.random.default_rng(2026)
    bits = rng.integers(0, 2, size=48 * 4, dtype=np.uint8)
    tx_syms = map_bits_to_symbols(bits, "16-QAM")
    sym = modulate_ofdm_symbol(tx_syms, symbol_index=1)

    h_taps = np.array([0.9, 0.4 * np.exp(-1j * 1.1), 0.2 * np.exp(1j * 0.7)])
    ltf, _ = generate_ltf()
    rx_ltf = apply_multipath(ltf, h_taps)
    h_est, _ = estimate_channel_ltf(rx_ltf[32:96], rx_ltf[96:160])

    rx_sym = apply_multipath(sym, h_taps)[:N_SYM]
    fft_bins, rx_data, _ = remove_cp_and_fft(rx_sym)
    h_data = h_est[DATA_SUBCARRIERS % N_FFT]

    np.testing.assert_allclose(equalize_zf(rx_data, h_data), tx_syms, atol=1e-12)
    np.testing.assert_allclose(
        equalize_mmse(rx_data, h_data, noise_var=0.0), tx_syms, atol=1e-12
    )

    # Full 64-bin equalization keeps DC and guard bins at exact zero
    eq_full = equalize_zf(fft_bins, h_est)
    guard_bins = np.setdiff1d(np.arange(N_FFT), ACTIVE_SUBCARRIERS % N_FFT)
    assert not np.any(np.isnan(eq_full)) and not np.any(np.isinf(eq_full))
    np.testing.assert_allclose(eq_full[guard_bins], 0.0, atol=1e-12)

    # Deep spectral null + AWGN: MMSE avoids ZF noise blow-up using LTF estimates
    h_null = np.array([1.0, -0.95], dtype=np.complex128)
    rx_ltf_null = apply_multipath(ltf, h_null)[: len(ltf)]
    rx_sym_null = apply_multipath(sym, h_null)[:N_SYM]
    rx_combo = np.concatenate([rx_ltf_null, rx_sym_null])
    sig_power = float(np.mean(np.abs(rx_combo) ** 2))

    mse_zf_list = []
    mse_mmse_list = []
    for trial in range(80):
        noisy = apply_awgn(rx_combo, snr_db=10.0, rng=7000 + trial, signal_power=sig_power)
        h_est_n, nv_est_n = estimate_channel_ltf(noisy[32:96], noisy[96:160])
        _, y_data, _ = remove_cp_and_fft(noisy[160:240])
        h_d = h_est_n[DATA_SUBCARRIERS % N_FFT]
        mse_zf_list.append(np.mean(np.abs(equalize_zf(y_data, h_d) - tx_syms) ** 2))
        mse_mmse_list.append(
            np.mean(np.abs(equalize_mmse(y_data, h_d, noise_var=nv_est_n) - tx_syms) ** 2)
        )

    assert np.mean(mse_mmse_list) < 0.5 * np.mean(mse_zf_list)

    with pytest.raises(ValueError):
        equalize_zf(np.ones(48), np.ones(47))
    with pytest.raises(ValueError):
        equalize_zf(np.ones((2, 4)), np.ones((2, 4)))
    with pytest.raises(ValueError):
        equalize_zf(np.ones(48), np.ones(48), eps=0.0)
    with pytest.raises(ValueError):
        equalize_mmse(np.ones(48), np.ones(48), noise_var=-1e-3)
    with pytest.raises(ValueError):
        equalize_mmse(np.ones(48), np.ones(48), noise_var=0.1, signal_var=0.0)


def test_track_pilot_phase_residual_cfo_and_weighted_pilots():
    rng = np.random.default_rng(99)
    tx_data = rng.standard_normal(48) + 1j * rng.standard_normal(48)

    # 1. Exact recovery across symbol indices (including polarity flips & mod-127 wrap)
    for sym_idx, true_phi in zip((0, 4, 15, 127, 131), (0.35, -1.1, 2.4, -0.45, 0.8)):
        pilots = PILOT_POLARITY_SEQ[sym_idx % len(PILOT_POLARITY_SEQ)] * PILOT_BASE
        rot = np.exp(1j * true_phi)
        corr_data, est_phi = track_pilot_phase(tx_data * rot, pilots * rot, sym_idx)
        assert abs(est_phi - true_phi) < 1e-12
        np.testing.assert_allclose(corr_data, tx_data, atol=1e-12)

    # 2. Multi-symbol packet with uncompensated residual CFO
    payload = b"PILOT-TRACK-TEST-" * 8  # 136 bytes -> 12 DATA symbols at 24 Mbps
    pkt = generate_packet(payload, rate_mbps=24)
    rx_cfo = apply_cfo(pkt, cfo_hz=1200.0, fs=FS)
    h_est, _ = estimate_channel_ltf(rx_cfo[192:256], rx_cfo[256:320])
    h_data = h_est[DATA_SUBCARRIERS % N_FFT]
    h_pilots = h_est[PILOT_SUBCARRIERS % N_FFT]

    n_ofdm = (len(pkt) - 320) // N_SYM  # SIGNAL (0) + DATA (1..n_ofdm-1)
    mse_no_track = []
    mse_tracked = []
    phases = []
    for m in range(1, n_ofdm):
        s_start = 320 + m * N_SYM
        _, tx_d, _ = remove_cp_and_fft(pkt[s_start : s_start + N_SYM])
        _, rx_d, rx_p = remove_cp_and_fft(rx_cfo[s_start : s_start + N_SYM])
        eq_d = equalize_zf(rx_d, h_data)
        eq_p = equalize_zf(rx_p, h_pilots)
        tracked_d, phi_m = track_pilot_phase(eq_d, eq_p, symbol_index=m)
        mse_no_track.append(np.mean(np.abs(eq_d - tx_d) ** 2))
        mse_tracked.append(np.mean(np.abs(tracked_d - tx_d) ** 2))
        phases.append(phi_m)

    assert np.mean(mse_tracked) < 0.2 * np.mean(mse_no_track)
    assert np.all(np.diff(phases) > 0.0)

    # 3. MRC pilot weights suppress a deeply faded pilot with amplified ZF noise
    h_fade = np.array([0.05, 1.0, 1.0, 1.0], dtype=np.complex128)
    mrc_weights = np.abs(h_fade) ** 2
    true_phi = 0.4
    p_ref = PILOT_POLARITY_SEQ[1] * PILOT_BASE
    err_unweighted = []
    err_weighted = []
    for trial in range(120):
        gen = np.random.default_rng(8000 + trial)
        noise = 0.15 * (gen.standard_normal(4) + 1j * gen.standard_normal(4)) / np.sqrt(2.0)
        rx_p = h_fade * (p_ref * np.exp(1j * true_phi)) + noise
        eq_p = rx_p / h_fade
        _, phi_u = track_pilot_phase(tx_data, eq_p, symbol_index=1, pilot_weights=None)
        _, phi_w = track_pilot_phase(tx_data, eq_p, symbol_index=1, pilot_weights=mrc_weights)
        err_unweighted.append((phi_u - true_phi) ** 2)
        err_weighted.append((phi_w - true_phi) ** 2)

    assert np.sqrt(np.mean(err_weighted)) < 0.5 * np.sqrt(np.mean(err_unweighted))

    # 4. Zero-correlation fallback leaves data unrotated with phase_rad = 0.0
    out_zero, phi_zero = track_pilot_phase(tx_data, np.zeros(4), symbol_index=0)
    assert phi_zero == 0.0
    np.testing.assert_array_equal(out_zero, tx_data)
    out_zw, phi_zw = track_pilot_phase(
        tx_data, p_ref, symbol_index=1, pilot_weights=np.zeros(4)
    )
    assert phi_zw == 0.0
    np.testing.assert_array_equal(out_zw, tx_data)

    # 5. Input validation
    with pytest.raises(ValueError):
        track_pilot_phase(tx_data[:47], p_ref, symbol_index=0)
    with pytest.raises(ValueError):
        track_pilot_phase(tx_data, p_ref[:3], symbol_index=0)
    with pytest.raises(ValueError):
        track_pilot_phase(tx_data, p_ref, symbol_index=-1)
    with pytest.raises(ValueError):
        track_pilot_phase(tx_data, p_ref, symbol_index=True)
    with pytest.raises(ValueError):
        track_pilot_phase(
            tx_data, p_ref, symbol_index=0, pilot_weights=np.array([1.0, -0.1, 1.0, 1.0])
        )
