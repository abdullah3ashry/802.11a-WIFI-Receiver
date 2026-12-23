"""
Independent unit tests for the baseband channel and impairment simulator.
Covers timing offset, CFO sign convention, multipath FIR convolution, and AWGN.
"""

import numpy as np
import pytest
from ofdm.channel import (
    apply_awgn,
    apply_cfo,
    apply_gain,
    apply_multipath,
    apply_timing_offset,
    generate_rayleigh_taps,
)
from ofdm.constants import FS, N_STF_PERIOD
from ofdm.preamble import generate_preamble, generate_stf


def test_timing_offset_prepends_and_appends_zeros():
    preamble = generate_preamble()  # 320 samples
    out = apply_timing_offset(preamble, leading_zeros=120, trailing_zeros=80)

    assert out.shape == (520,)
    np.testing.assert_array_equal(out[:120], np.zeros(120, dtype=np.complex128))
    np.testing.assert_allclose(out[120:440], preamble, atol=1e-12)
    np.testing.assert_array_equal(out[440:], np.zeros(80, dtype=np.complex128))

    with pytest.raises(ValueError):
        apply_timing_offset(preamble, leading_zeros=-1)
    with pytest.raises(ValueError):
        apply_timing_offset(preamble, trailing_zeros=-5)


def test_cfo_zero_and_phase_rotation_convention():
    stf = generate_stf()

    # Zero CFO returns an identical copy
    rx_zero = apply_cfo(stf, cfo_hz=0.0)
    np.testing.assert_allclose(rx_zero, stf, atol=1e-12)

    # Verify CIE 478 Section 4.2 sign & magnitude via delayed conjugate autocorrelation
    for cfo_hz in (100_000.0, -250_000.0):
        rx = apply_cfo(stf, cfo_hz=cfo_hz, fs=FS)
        np.testing.assert_allclose(np.abs(rx), np.abs(stf), atol=1e-12)

        p_sum = np.sum(rx[N_STF_PERIOD:] * np.conj(rx[:-N_STF_PERIOD]))
        expected_angle = 2.0 * np.pi * cfo_hz * N_STF_PERIOD / FS
        np.testing.assert_allclose(np.angle(p_sum), expected_angle, atol=1e-12)

    # Round-trip compensation recovers the original signal
    rx_shifted = apply_cfo(stf, cfo_hz=123_456.0, fs=FS)
    rx_recovered = apply_cfo(rx_shifted, cfo_hz=-123_456.0, fs=FS)
    np.testing.assert_allclose(rx_recovered, stf, atol=1e-12)


def test_multipath_impulse_and_echo_delay():
    stf = generate_stf()

    # Identity channel returns unchanged signal
    np.testing.assert_allclose(apply_multipath(stf, np.array([1.0])), stf, atol=1e-12)

    # Impulse through 2-tap complex FIR channel (mode="full", length = 4 + 2 - 1 = 5)
    impulse = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    taps = np.array([1.0, 0.5j], dtype=np.complex128)
    expected = np.array([1.0, 0.5j, 0.0, 0.0, 0.0], dtype=np.complex128)
    np.testing.assert_allclose(apply_multipath(impulse, taps), expected, atol=1e-12)

    # Pure 2-sample delay with 0.5 attenuation
    delayed = apply_multipath(stf, np.array([0.0, 0.0, 0.5]))
    assert len(delayed) == len(stf) + 2
    np.testing.assert_allclose(delayed[:2], 0.0, atol=1e-12)
    np.testing.assert_allclose(delayed[2:], 0.5 * stf, atol=1e-12)

    with pytest.raises(ValueError):
        apply_multipath(stf, np.array([]))


def test_awgn_target_snr_and_reproducibility():
    sig = np.tile(generate_preamble(), 150)  # 48,000 samples for tight variance check
    p_sig = float(np.mean(np.abs(sig) ** 2))

    for snr_db in (10.0, 20.0):
        rng = np.random.default_rng(42)
        noisy = apply_awgn(sig, snr_db=snr_db, rng=rng)
        noise = noisy - sig

        measured_snr_db = 10.0 * np.log10(p_sig / float(np.mean(np.abs(noise) ** 2)))
        assert abs(measured_snr_db - snr_db) < 0.25

        expected_noise_power = p_sig / (10.0 ** (snr_db / 10.0))
        assert abs(np.var(noise.real) - expected_noise_power / 2.0) < 0.10 * (expected_noise_power / 2.0)
        assert abs(np.var(noise.imag) - expected_noise_power / 2.0) < 0.10 * (expected_noise_power / 2.0)
        assert abs(np.mean(noise)) < 0.02 * np.sqrt(expected_noise_power)

    # Reproducibility with identical RNG seed
    out_a = apply_awgn(sig, snr_db=15.0, rng=np.random.default_rng(7))
    out_b = apply_awgn(sig, snr_db=15.0, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(out_a, out_b)

    # signal_power override prevents zero-padded idle regions from diluting noise
    padded = apply_timing_offset(sig, leading_zeros=48_000)
    noisy_padded = apply_awgn(
        padded,
        snr_db=15.0,
        rng=np.random.default_rng(99),
        signal_power=p_sig,
    )
    noise_padded = noisy_padded - padded
    measured_padded_snr = 10.0 * np.log10(p_sig / float(np.mean(np.abs(noise_padded) ** 2)))
    assert abs(measured_padded_snr - 15.0) < 0.25


def test_apply_gain_scaling_and_validation():
    sig = np.array([1 + 1j, -2 + 3j], dtype=np.complex128)
    np.testing.assert_allclose(apply_gain(sig, 2.5), 2.5 * sig, atol=1e-12)
    np.testing.assert_allclose(apply_gain(sig, 0.0), 0.0, atol=1e-12)

    with pytest.raises(ValueError):
        apply_gain(sig, -1.0)
    with pytest.raises(ValueError):
        apply_gain(sig, 1 + 1j)
    with pytest.raises(ValueError):
        apply_gain(sig, np.inf)


def test_cfo_phase_offset_and_validation():
    sig = np.ones(64, dtype=np.complex128)
    rx = apply_cfo(sig, cfo_hz=312_500.0, fs=FS, phase_rad=0.4)
    np.testing.assert_allclose(np.angle(rx[0]), 0.4, atol=1e-12)

    with pytest.raises(ValueError):
        apply_cfo(sig, cfo_hz=1000.0, fs=0.0)
    with pytest.raises(ValueError):
        apply_cfo(sig, cfo_hz=np.nan)


def test_channel_edge_cases_and_validation():
    sig = np.array([1 + 0j, 2 - 1j], dtype=np.complex128)

    with pytest.raises(ValueError):
        apply_timing_offset(sig, leading_zeros=True)
    with pytest.raises(ValueError):
        apply_timing_offset(sig, leading_zeros=1.5)
    with pytest.raises(ValueError):
        apply_multipath(sig, np.ones((2, 2)))

    empty = apply_multipath(np.array([]), np.array([1.0, 0.5]))
    assert empty.size == 0 and empty.dtype == np.complex128

    # Integer seed reproducibility, noise-only mode, and zero-energy safety
    a = apply_awgn(sig, snr_db=10.0, rng=42)
    b = apply_awgn(sig, snr_db=10.0, rng=42)
    np.testing.assert_array_equal(a, b)

    noise_only = apply_awgn(np.zeros(200_000, dtype=np.complex128), 0.0, rng=9, signal_power=2.0)
    assert np.mean(np.abs(noise_only) ** 2) == pytest.approx(2.0, rel=0.05)

    zeros = np.zeros(32, dtype=np.complex128)
    np.testing.assert_array_equal(apply_awgn(zeros, 5.0, rng=1), zeros)

    with pytest.raises(ValueError):
        apply_awgn(sig, 5.0, signal_power=-0.5)


def test_generate_rayleigh_taps_statistics_and_options():
    # Reproducibility with integer seed
    h1 = generate_rayleigh_taps(6, rms_delay_ns=50.0, fs=FS, rng=123)
    h2 = generate_rayleigh_taps(6, rms_delay_ns=50.0, fs=FS, rng=123)
    assert h1.shape == (6,) and h1.dtype == np.complex128
    np.testing.assert_array_equal(h1, h2)

    # rms_delay_ns == 0 concentrates all energy on tap 0
    flat = generate_rayleigh_taps(5, rms_delay_ns=0.0, fs=FS, rng=5)
    assert np.abs(flat[0]) > 0.0
    np.testing.assert_allclose(flat[1:], 0.0, atol=1e-12)

    # normalize_energy=True forces exact unit energy per realization
    h_norm = generate_rayleigh_taps(8, rms_delay_ns=100.0, fs=FS, rng=9, normalize_energy=True)
    assert np.sum(np.abs(h_norm) ** 2) == pytest.approx(1.0, abs=1e-12)

    # Empirical PDP matches exp(-l*Ts/tau_rms) under true Rayleigh fading stats
    rng = np.random.default_rng(2026)
    num_taps = 5
    rms_delay_ns = 50.0
    draws = np.array(
        [
            generate_rayleigh_taps(num_taps, rms_delay_ns=rms_delay_ns, fs=FS, rng=rng)
            for _ in range(5000)
        ]
    )
    empirical_pdp = np.mean(np.abs(draws) ** 2, axis=0)
    expected_pdp = np.exp(-np.arange(num_taps) * (1e9 / FS) / rms_delay_ns)
    expected_pdp /= np.sum(expected_pdp)

    assert np.sum(empirical_pdp) == pytest.approx(1.0, abs=0.04)
    np.testing.assert_allclose(empirical_pdp, expected_pdp, atol=0.03)

    with pytest.raises(ValueError):
        generate_rayleigh_taps(0, rms_delay_ns=50.0)
    with pytest.raises(ValueError):
        generate_rayleigh_taps(4, rms_delay_ns=-10.0)
    with pytest.raises(ValueError):
        generate_rayleigh_taps(4, rms_delay_ns=50.0, fs=0.0)
