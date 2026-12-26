"""
Independent and integrated tests for Optional Bonus Task: Automatic Gain Control (`src/ofdm/agc.py`).
Reference: CIE 478 Project Specification, Section 10.
"""

import numpy as np
import pytest
from ofdm.agc import AgcResult, run_agc, update_agc_step
from ofdm.channel import apply_awgn, apply_cfo, apply_gain, apply_multipath, apply_timing_offset
from ofdm.constants import N_GI2, N_LTF_SYM
from ofdm.receiver import receive_packet
from ofdm.tx import generate_packet


def test_agc_amplitude_regulation_across_100db_range():
    """Regulate received packet power to target_power=0.0625 across -60 dB to +40 dB inputs."""
    pkt = generate_packet(b"AGC-DYNAMIC-RANGE-100DB-CHECK", rate_mbps=24)
    p_base = float(np.mean(np.abs(pkt) ** 2))
    target = 0.0625
    d0 = 140

    for scale_db in (-60, -30, 0, 20, 40):
        lin_scale = 10.0 ** (scale_db / 20.0)
        rx = apply_timing_offset(apply_gain(pkt, lin_scale), leading_zeros=d0, trailing_zeros=60)
        res = run_agc(rx, target_power=target, alpha=0.125, mu=0.25)
        assert isinstance(res, AgcResult)

        # Leading digital zeros leave gain untouched at initial_gain=1.0
        np.testing.assert_allclose(res.gain_profile[:d0], 1.0, atol=1e-12)
        np.testing.assert_array_equal(res.power_profile[:d0], 0.0)

        # Post-settling STF/LTF region (last 80 samples of preamble) matches target within +-0.25 dB
        p_settled = float(np.mean(np.abs(res.output[d0 + 220 : d0 + 320]) ** 2))
        err_db = 10.0 * np.log10(p_settled / target)
        assert abs(err_db) < 0.25

        # Mean steady-state gain across LTF matches theoretical sqrt(P_target / P_ltf) within 2%
        p_ltf = float(np.mean(np.abs(pkt[192:320]) ** 2)) * (lin_scale ** 2)
        expected_gain = np.sqrt(target / p_ltf)
        mean_ltf_gain = float(np.mean(res.gain_profile[d0 + 220 : d0 + 320]))
        assert abs(mean_ltf_gain - expected_gain) / expected_gain < 0.02


def test_agc_step_response_and_log_vs_linear_convergence():
    """Verify fast step convergence and scale-invariance of log loop vs linear loop."""
    rng = np.random.default_rng(77)
    unit_stream = (rng.standard_normal(450) + 1j * rng.standard_normal(450)) / np.sqrt(2.0)

    # Multi-step envelope: -25 dB -> +20 dB (45 dB jump) -> -15 dB (35 dB drop)
    env = np.empty(450, dtype=np.float64)
    env[:150] = 10.0 ** (-25.0 / 20.0)
    env[150:300] = 10.0 ** (20.0 / 20.0)
    env[300:] = 10.0 ** (-15.0 / 20.0)
    rx = unit_stream * env

    res_log = run_agc(rx, target_power=0.0625, alpha=0.125, mu=0.25, loop_mode="log")

    # Settled power inside each 150-sample plateau (last 60 samples) converges cleanly
    for start, end in ((90, 150), (240, 300), (390, 450)):
        p_plat = float(np.mean(np.abs(res_log.output[start:end]) ** 2))
        assert abs(10.0 * np.log10(p_plat / 0.0625)) < 1.5

    # Compare settling time on an abrupt -40 dB weak input:
    # log loop converges within 35 samples whereas linear loop stalls due to tiny p_out_est
    weak = (10.0 ** (-40.0 / 20.0)) * unit_stream
    res_weak_log = run_agc(weak, target_power=0.0625, alpha=0.125, mu=0.25, loop_mode="log")
    res_weak_lin = run_agc(weak, target_power=0.0625, alpha=0.125, mu=0.25, loop_mode="linear")

    expected_weak_gain = np.sqrt(0.0625) / (10.0 ** (-40.0 / 20.0))  # 25.0
    assert abs(res_weak_log.gain_profile[35] - expected_weak_gain) / expected_weak_gain < 0.15
    # Linear loop gain delta per sample is ~0.25 * 0.0625 = 0.0156 -> far below 25.0 at n=35
    assert res_weak_lin.gain_profile[35] < 2.0

    # And on a strong +30 dB input, linear loop slams into min_gain on sample 1 (gain collapse)
    # whereas log loop tracks smoothly without saturating min_gain
    strong = (10.0 ** (30.0 / 20.0)) * unit_stream[:100]
    res_strong_log = run_agc(strong, target_power=0.0625, alpha=0.125, mu=0.25, loop_mode="log")
    res_strong_lin = run_agc(strong, target_power=0.0625, alpha=0.125, mu=0.25, loop_mode="linear")
    p_log_s = float(np.mean(np.abs(res_strong_log.output[50:]) ** 2))
    assert abs(10.0 * np.log10(p_log_s / 0.0625)) < 1.5
    assert res_strong_lin.gain_profile[1] == pytest.approx(1e-3, abs=1e-12)
    assert np.min(res_strong_log.gain_profile) > 5e-3


def test_agc_zero_and_ultra_low_input_safety_and_validation():
    """Verify squelch/zero safety, lock_idx, window power mode, and strict validation."""
    # 1. All-zeros input produces zeros with gain untouched and no NaN/Inf
    zeros = np.zeros(200, dtype=np.complex128)
    res_z = run_agc(zeros, initial_gain=2.5)
    np.testing.assert_array_equal(res_z.output, 0.0)
    np.testing.assert_array_equal(res_z.gain_profile, 2.5)
    np.testing.assert_array_equal(res_z.power_profile, 0.0)
    assert res_z.final_gain == 2.5
    assert not np.any(np.isnan(res_z.output))

    # 2. Ultra-low sub-squelch amplitude (1e-12 -> power 1e-24 < min_power=1e-16) stays frozen
    pkt = generate_packet(b"SQUELCH-TEST", rate_mbps=6)
    tiny = 1e-12 * pkt
    res_tiny = run_agc(tiny, initial_gain=1.5, min_power=1e-16)
    np.testing.assert_array_equal(res_tiny.gain_profile, 1.5)
    np.testing.assert_array_equal(res_tiny.power_profile, 0.0)

    # 3. Empty signal handling
    res_empty = run_agc(np.array([], dtype=np.complex128), initial_gain=1.75)
    assert len(res_empty.output) == 0
    assert res_empty.final_gain == 1.75
    assert res_empty.locked is False

    # 4. Manual lock_idx freezes gain permanently from lock_idx onward
    res_lock = run_agc(apply_gain(pkt, 10.0), lock_idx=80)
    assert res_lock.locked is True
    assert res_lock.lock_idx == 80
    np.testing.assert_array_equal(res_lock.gain_profile[80:], res_lock.gain_profile[80])

    # 5. Sliding-window power_mode="window" also converges accurately
    res_win = run_agc(
        apply_timing_offset(apply_gain(pkt, 0.05), leading_zeros=60),
        power_mode="window",
        window_len=16,
    )
    p_win = float(np.mean(np.abs(res_win.output[60 + 200 : 60 + 320]) ** 2))
    assert abs(10.0 * np.log10(p_win / 0.0625)) < 0.35

    # 6. Single-step helper consistency and validation
    y, ng, np_in, act = update_agc_step(0.0 + 0.0j, 1.0, 0.0, active=False)
    assert y == 0j and ng == 1.0 and np_in == 0.0 and act is False
    with pytest.raises(ValueError):
        update_agc_step(1.0 + 0j, 1.0, 0.1, loop_mode="bad")
    with pytest.raises(ValueError):
        run_agc(np.zeros((2, 10), dtype=np.complex128))
    with pytest.raises(ValueError):
        run_agc(pkt, target_power=0.0)
    with pytest.raises(ValueError):
        run_agc(pkt, alpha=0.0)
    with pytest.raises(ValueError):
        run_agc(pkt, mu=1.5, loop_mode="log")
    with pytest.raises(ValueError):
        run_agc(pkt, min_gain=2.0, max_gain=1.0)
    with pytest.raises(ValueError):
        run_agc(pkt, initial_gain=0.5, min_gain=1.0)
    with pytest.raises(ValueError):
        run_agc(pkt, power_mode="rms")
    with pytest.raises(ValueError):
        run_agc(pkt, lock_idx=True)  # type: ignore[arg-type]


def test_agc_integrated_receiver_nondisruption_and_weak_signal_rescue():
    """Verify Stage 0 AGC does not disrupt sync/decode across 120 dB and rescues -100 dB input."""
    payload = b"CIE478-AGC-INTEGRATED-54MBPS-CHECK!"
    pkt = generate_packet(payload, rate_mbps=54, scrambler_seed=0b1101011)
    taps = np.array([0.82, 0.42 * np.exp(-0.7j), 0.25 * np.exp(1.1j), 0.12])
    taps /= np.linalg.norm(taps)
    pkt_mp = apply_multipath(pkt, taps)
    d0 = 180
    cfo_hz = 240_000.0

    # 1. Non-disruption across -80 dB to +40 dB input amplitude scalings
    for idx, scale_db in enumerate((-80, -40, 0, 20, 40)):
        lin = 10.0 ** (scale_db / 20.0)
        scaled = apply_gain(pkt_mp, lin)
        p_sig = float(np.mean(np.abs(scaled) ** 2))
        rx = apply_timing_offset(scaled, leading_zeros=d0, trailing_zeros=100)
        rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=0.4)
        rx = apply_awgn(rx, snr_db=20.0, rng=np.random.default_rng(600 + idx), signal_power=p_sig)

        res = receive_packet(rx, enable_agc=True)
        assert res.agc_enabled is True
        assert res.agc_lock_idx is not None
        assert res.detected is True
        assert res.t1_idx == d0 + 160 + N_GI2
        assert res.t2_idx == res.t1_idx + N_LTF_SYM
        assert res.cp_sym_start_idx == d0 + 320
        assert res.total_cfo_hz is not None and abs(res.total_cfo_hz - cfo_hz) < 2_500.0
        assert res.signal_valid is True
        assert res.psdu == payload

    # 2. Rescue of an ultra-weak -120 dB packet where raw detector hits energy_eps=1e-12
    tiny_scale = 10.0 ** (-120.0 / 20.0)  # 1e-6 -> 32-sample E1 ~ 5e-13 < 1e-12
    scaled_tiny = apply_gain(pkt_mp, tiny_scale)
    p_tiny = float(np.mean(np.abs(scaled_tiny) ** 2))
    rx_tiny = apply_timing_offset(scaled_tiny, leading_zeros=d0, trailing_zeros=100)
    rx_tiny = apply_cfo(rx_tiny, cfo_hz=cfo_hz)
    rx_tiny = apply_awgn(rx_tiny, snr_db=22.0, rng=np.random.default_rng(699), signal_power=p_tiny)

    res_no_agc = receive_packet(rx_tiny, enable_agc=False)
    res_with_agc = receive_packet(rx_tiny, enable_agc=True)
    assert res_no_agc.detected is False
    assert res_with_agc.detected is True
    assert res_with_agc.psdu == payload

    # 3. Noise-only false alarm immunity with AGC enabled (200 noise-only frames)
    rng = np.random.default_rng(888)
    fa_count = 0
    for _ in range(200):
        noise = (rng.standard_normal(500) + 1j * rng.standard_normal(500)) / np.sqrt(2.0)
        if receive_packet(noise, enable_agc=True).detected:
            fa_count += 1
    assert fa_count == 0


def test_agc_parameter_sweeps_alpha_mu_target_and_freeze():
    """Verify AGC alpha, mu, and gain-freeze trade-offs on 64-QAM constellations."""
    pkt = generate_packet(b"AGC-PARAM-SWEEP-64QAM-" * 3, rate_mbps=54)
    p_base = float(np.mean(np.abs(pkt) ** 2))
    d0 = 160
    rx_in = apply_timing_offset(apply_gain(pkt, 0.01), leading_zeros=d0, trailing_zeros=80)
    rx_cfo = apply_cfo(rx_in, cfo_hz=200_000.0)
    rx_noisy = apply_awgn(
        rx_cfo,
        snr_db=18.0,
        rng=np.random.default_rng(707),
        signal_power=p_base * (0.01 ** 2),
    )

    # Sweep mu: faster mu converges earlier in STF (0.25 beats 0.10 in samples 0..24),
    # while excessive mu=0.50 exhibits higher steady-state gain ripple over DATA symbols
    early_errors_db = {}
    gain_jitter = {}
    for mu in (0.10, 0.25, 0.50):
        res = run_agc(rx_in, target_power=0.0625, alpha=0.125, mu=mu)
        p_early = float(np.mean(np.abs(res.output[d0 + 4 : d0 + 24]) ** 2))
        early_errors_db[mu] = abs(10.0 * np.log10(p_early / 0.0625))
        gain_jitter[mu] = float(np.std(res.gain_profile[d0 + 400 : d0 + 600]))
    assert early_errors_db[0.25] < early_errors_db[0.10]
    assert gain_jitter[0.10] < gain_jitter[0.25] < gain_jitter[0.50]

    # Compare freeze_on_detect=True vs free-running fast AGC (mu=0.8, alpha=0.5) on 64-QAM:
    # Free-running fast AGC modulates QAM amplitudes symbol-to-symbol; freezing avoids distortion
    res_frozen = receive_packet(
        rx_noisy, enable_agc=True, agc_alpha=0.5, agc_mu=0.8, agc_freeze_on_detect=True
    )
    res_free = receive_packet(
        rx_noisy, enable_agc=True, agc_alpha=0.5, agc_mu=0.8, agc_freeze_on_detect=False
    )
    assert res_frozen.psdu == b"AGC-PARAM-SWEEP-64QAM-" * 3
    assert res_frozen.agc_lock_idx is not None
    assert res_free.agc_lock_idx is None
