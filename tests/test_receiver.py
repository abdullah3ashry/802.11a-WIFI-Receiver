"""
System-level tests for the integrated IEEE 802.11a OFDM receiver (`src/ofdm/receiver.py`).
Reference: CIE 478 Project Specification, Section 5 (Phase II).
"""

import numpy as np
import pytest
from ofdm.channel import apply_awgn, apply_cfo, apply_multipath, apply_timing_offset
from ofdm.constants import N_GI2, N_LTF_SYM
from ofdm.receiver import ReceiverResult, ber_upper_bound, receive_packet
from ofdm.tx import generate_packet


def test_stage1_packet_detection_integration():
    """Stage 1 detects delayed/CFO-shifted packets and cleanly rejects noise or short buffers."""
    # 1. Pure AWGN noise-only buffer -> detected=False with diagnostic error_reason
    rng = np.random.default_rng(101)
    noise_only = (rng.standard_normal(600) + 1j * rng.standard_normal(600)) / np.sqrt(2.0)
    res_noise = receive_packet(noise_only)
    assert isinstance(res_noise, ReceiverResult)
    assert res_noise.detected is False
    assert res_noise.stf_start_idx is None
    assert res_noise.error_reason is not None

    # 2. Too-short buffer returns cleanly instead of crashing
    res_short = receive_packet(np.zeros(20, dtype=np.complex128))
    assert res_short.detected is False
    assert res_short.error_reason is not None

    # 3. Real packet with timing offset + large CFO + AWGN -> detected near d0
    pkt = generate_packet(b"STAGE1-DETECT-CHECK", rate_mbps=6)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 180
    rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80)
    rx = apply_cfo(rx, cfo_hz=250_000.0)
    rx = apply_awgn(rx, snr_db=12.0, rng=rng, signal_power=p_sig)

    res = receive_packet(rx)
    assert res.detected is True
    assert res.stf_start_idx is not None
    assert d0 - 32 <= res.stf_start_idx <= d0 + 16
    assert res.error_reason is None

    # 4. Input validation
    with pytest.raises(ValueError):
        receive_packet(np.zeros((2, 100)))
    with pytest.raises(ValueError):
        receive_packet(noise_only, equalizer="invalid")
    with pytest.raises(ValueError):
        receive_packet(noise_only, cp_offset=20)


def test_stage2_coarse_cfo_integration():
    """Stage 2 estimates coarse CFO cleanly across positive, negative, and boundary offsets."""
    pkt = generate_packet(b"STAGE2-COARSE-CFO-CHECK", rate_mbps=6)
    p_sig = float(np.mean(np.abs(pkt) ** 2))
    d0 = 160

    # 1. Noiseless positive, negative, and near-boundary (+580 kHz) CFO
    for cfo_true in (0.0, 250_000.0, -400_000.0, 580_000.0):
        rx = apply_cfo(apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80), cfo_hz=cfo_true)
        res = receive_packet(rx)
        assert res.detected is True
        assert res.coarse_cfo_hz is not None
        assert np.isclose(res.coarse_cfo_hz, cfo_true, atol=1e-6)
        assert res.error_reason is None

    # 2. Noisy AWGN (10 dB) with +250 kHz CFO stays well inside Task 4 capture range (±156.25 kHz)
    rng = np.random.default_rng(202)
    rx_noisy = apply_awgn(
        apply_cfo(apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=80), cfo_hz=250_000.0),
        snr_db=10.0,
        rng=rng,
        signal_power=p_sig,
    )
    res_noisy = receive_packet(rx_noisy)
    assert res_noisy.detected is True
    assert res_noisy.coarse_cfo_hz is not None
    assert abs(res_noisy.coarse_cfo_hz - 250_000.0) < 25_000.0

    # 3. Truncated packet right after STF detection aborts cleanly with error_reason
    short_stf = pkt[:80]  # enough for detect_packet (63+ samples) but too short for offset=32+avg=32
    res_trunc = receive_packet(short_stf)
    assert res_trunc.detected is True
    assert res_trunc.coarse_cfo_hz is None
    assert res_trunc.error_reason is not None


def test_full_receiver_end_to_end_smoke():
    """Verify full Stages 1-8 chain recovers exact PSDU, timing, CFO, and scrambler seed."""
    payload = b"CIE478-PHASE2-END-TO-END-INTEGRATION-TEST!"
    d0 = 210
    cfo_true = 275_000.0
    taps = np.array([0.80, 0.45 * np.exp(-0.6j), 0.25 * np.exp(1.1j), 0.12])
    taps /= np.linalg.norm(taps)

    for rate_mbps in (6, 18, 36, 54):
        pkt = generate_packet(payload, rate_mbps=rate_mbps, scrambler_seed=0b1010011)
        rx_mp = apply_multipath(pkt, taps)
        p_sig = float(np.mean(np.abs(rx_mp) ** 2))
        rx = apply_timing_offset(rx_mp, leading_zeros=d0, trailing_zeros=100)
        rx = apply_cfo(rx, cfo_hz=cfo_true, phase_rad=0.7)
        rx = apply_awgn(rx, snr_db=22.0, rng=np.random.default_rng(300 + rate_mbps), signal_power=p_sig)

        res = receive_packet(rx)
        assert res.detected is True
        assert res.t1_idx == d0 + 160 + N_GI2
        assert res.t2_idx == res.t1_idx + N_LTF_SYM
        assert res.sig_start_idx == d0 + 320
        assert res.cp_sym_start_idx == res.sig_start_idx
        assert res.total_cfo_hz is not None
        assert abs(res.total_cfo_hz - cfo_true) < 3_000.0
        assert res.signal_valid is True
        assert res.rate_mbps == rate_mbps
        assert res.length_bytes == len(payload)
        assert res.scrambler_seed == 0b1010011
        assert res.psdu == payload
        assert res.error_reason is None


def test_receiver_options_and_ber_upper_bound():
    """Verify MMSE/hard modes, early cp_offset backoff alignment, and 95% BER upper bound."""
    payload = b"OPTIONS-AND-BACKOFF-CHECK-2026"
    pkt = generate_packet(payload, rate_mbps=24)
    taps = np.array([0.85, 0.40 * np.exp(0.5j), 0.20 * np.exp(-0.9j)])
    taps /= np.linalg.norm(taps)
    rx = apply_timing_offset(apply_multipath(pkt, taps), leading_zeros=120, trailing_zeros=80)

    # MMSE + hard Viterbi and early cp_offset=12 (4-sample backoff inside CP, matched on LTF!)
    res_mmse = receive_packet(rx, equalizer="mmse", soft_viterbi=False, cp_offset=12)
    assert res_mmse.signal_valid is True
    assert res_mmse.psdu == payload

    # Exact 95% binomial upper bound for 0 errors out of 100,000 bits (~3.0e-5)
    ub = ber_upper_bound(100_000, confidence=0.95)
    assert np.isclose(ub, 1.0 - 0.05 ** (1.0 / 100_000), rtol=1e-12)
    assert 2.99e-5 < ub < 3.00e-5

    with pytest.raises(ValueError):
        ber_upper_bound(0)
    with pytest.raises(ValueError):
        ber_upper_bound(1000, confidence=1.0)


# ---------------------------------------------------------------------------
# Phase II — CIE 478 Section 5.1: The 7 Required System-Level Tests
# ---------------------------------------------------------------------------


def test_phase2_sys1_ideal_channel():
    """System Test 1: Ideal channel (no noise, no delay, no CFO)."""
    payload = b"CIE478-SYS-TEST-1-IDEAL-CHANNEL!"
    pkt = generate_packet(payload, rate_mbps=24, scrambler_seed=0b1011101)
    res = receive_packet(pkt)

    assert res.detected is True
    assert res.t1_idx == 160 + N_GI2
    assert res.t2_idx == res.t1_idx + N_LTF_SYM
    assert res.sig_start_idx == 320
    assert res.cp_sym_start_idx == 320
    assert res.total_cfo_hz is not None and abs(res.total_cfo_hz) < 1e-6
    assert res.signal_valid is True
    assert res.rate_mbps == 24
    assert res.length_bytes == len(payload)
    assert res.scrambler_seed == 0b1011101
    assert res.psdu == payload
    assert res.error_reason is None


def test_phase2_sys2_awgn_only():
    """System Test 2: AWGN only (d0=0, CFO=0 Hz) at moderate and high SNR."""
    payload = b"CIE478-SYS-TEST-2-AWGN-ONLY-PACKET!"
    pkt = generate_packet(payload, rate_mbps=12, scrambler_seed=0b1100101)
    p_sig = float(np.mean(np.abs(pkt) ** 2))

    for snr_db in (12.0, 18.0):
        rx = apply_awgn(
            pkt, snr_db=snr_db, rng=np.random.default_rng(520 + int(snr_db)), signal_power=p_sig
        )
        res = receive_packet(rx)
        assert res.detected is True
        assert res.t1_idx == 192
        assert res.sig_start_idx == 320
        assert res.cp_sym_start_idx == 320
        assert res.total_cfo_hz is not None and abs(res.total_cfo_hz) < 4_000.0
        assert res.signal_valid is True
        assert res.psdu == payload


def test_phase2_sys3_timing_offset_only():
    """System Test 3: Unknown timing offset only (d0=250, no CFO, no noise)."""
    payload = b"CIE478-SYS-TEST-3-TIMING-OFFSET!"
    d0 = 250
    pkt = generate_packet(payload, rate_mbps=36, scrambler_seed=0b0101110)
    rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=120)
    res = receive_packet(rx)

    assert res.detected is True
    assert res.t1_idx == d0 + 192
    assert res.t2_idx == d0 + 256
    assert res.sig_start_idx == d0 + 320
    assert res.cp_sym_start_idx == d0 + 320
    assert res.total_cfo_hz is not None and abs(res.total_cfo_hz) < 1e-6
    assert res.signal_valid is True
    assert res.psdu == payload


def test_phase2_sys4_cfo_only():
    """System Test 4: CFO only (+250 kHz and -320 kHz, d0=0, no noise)."""
    payload = b"CIE478-SYS-TEST-4-CFO-ONLY-CHECK!"
    pkt = generate_packet(payload, rate_mbps=24, scrambler_seed=0b1001101)

    for cfo_hz in (250_000.0, -320_000.0):
        rx = apply_cfo(pkt, cfo_hz=cfo_hz, phase_rad=0.9)
        res = receive_packet(rx)
        assert res.detected is True
        assert res.t1_idx == 192
        assert res.sig_start_idx == 320
        assert res.cp_sym_start_idx == 320
        assert res.total_cfo_hz is not None
        assert np.isclose(res.total_cfo_hz, cfo_hz, atol=1e-5)
        assert res.signal_valid is True
        assert res.psdu == payload


def test_phase2_sys5_combined_timing_and_cfo():
    """System Test 5: Combined timing offset (d0=195) and CFO (-280 kHz, phi0=1.2 rad)."""
    payload = b"CIE478-SYS-TEST-5-TIMING-PLUS-CFO!"
    d0 = 195
    cfo_hz = -280_000.0
    pkt = generate_packet(payload, rate_mbps=48, scrambler_seed=0b1110011)
    rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)
    rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=1.2)
    res = receive_packet(rx)

    assert res.detected is True
    assert res.t1_idx == d0 + 192
    assert res.t2_idx == d0 + 256
    assert res.sig_start_idx == d0 + 320
    assert res.cp_sym_start_idx == d0 + 320
    assert res.total_cfo_hz is not None
    assert np.isclose(res.total_cfo_hz, cfo_hz, atol=1e-5)
    assert res.signal_valid is True
    assert res.psdu == payload


def test_phase2_sys6_awgn_combined_timing_cfo_and_multipath():
    """System Test 6: AWGN + combined timing offset + CFO (flat and 4-tap multipath)."""
    payload = b"CIE478-SYS-TEST-6-COMBINED-AWGN-MP!"
    d0 = 220
    cfo_hz = 240_000.0
    pkt = generate_packet(payload, rate_mbps=24, scrambler_seed=0b0110110)

    # 6a. Flat AWGN + timing + CFO at 15 dB
    p_flat = float(np.mean(np.abs(pkt) ** 2))
    rx_flat = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)
    rx_flat = apply_cfo(rx_flat, cfo_hz=cfo_hz, phase_rad=0.4)
    rx_flat = apply_awgn(rx_flat, snr_db=15.0, rng=np.random.default_rng(560), signal_power=p_flat)
    res_flat = receive_packet(rx_flat)

    assert res_flat.detected is True
    assert res_flat.t1_idx == d0 + 192
    assert res_flat.sig_start_idx == d0 + 320
    assert res_flat.cp_sym_start_idx == d0 + 320
    assert res_flat.total_cfo_hz is not None and abs(res_flat.total_cfo_hz - cfo_hz) < 4_000.0
    assert res_flat.signal_valid is True
    assert res_flat.psdu == payload

    # 6b. 4-tap multipath + timing + CFO + 18 dB AWGN
    taps = np.array([0.82, 0.42 * np.exp(-0.8j), 0.28 * np.exp(1.2j), 0.14])
    taps /= np.linalg.norm(taps)
    mp_pkt = apply_multipath(pkt, taps)
    p_mp = float(np.mean(np.abs(mp_pkt) ** 2))
    rx_mp = apply_timing_offset(mp_pkt, leading_zeros=d0, trailing_zeros=100)
    rx_mp = apply_cfo(rx_mp, cfo_hz=cfo_hz, phase_rad=-0.5)
    rx_mp = apply_awgn(rx_mp, snr_db=18.0, rng=np.random.default_rng(561), signal_power=p_mp)
    res_mp = receive_packet(rx_mp)

    assert res_mp.detected is True
    assert res_mp.t1_idx == d0 + 192
    assert res_mp.sig_start_idx == d0 + 320
    assert res_mp.cp_sym_start_idx == d0 + 320
    assert res_mp.signal_valid is True
    assert res_mp.psdu == payload


def test_phase2_sys7_cfo_near_unambiguous_boundary():
    """System Test 7: CFO near ±625 kHz boundary (±590 kHz succeeds; +660 kHz wraps & fails)."""
    payload = b"CIE478-SYS-TEST-7-BOUNDARY-CFO!"
    d0 = 180
    pkt = generate_packet(payload, rate_mbps=24, scrambler_seed=0b1010101)
    p_sig = float(np.mean(np.abs(pkt) ** 2))

    # Near positive and negative coarse boundary (±590 kHz @ 18 dB AWGN)
    for idx, cfo_hz in enumerate((590_000.0, -590_000.0)):
        rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)
        rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=0.3)
        rx = apply_awgn(rx, snr_db=18.0, rng=np.random.default_rng(570 + idx), signal_power=p_sig)
        res = receive_packet(rx)

        assert res.detected is True
        assert res.t1_idx == d0 + 192
        assert res.sig_start_idx == d0 + 320
        assert res.cp_sym_start_idx == d0 + 320
        assert res.total_cfo_hz is not None and abs(res.total_cfo_hz - cfo_hz) < 4_000.0
        assert res.signal_valid is True
        assert res.psdu == payload

    # Limitation check: +660 kHz exceeds +625 kHz -> coarse CFO wraps to -590 kHz -> decode fails
    rx_over = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)
    rx_over = apply_cfo(rx_over, cfo_hz=660_000.0)
    res_over = receive_packet(rx_over)
    assert res_over.detected is True
    assert res_over.coarse_cfo_hz is not None and res_over.coarse_cfo_hz < -500_000.0
    assert res_over.psdu != payload


def test_phase2_ber_progression_and_confidence_bound():
    """Section 5.2: Verify end-to-end BER decreases with SNR and 0-error 95% UCB is computed."""
    rng = np.random.default_rng(5200)
    n_pkts = 10
    payload_bytes = 64
    bits_per_pkt = payload_bytes * 8
    total_bits = n_pkts * bits_per_pkt
    d0 = 160
    cfo_hz = 240_000.0

    ber_by_snr = {}
    for snr_db in (3.0, 6.0, 12.0):
        errs = 0
        for _ in range(n_pkts):
            pay = rng.bytes(payload_bytes)
            pkt = generate_packet(pay, rate_mbps=12, scrambler_seed=int(rng.integers(1, 128)))
            p_sig = float(np.mean(np.abs(pkt) ** 2))
            rx = apply_timing_offset(pkt, leading_zeros=d0, trailing_zeros=100)
            rx = apply_cfo(rx, cfo_hz=cfo_hz, phase_rad=0.4)
            rx = apply_awgn(rx, snr_db=snr_db, rng=rng, signal_power=p_sig)
            res = receive_packet(rx)
            if res.signal_valid and res.psdu is not None and len(res.psdu) == payload_bytes:
                a = np.frombuffer(pay, dtype=np.uint8)
                b = np.frombuffer(res.psdu, dtype=np.uint8)
                errs += int(np.unpackbits(np.bitwise_xor(a, b)).sum())
            else:
                errs += bits_per_pkt // 2
        ber_by_snr[snr_db] = errs / total_bits

    assert ber_by_snr[3.0] > 0.01
    assert ber_by_snr[3.0] > ber_by_snr[6.0]
    assert ber_by_snr[12.0] == 0.0
    ucb = ber_upper_bound(total_bits, confidence=0.95)
    assert 5.8e-4 < ucb < 6.0e-4
