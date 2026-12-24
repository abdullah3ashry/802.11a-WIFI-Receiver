"""
Independent unit tests for IEEE 802.11a data recovery (Phase I Task 7).
Covers soft/hard constellation demapping, two-step block deinterleaving,
depuncturing, K=7 Viterbi decoding, SIGNAL parsing, scrambler seed recovery,
and full Milestone 4 multipath + AWGN recovery across all 8 rates.
"""

import math
import numpy as np
import pytest
from ofdm.channel import apply_awgn, apply_multipath
from ofdm.coding import (
    build_signal_bits,
    convolutional_encode,
    interleave,
    prepare_data_bits,
)
from ofdm.constants import DATA_SUBCARRIERS, N_FFT, N_SYM, PILOT_SUBCARRIERS, RATE_PARAMS
from ofdm.decoder import (
    deinterleave,
    demap_symbols_hard,
    demap_symbols_soft,
    depuncture,
    parse_signal_bits,
    recover_psdu,
    viterbi_decode,
)
from ofdm.equalizer import (
    equalize_zf,
    estimate_channel_ltf,
    remove_cp_and_fft,
    track_pilot_phase,
)
from ofdm.tx import generate_packet, map_bits_to_symbols


def test_demap_symbols_hard_and_soft_all_constellations():
    for modulation, n_bpsc in (("BPSK", 1), ("QPSK", 2), ("16-QAM", 4), ("64-QAM", 6)):
        n_pts = 1 << n_bpsc
        bits = np.array(
            [(val >> (n_bpsc - 1 - b)) & 1 for val in range(n_pts) for b in range(n_bpsc)],
            dtype=np.uint8,
        )
        syms = map_bits_to_symbols(bits, modulation)

        hard = demap_symbols_hard(syms, modulation)
        soft = demap_symbols_soft(syms, modulation)
        assert hard.dtype == np.uint8
        assert soft.dtype == np.float64
        np.testing.assert_array_equal(hard, bits)
        np.testing.assert_array_equal((soft >= 0.0).astype(np.uint8), bits)

        weights = np.linspace(0.5, 2.0, n_pts)
        soft_w = demap_symbols_soft(syms, modulation, csi_weights=weights)
        np.testing.assert_allclose(soft_w, soft * np.repeat(weights, n_bpsc), atol=1e-12)

        assert len(demap_symbols_soft(np.array([], dtype=np.complex128), modulation)) == 0
        assert len(demap_symbols_hard(np.array([], dtype=np.complex128), modulation)) == 0

    with pytest.raises(ValueError):
        demap_symbols_soft(np.array([1.0 + 0j]), "8-PSK")
    with pytest.raises(ValueError):
        demap_symbols_soft(np.zeros((2, 2), dtype=np.complex128), "BPSK")
    with pytest.raises(ValueError):
        demap_symbols_soft(np.ones(2), "BPSK", csi_weights=np.array([1.0]))
    with pytest.raises(ValueError):
        demap_symbols_soft(np.ones(2), "BPSK", csi_weights=np.array([1.0, -0.5]))


def test_deinterleave_roundtrip_all_modes_and_dtypes():
    rng = np.random.default_rng(42)
    for n_bpsc, n_cbps in ((1, 48), (2, 96), (4, 192), (6, 288)):
        bits = rng.integers(0, 2, size=3 * n_cbps, dtype=np.uint8)
        inter = interleave(bits, n_bpsc, n_cbps)
        rec = deinterleave(inter, n_bpsc, n_cbps)
        assert rec.dtype == np.uint8
        np.testing.assert_array_equal(rec, bits)

        # Exact bijection check using unique float64 values (preserves dtype)
        idx_orig = np.arange(2 * n_cbps, dtype=np.float64)
        perm = np.empty_like(idx_orig)
        s = max(n_bpsc // 2, 1)
        for st in range(0, len(idx_orig), n_cbps):
            blk = idx_orig[st : st + n_cbps]
            a1 = np.empty(n_cbps, dtype=np.float64)
            a2 = np.empty(n_cbps, dtype=np.float64)
            for k in range(n_cbps):
                a1[(n_cbps // 16) * (k % 16) + (k // 16)] = blk[k]
            for i in range(n_cbps):
                a2[s * (i // s) + (i + n_cbps - (16 * i // n_cbps)) % s] = a1[i]
            perm[st : st + n_cbps] = a2

        rec_f = deinterleave(perm, n_bpsc, n_cbps)
        assert rec_f.dtype == np.float64
        np.testing.assert_array_equal(rec_f, idx_orig)

    with pytest.raises(ValueError):
        deinterleave(np.zeros((2, 48)), 1, 48)
    with pytest.raises(ValueError):
        deinterleave(np.zeros(48), 0, 48)
    with pytest.raises(ValueError):
        deinterleave(np.zeros(30), 1, 30)
    with pytest.raises(ValueError):
        deinterleave(np.zeros(50), 1, 48)


def test_depuncture_and_viterbi_decode_rates_and_awgn_gain():
    rng = np.random.default_rng(123)
    bits = rng.integers(0, 2, size=96, dtype=np.uint8)
    mother_ref = convolutional_encode(bits, "1/2")

    masks = {
        "1/2": [True, True],
        "2/3": [True, True, True, False],
        "3/4": [True, True, True, False, False, True],
    }
    for rate, pat in masks.items():
        enc = convolutional_encode(bits, rate)
        m = np.tile(pat, len(mother_ref) // len(pat))

        dep_h = depuncture(enc, coding_rate=rate, soft=False)
        assert dep_h.dtype == np.float64 and len(dep_h) == len(mother_ref)
        np.testing.assert_array_equal(dep_h[~m], 0.0)
        np.testing.assert_array_equal(dep_h[m], 2.0 * mother_ref[m].astype(np.float64) - 1.0)

        soft_in = rng.normal(loc=2.0 * enc - 1.0, scale=0.25)
        dep_s = depuncture(soft_in, coding_rate=rate, soft=True)
        np.testing.assert_allclose(dep_s[m], soft_in, atol=1e-12)
        np.testing.assert_array_equal(dep_s[~m], 0.0)

        assert len(depuncture(np.array([], dtype=np.float64), coding_rate=rate, soft=True)) == 0
        assert len(viterbi_decode(np.array([], dtype=np.float64), coding_rate=rate)) == 0

    # Noiseless SIGNAL (terminated=True) and DATA (terminated=False) recovery
    sig = build_signal_bits(36, 100)
    sig_enc = convolutional_encode(sig, "1/2")
    np.testing.assert_array_equal(
        viterbi_decode(sig_enc, "1/2", soft=False, terminated=True), sig
    )

    payload = b"VITERBI-DATA-RECOVERY"
    for rate_mbps, p in RATE_PARAMS.items():
        data = prepare_data_bits(payload, rate_mbps)
        enc = convolutional_encode(data, p["coding_rate"])
        dec_h = viterbi_decode(enc, p["coding_rate"], soft=False, terminated=False)
        dec_s = viterbi_decode(
            2.0 * enc.astype(np.float64) - 1.0,
            p["coding_rate"],
            soft=True,
            terminated=False,
        )
        np.testing.assert_array_equal(dec_h, data)
        np.testing.assert_array_equal(dec_s, data)

    # Soft-decision Viterbi beats hard-decision Viterbi under AWGN
    err_hard = 0
    err_soft = 0
    gen = np.random.default_rng(7)
    for _ in range(50):
        msg = np.concatenate(
            [gen.integers(0, 2, size=96, dtype=np.uint8), np.zeros(6, dtype=np.uint8)]
        )
        enc = convolutional_encode(msg, "1/2")
        rx = (2.0 * enc - 1.0) + 0.95 * gen.standard_normal(len(enc))
        err_soft += int(np.sum(viterbi_decode(rx, "1/2", soft=True, terminated=True) != msg))
        err_hard += int(
            np.sum(
                viterbi_decode((rx >= 0.0).astype(np.uint8), "1/2", soft=False, terminated=True)
                != msg
            )
        )
    assert err_soft < 0.5 * err_hard

    with pytest.raises(ValueError):
        depuncture(np.array([0, 1]), coding_rate="5/6")
    with pytest.raises(ValueError):
        depuncture(np.array([0.5, 1.0]), coding_rate="1/2", soft=False)
    with pytest.raises(ValueError):
        depuncture(np.array([np.nan, 1.0]), coding_rate="1/2", soft=True)
    with pytest.raises(ValueError):
        depuncture(np.array([1.0, 2.0]), coding_rate="2/3")


def test_parse_signal_bits_and_recover_psdu_all_seeds():
    for rate_mbps in RATE_PARAMS:
        for length in (1, 100, 4095):
            sig = build_signal_bits(rate_mbps, length)
            assert parse_signal_bits(sig) == (rate_mbps, length, True)

    base = build_signal_bits(36, 100)
    for flip_idx in (0, 4, 5, 17, 18, 23):
        corrupted = base.copy()
        corrupted[flip_idx] ^= 1
        _, _, ok = parse_signal_bits(corrupted)
        assert ok is False

    zero_len = base.copy()
    zero_len[5:17] = 0
    zero_len[17] = int(np.sum(zero_len[:17]) % 2)
    assert parse_signal_bits(zero_len) == (36, 0, False)

    with pytest.raises(ValueError):
        parse_signal_bits(np.zeros(23, dtype=np.uint8))
    with pytest.raises(ValueError):
        parse_signal_bits(np.full(24, 2, dtype=np.uint8))

    msg = b"HELLO-IEEE-802.11a!"
    for seed in range(1, 128):
        bits = prepare_data_bits(msg, rate_mbps=36, scrambler_seed=seed)
        psdu, rec_seed = recover_psdu(bits, len(msg))
        assert psdu == msg
        assert rec_seed == seed

    # Severe-noise fallback: all-zero SERVICE produces seed=0 without crashing
    psdu_z, seed_z = recover_psdu(np.zeros(16 + 8 * 4, dtype=np.uint8), 4)
    assert seed_z == 0 and psdu_z == b"\x00\x00\x00\x00"

    with pytest.raises(ValueError):
        recover_psdu(np.zeros(32, dtype=np.uint8), 0)
    with pytest.raises(ValueError):
        recover_psdu(np.zeros(32, dtype=np.uint8), True)
    with pytest.raises(ValueError):
        recover_psdu(np.zeros(23, dtype=np.uint8), 1)


def test_end_to_end_m4_multipath_and_awgn_all_rates():
    h_taps = np.array(
        [0.85, 0.45 * np.exp(-1j * 0.8), 0.25 * np.exp(1j * 1.4), 0.12 * np.exp(-1j * 2.1)],
        dtype=np.complex128,
    )
    payload = b"CIE 478 Milestone 4 full decode check across all 8 rates!"

    for rate_mbps in RATE_PARAMS:
        pkt = generate_packet(payload, rate_mbps=rate_mbps, scrambler_seed=0b1011101)
        rx = apply_multipath(pkt, h_taps)[: len(pkt)]
        h_est, _ = estimate_channel_ltf(rx[192:256], rx[256:320])
        h_d = h_est[DATA_SUBCARRIERS % N_FFT]
        h_p = h_est[PILOT_SUBCARRIERS % N_FFT]

        _, rx_sd, rx_sp = remove_cp_and_fft(rx[320:400])
        eq_sd, _ = track_pilot_phase(
            equalize_zf(rx_sd, h_d), equalize_zf(rx_sp, h_p), symbol_index=0
        )
        sig_bits = viterbi_decode(
            deinterleave(demap_symbols_soft(eq_sd, "BPSK"), 1, 48),
            "1/2",
            soft=True,
            terminated=True,
        )
        dec_rate, dec_len, ok = parse_signal_bits(sig_bits)
        assert (dec_rate, dec_len, ok) == (rate_mbps, len(payload), True)

        p = RATE_PARAMS[dec_rate]
        n_sym = math.ceil((16 + 8 * dec_len + 6) / p["n_dbps"])
        soft_chunks = []
        for m in range(n_sym):
            s0 = 400 + m * N_SYM
            _, yd, yp = remove_cp_and_fft(rx[s0 : s0 + N_SYM])
            ed, _ = track_pilot_phase(
                equalize_zf(yd, h_d), equalize_zf(yp, h_p), symbol_index=m + 1
            )
            soft_chunks.append(
                demap_symbols_soft(ed, p["modulation"], csi_weights=np.abs(h_d) ** 2)
            )
        deint = deinterleave(np.concatenate(soft_chunks), p["n_bpsc"], p["n_cbps"])
        dec_bits = viterbi_decode(deint, p["coding_rate"], soft=True, terminated=False)
        rec_psdu, rec_seed = recover_psdu(dec_bits, dec_len)
        assert rec_psdu == payload
        assert rec_seed == 0b1011101

    # Deep spectral null + AWGN: CSI-weighted soft Viterbi beats unweighted hard Viterbi
    h_null = np.array([1.0, -0.95], dtype=np.complex128)
    rng = np.random.default_rng(314)
    p24 = RATE_PARAMS[24]
    err_hard = 0
    err_soft_csi = 0
    for trial in range(15):
        msg_bytes = rng.integers(0, 256, size=48, dtype=np.uint8).tobytes()
        pkt = generate_packet(msg_bytes, rate_mbps=24)
        rx_mp = apply_multipath(pkt, h_null)[: len(pkt)]
        sig_pwr = float(np.mean(np.abs(rx_mp) ** 2))
        rx_n = apply_awgn(rx_mp, snr_db=14.0, rng=9000 + trial, signal_power=sig_pwr)

        h_est, _ = estimate_channel_ltf(rx_n[192:256], rx_n[256:320])
        h_d = h_est[DATA_SUBCARRIERS % N_FFT]
        h_p = h_est[PILOT_SUBCARRIERS % N_FFT]
        csi_w = np.abs(h_d) ** 2

        n_sym = (len(pkt) - 400) // N_SYM
        hard_chunks = []
        soft_chunks = []
        for m in range(n_sym):
            s0 = 400 + m * N_SYM
            _, yd, yp = remove_cp_and_fft(rx_n[s0 : s0 + N_SYM])
            ed, _ = track_pilot_phase(
                equalize_zf(yd, h_d),
                equalize_zf(yp, h_p),
                symbol_index=m + 1,
                pilot_weights=np.abs(h_p) ** 2,
            )
            hard_chunks.append(demap_symbols_hard(ed, p24["modulation"]))
            soft_chunks.append(
                demap_symbols_soft(ed, p24["modulation"], csi_weights=csi_w)
            )

        dec_h = viterbi_decode(
            deinterleave(np.concatenate(hard_chunks), p24["n_bpsc"], p24["n_cbps"]),
            p24["coding_rate"],
            soft=False,
            terminated=False,
        )
        dec_s = viterbi_decode(
            deinterleave(np.concatenate(soft_chunks), p24["n_bpsc"], p24["n_cbps"]),
            p24["coding_rate"],
            soft=True,
            terminated=False,
        )
        psdu_h, _ = recover_psdu(dec_h, len(msg_bytes))
        psdu_s, _ = recover_psdu(dec_s, len(msg_bytes))

        tx_arr = np.unpackbits(np.frombuffer(msg_bytes, dtype=np.uint8), bitorder="little")
        h_arr = np.unpackbits(np.frombuffer(psdu_h, dtype=np.uint8), bitorder="little")
        s_arr = np.unpackbits(np.frombuffer(psdu_s, dtype=np.uint8), bitorder="little")
        err_hard += int(np.sum(tx_arr != h_arr))
        err_soft_csi += int(np.sum(tx_arr != s_arr))

    assert err_soft_csi < err_hard
