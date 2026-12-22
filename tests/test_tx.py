"""
Independent unit tests for IEEE 802.11a OFDM transmitter modulation and packet assembly.
Verified directly against IEEE Std 802.11a-1999 Clause 17.3.5.7-17.3.5.9 (Tables 81-85)
and Annex G Tables G.10, G.11, G.12, G.22, G.23, and G.24.
"""

import math
import numpy as np
import pytest
from ofdm.coding import (
    build_signal_bits,
    convolutional_encode,
    interleave,
    prepare_data_bits,
)
from ofdm.constants import (
    DATA_SUBCARRIERS,
    N_CP,
    N_FFT,
    N_PREAMBLE,
    N_SYM,
    PILOT_SUBCARRIERS,
    RATE_PARAMS,
)
from ofdm.tx import generate_packet, map_bits_to_symbols, modulate_ofdm_symbol

# Exact 100-octet "Ode to Joy" PSDU from IEEE 802.11a Annex G, Table G.1
ODE_TO_JOY_PSDU = bytes.fromhex(
    "0402002e006008cd37a60020d6013cf1006008ad"
    "3baf00004a6f792c206272696768742073706172"
    "6b206f6620646976696e6974792c0a4461756768"
    "746572206f6620456c797369756d2c0a46697265"
    "2d696e73697265642077652074726561da5799ed"
)


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> shift) & 1 for shift in range(width - 1, -1, -1)]


def test_map_bits_to_symbols_all_constellations_and_power():
    # BPSK (Table 82)
    bpsk_bits = np.array([0, 1], dtype=np.uint8)
    bpsk_syms = map_bits_to_symbols(bpsk_bits, "BPSK")
    np.testing.assert_allclose(bpsk_syms, np.array([-1.0 + 0j, 1.0 + 0j]))
    assert np.isclose(np.mean(np.abs(bpsk_syms) ** 2), 1.0, atol=1e-12)

    # QPSK (Table 83)
    qpsk_bits = np.array([0, 0, 0, 1, 1, 0, 1, 1], dtype=np.uint8)
    qpsk_syms = map_bits_to_symbols(qpsk_bits, "QPSK")
    expected_qpsk = (1.0 / np.sqrt(2.0)) * np.array(
        [-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j], dtype=np.complex128
    )
    np.testing.assert_allclose(qpsk_syms, expected_qpsk, atol=1e-12)
    assert np.isclose(np.mean(np.abs(qpsk_syms) ** 2), 1.0, atol=1e-12)

    # 16-QAM exhaustive check (Table 84)
    axis_16 = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
    bits_16, exp_16 = [], []
    for v in range(16):
        b = _int_to_bits(v, 4)
        bits_16.extend(b)
        exp_16.append((axis_16[(b[0], b[1])] + 1j * axis_16[(b[2], b[3])]) / np.sqrt(10.0))
    syms_16 = map_bits_to_symbols(np.array(bits_16, dtype=np.uint8), "16-QAM")
    np.testing.assert_allclose(syms_16, np.array(exp_16, dtype=np.complex128), atol=1e-12)
    assert np.isclose(np.mean(np.abs(syms_16) ** 2), 1.0, atol=1e-12)

    # 64-QAM exhaustive check (Table 85)
    axis_64 = {
        (0, 0, 0): -7, (0, 0, 1): -5, (0, 1, 1): -3, (0, 1, 0): -1,
        (1, 1, 0): 1,  (1, 1, 1): 3,  (1, 0, 1): 5,  (1, 0, 0): 7,
    }
    bits_64, exp_64 = [], []
    for v in range(64):
        b = _int_to_bits(v, 6)
        bits_64.extend(b)
        exp_64.append(
            (axis_64[(b[0], b[1], b[2])] + 1j * axis_64[(b[3], b[4], b[5])]) / np.sqrt(42.0)
        )
    syms_64 = map_bits_to_symbols(np.array(bits_64, dtype=np.uint8), "64-QAM")
    np.testing.assert_allclose(syms_64, np.array(exp_64, dtype=np.complex128), atol=1e-12)
    assert np.isclose(np.mean(np.abs(syms_64) ** 2), 1.0, atol=1e-12)

    with pytest.raises(ValueError):
        map_bits_to_symbols(bpsk_bits, "256-QAM")
    with pytest.raises(ValueError):
        map_bits_to_symbols(np.zeros(5, dtype=np.uint8), "16-QAM")


def test_map_bits_to_symbols_matches_annex_g_tables_g10_and_g22():
    # SIGNAL field (BPSK) -> Table G.10
    sig_bits = build_signal_bits(rate_mbps=36, length_bytes=100)
    coded_sig = convolutional_encode(sig_bits, coding_rate="1/2")
    inter_sig = interleave(coded_sig, n_bpsc=1, n_cbps=48)
    sig_syms = map_bits_to_symbols(inter_sig, "BPSK")

    expected_g10 = np.array(
        [
            # -26..-22
            1, -1, -1, 1, -1,
            # -20..-8
            1, -1, -1, 1, 1, -1, 1, -1, -1, -1, -1, -1, -1,
            # -6..-1
            -1, 1, -1, 1, -1, -1,
            # +1..+6
            1, -1, -1, -1, -1, -1,
            # +8..+20
            1, 1, -1, -1, 1, -1, -1, 1, -1, -1, 1, -1, -1,
            # +22..+26
            1, -1, 1, -1, -1,
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(sig_syms, expected_g10, atol=1e-12)

    # First DATA symbol (16-QAM, 36 Mbit/s) -> Table G.22
    data_bits = prepare_data_bits(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1011101)
    coded_d0 = convolutional_encode(data_bits[:144], coding_rate="3/4")
    inter_d0 = interleave(coded_d0, n_bpsc=4, n_cbps=192)
    d0_syms = map_bits_to_symbols(inter_d0, "16-QAM")
    assert len(d0_syms) == 48

    expected_first6 = np.array(
        [
            -0.316 + 0.316j,  # k = -26
            -0.316 + 0.316j,  # k = -25
            0.316 + 0.316j,   # k = -24
            -0.949 - 0.949j,  # k = -23
            0.316 + 0.949j,   # k = -22
            0.316 + 0.316j,   # k = -20
        ],
        dtype=np.complex128,
    )
    expected_last3 = np.array(
        [
            -0.949 + 0.316j,  # k = +24
            -0.316 + 0.949j,  # k = +25
            0.316 - 0.316j,   # k = +26
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(d0_syms[:6], expected_first6, atol=1e-3)
    np.testing.assert_allclose(d0_syms[-3:], expected_last3, atol=1e-3)


def test_modulate_ofdm_symbol_matches_annex_g_tables_g11_g12_and_g22():
    # SIGNAL symbol (symbol_index = 0)
    sig_bits = build_signal_bits(rate_mbps=36, length_bytes=100)
    sig_syms = map_bits_to_symbols(
        interleave(convolutional_encode(sig_bits, "1/2"), 1, 48), "BPSK"
    )
    sig_time = modulate_ofdm_symbol(sig_syms, symbol_index=0)

    assert len(sig_time) == N_SYM
    np.testing.assert_allclose(sig_time[:N_CP], sig_time[-N_CP:], atol=1e-12)

    # Verify frequency bins (pilots, DC=0, guard nulls) via FFT of useful 64 samples
    bins = np.fft.fft(sig_time[N_CP:])
    np.testing.assert_allclose(bins[PILOT_SUBCARRIERS % N_FFT], [1, 1, 1, -1], atol=1e-12)
    assert np.isclose(bins[0], 0.0, atol=1e-12)
    guard_bins = [b for b in range(27, 38)]
    np.testing.assert_allclose(bins[guard_bins], 0.0, atol=1e-12)
    np.testing.assert_allclose(bins[DATA_SUBCARRIERS % N_FFT], sig_syms, atol=1e-12)

    # Interior time-domain samples from Table G.12 (rectangular window matches w=1 for 1..79)
    np.testing.assert_allclose(
        sig_time[1:6],
        [0.033 - 0.044j, -0.002 - 0.038j, -0.081 + 0.084j, 0.007 - 0.100j, -0.001 - 0.113j],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        sig_time[16:20],
        [-0.219 + 0.000j, -0.069 - 0.027j, 0.018 + 0.083j, 0.000 + 0.008j],
        atol=1e-3,
    )

    # DATA symbol 1 (symbol_index = 1) with Annex G.5-G.6 seed 0b1011101 -> Table G.22 round-trip
    data_bits = prepare_data_bits(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1011101)
    d0_syms = map_bits_to_symbols(
        interleave(convolutional_encode(data_bits[:144], "3/4"), 4, 192), "16-QAM"
    )
    d0_time = modulate_ofdm_symbol(d0_syms, symbol_index=1)
    np.testing.assert_allclose(d0_time[:N_CP], d0_time[-N_CP:], atol=1e-12)
    d0_bins = np.fft.fft(d0_time[N_CP:])
    np.testing.assert_allclose(d0_bins[DATA_SUBCARRIERS % N_FFT], d0_syms, atol=1e-12)
    np.testing.assert_allclose(d0_bins[PILOT_SUBCARRIERS % N_FFT], [1, 1, 1, -1], atol=1e-12)

    # Note on IEEE Std 802.11a-1999 Annex G erratum: Tables G.15-G.22 use
    # scrambler_seed = 0b1011101 (93), whereas Table G.24 ("The entire packet")
    # was published using scrambler_seed = 0b1111111 (127). Verify Table G.24 here:
    data_bits_g24 = prepare_data_bits(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1111111)
    d0_syms_g24 = map_bits_to_symbols(
        interleave(convolutional_encode(data_bits_g24[:144], "3/4"), 4, 192), "16-QAM"
    )
    d0_time_g24 = modulate_ofdm_symbol(d0_syms_g24, symbol_index=1)
    np.testing.assert_allclose(
        d0_time_g24[1:5],
        [-0.109 - 0.130j, 0.003 - 0.011j, -0.003 + 0.083j, -0.039 - 0.032j],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        d0_time_g24[16:18],
        [0.061 + 0.049j, -0.034 - 0.048j],
        atol=1e-3,
    )

    # Pilot polarity flip at symbol_index = 4 (p_4 = -1 per Table G.23)
    sym4_time = modulate_ofdm_symbol(sig_syms, symbol_index=4)
    bins4 = np.fft.fft(sym4_time[N_CP:])
    np.testing.assert_allclose(bins4[PILOT_SUBCARRIERS % N_FFT], [-1, -1, -1, 1], atol=1e-12)

    with pytest.raises(ValueError):
        modulate_ofdm_symbol(np.zeros(47, dtype=np.complex128), symbol_index=0)


def test_generate_packet_matches_annex_g_table_g24():
    # IEEE Std 802.11a-1999 Annex G erratum: Table G.24 uses scrambler_seed = 0b1111111
    pkt = generate_packet(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1111111)
    # Preamble (320) + SIGNAL (80) + 6 DATA symbols (480) = 880 samples
    assert len(pkt) == N_PREAMBLE + N_SYM + 6 * N_SYM
    assert pkt.dtype == np.complex128

    # SIGNAL interior samples (321..324, 336)
    np.testing.assert_allclose(
        pkt[321:325],
        [0.033 - 0.044j, -0.002 - 0.038j, -0.081 + 0.084j, 0.007 - 0.100j],
        atol=1e-3,
    )
    assert np.isclose(pkt[336], -0.219 + 0.000j, atol=1e-3)

    # DATA 1 interior samples (401..404, 416)
    np.testing.assert_allclose(
        pkt[401:405],
        [-0.109 - 0.130j, 0.003 - 0.011j, -0.003 + 0.083j, -0.039 - 0.032j],
        atol=1e-3,
    )
    assert np.isclose(pkt[416], 0.061 + 0.049j, atol=1e-3)

    # DATA 4 interior samples (641..643, 656) — exercises p_4 = -1 pilot flip
    np.testing.assert_allclose(
        pkt[641:644],
        [0.019 - 0.081j, 0.077 + 0.103j, 0.076 + 0.047j],
        atol=1e-3,
    )
    assert np.isclose(pkt[656], 0.018 + 0.099j, atol=1e-3)

    # DATA 6 interior samples (801..804, 816)
    np.testing.assert_allclose(
        pkt[801:805],
        [0.082 - 0.011j, -0.002 + 0.022j, 0.123 - 0.056j, -0.016 + 0.019j],
        atol=1e-3,
    )
    assert np.isclose(pkt[816], -0.011 - 0.079j, atol=1e-3)

    # Also verify Tables G.15-G.22 seed (0b1011101) in frequency domain of DATA 1
    pkt_93 = generate_packet(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1011101)
    assert len(pkt_93) == N_PREAMBLE + N_SYM + 6 * N_SYM
    d1_bins = np.fft.fft(pkt_93[416:480])
    np.testing.assert_allclose(
        d1_bins[DATA_SUBCARRIERS[:6] % N_FFT],
        [
            -0.316 + 0.316j, -0.316 + 0.316j, 0.316 + 0.316j,
            -0.949 - 0.949j, 0.316 + 0.949j, 0.316 + 0.316j,
        ],
        atol=1e-3,
    )
    np.testing.assert_allclose(
        d1_bins[DATA_SUBCARRIERS[-3:] % N_FFT],
        [-0.949 + 0.316j, -0.316 + 0.949j, 0.316 - 0.316j],
        atol=1e-3,
    )
    np.testing.assert_allclose(d1_bins[PILOT_SUBCARRIERS % N_FFT], [1, 1, 1, -1], atol=1e-12)

    # Sweep all 8 IEEE 802.11a rates
    payload = b"CIE478-OFDM-TEST-PAYLOAD"
    for rate_mbps, params in RATE_PARAMS.items():
        p = generate_packet(payload, rate_mbps=rate_mbps)
        expected_n_sym = math.ceil((16 + 8 * len(payload) + 6) / params["n_dbps"])
        assert len(p) == N_PREAMBLE + N_SYM + expected_n_sym * N_SYM
        assert np.all(np.isfinite(p))

    with pytest.raises(ValueError):
        generate_packet(payload, rate_mbps=11)
