"""
Independent unit tests for IEEE 802.11a PLCP bit-level processing (src/ofdm/coding.py).
Verified directly against IEEE Std 802.11a-1999 Clause 17.3.5.4 and Annex G Tables
G.1, G.7, G.8, G.9, G.15, G.16, G.17, G.18, G.19, G.20, and G.21.
"""

import numpy as np
import pytest
from ofdm.coding import (
    build_signal_bits,
    convolutional_encode,
    interleave,
    prepare_data_bits,
    scramble,
)

# Exact 100-octet "Ode to Joy" PSDU from IEEE 802.11a Annex G, Table G.1
ODE_TO_JOY_PSDU = bytes.fromhex(
    "0402002e006008cd37a60020d6013cf1006008ad"
    "3baf00004a6f792c206272696768742073706172"
    "6b206f6620646976696e6974792c0a4461756768"
    "746572206f6620456c797369756d2c0a46697265"
    "2d696e73697265642077652074726561da5799ed"
)

# Exact 48 coded SIGNAL bits from Annex G, Table G.8
TABLE_G8_SIGNAL_CODED = np.array(
    [
        1, 1, 0, 1, 0, 0, 0, 1,
        1, 0, 1, 0, 0, 0, 0, 1,
        0, 0, 0, 0, 0, 0, 1, 0,
        0, 0, 1, 1, 1, 1, 1, 0,
        0, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    dtype=np.uint8,
)


def test_build_signal_bits_matches_annex_g_table_g7():
    # Annex G example: 36 Mbit/s, 100 octets -> Table G.7
    sig = build_signal_bits(rate_mbps=36, length_bytes=100)
    expected_g7 = np.array(
        [
            1, 0, 1, 1,  # RATE = 36 Mbit/s (1011)
            0,           # Reserved
            0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0,  # LENGTH = 100 LSB-first
            0,           # Even parity over bits 0..16
            0, 0, 0, 0, 0, 0,  # SIGNAL TAIL
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(sig, expected_g7)

    # Check even parity across other rates and lengths
    for rate in (6, 12, 24, 54):
        for length in (1, 63, 1500, 4095):
            bits = build_signal_bits(rate, length)
            assert len(bits) == 24
            assert int(np.sum(bits[:18]) % 2) == 0
            assert np.all(bits[18:] == 0)

    with pytest.raises(ValueError):
        build_signal_bits(11, 100)
    with pytest.raises(ValueError):
        build_signal_bits(6, 0)
    with pytest.raises(ValueError):
        build_signal_bits(6, 4096)


def test_scramble_matches_standard_and_is_self_inverse():
    # Clause 17.3.5.4: 127-bit sequence from all-ones state
    all_ones_seq = scramble(np.zeros(127, dtype=np.uint8), init_state=0b1111111)
    expected_str = (
        "00001110111100101100100100000010"
        "00100110001011101011011000001100"
        "11010100111001111011010000101010"
        "1111101001010001101110001111111"
    )
    expected_arr = np.array([int(c) for c in expected_str], dtype=np.uint8)
    np.testing.assert_array_equal(all_ones_seq, expected_arr)

    # Annex G Table G.15: seed 1011101
    g15_seq = scramble(np.zeros(127, dtype=np.uint8), init_state=0b1011101)
    expected_g15_first32 = np.array(
        [0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1,
         1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1],
        dtype=np.uint8,
    )
    expected_g15_last15 = np.array(
        [1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(g15_seq[:32], expected_g15_first32)
    np.testing.assert_array_equal(g15_seq[112:], expected_g15_last15)

    # Self-inverse property
    rng = np.random.default_rng(123)
    msg = rng.integers(0, 2, size=250, dtype=np.uint8)
    recovered = scramble(scramble(msg, init_state=0b1011101), init_state=0b1011101)
    np.testing.assert_array_equal(recovered, msg)

    with pytest.raises(ValueError):
        scramble(msg, init_state=0)


def test_prepare_data_bits_matches_annex_g_tables_g16_g17():
    data_bits = prepare_data_bits(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1011101)

    # 6 symbols * 144 N_DBPS = 864 bits
    assert len(data_bits) == 864

    # Table G.16: first 24 scrambled bits
    expected_g16_first24 = np.array(
        [0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(data_bits[:24], expected_g16_first24)

    # Table G.17: tail bits 816..821 zeroed after scrambling; pad bits 822..839 scrambled
    np.testing.assert_array_equal(data_bits[816:822], np.zeros(6, dtype=np.uint8))
    expected_g17_pad = np.array(
        [0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(data_bits[822:840], expected_g17_pad)


def test_convolutional_encode_matches_annex_g_tables_g8_and_g18():
    # SIGNAL field R=1/2 -> Table G.8
    sig_bits = build_signal_bits(rate_mbps=36, length_bytes=100)
    coded_sig = convolutional_encode(sig_bits, coding_rate="1/2")
    np.testing.assert_array_equal(coded_sig, TABLE_G8_SIGNAL_CODED)

    # First DATA symbol (144 bits) at R=3/4 -> 192 bits, Table G.18
    data_bits = prepare_data_bits(ODE_TO_JOY_PSDU, rate_mbps=36, scrambler_seed=0b1011101)
    coded_data_sym0 = convolutional_encode(data_bits[:144], coding_rate="3/4")
    assert len(coded_data_sym0) == 192
    expected_g18_first32 = np.array(
        [0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0,
         1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(coded_data_sym0[:32], expected_g18_first32)

    # R=2/3 length check (12 bits -> 24 mother bits -> 18 punctured bits)
    coded_23 = convolutional_encode(np.ones(12, dtype=np.uint8), coding_rate="2/3")
    assert len(coded_23) == 18

    with pytest.raises(ValueError):
        convolutional_encode(sig_bits, coding_rate="5/6")


def test_interleave_matches_annex_g_tables_g9_and_g21():
    # BPSK SIGNAL symbol: Table G.8 -> Table G.9
    interleaved_sig = interleave(TABLE_G8_SIGNAL_CODED, n_bpsc=1, n_cbps=48)
    expected_g9 = np.array(
        [
            1, 0, 0, 1, 0, 1, 0, 0,
            1, 1, 0, 1, 0, 0, 0, 0,
            0, 0, 0, 1, 0, 1, 0, 0,
            1, 0, 0, 0, 0, 0, 1, 1,
            0, 0, 1, 0, 0, 1, 0, 0,
            1, 0, 0, 1, 0, 1, 0, 0,
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(interleaved_sig, expected_g9)

    # Multi-block interleaving (2 consecutive 48-bit blocks)
    two_blocks = np.concatenate([TABLE_G8_SIGNAL_CODED, TABLE_G8_SIGNAL_CODED])
    interleaved_two = interleave(two_blocks, n_bpsc=1, n_cbps=48)
    np.testing.assert_array_equal(interleaved_two[:48], expected_g9)
    np.testing.assert_array_equal(interleaved_two[48:], expected_g9)

    # 16-QAM (n_bpsc=4, n_cbps=192) exact index mapping from Annex G.6.2 / Tables G.19-G.20
    for k_in, j_expected in ((17, 12), (1, 13), (191, 190)):
        impulse = np.zeros(192, dtype=np.uint8)
        impulse[k_in] = 1
        out = interleave(impulse, n_bpsc=4, n_cbps=192)
        assert int(np.argmax(out)) == j_expected

    with pytest.raises(ValueError):
        interleave(np.zeros(50, dtype=np.uint8), n_bpsc=1, n_cbps=48)
