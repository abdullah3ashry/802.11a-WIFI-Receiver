"""
Independent unit tests for the 802.11a PLCP Preamble (STF and LTF).
Verifies our implementation directly against IEEE Std 802.11a-1999 Annex G (Tables G.3 & G.6).
"""

import numpy as np
from ofdm.constants import N_GI2, N_LTF_SYM, N_STF_PERIOD, N_STF_REPS
from ofdm.preamble import generate_ltf, generate_stf


def test_stf_length_and_periodicity():
    stf = generate_stf()
    assert stf.shape == (N_STF_PERIOD * N_STF_REPS,)  # 160 samples

    # Every 16-sample block must be identical to the next 16-sample block
    for rep in range(N_STF_REPS - 1):
        block_a = stf[rep * N_STF_PERIOD : (rep + 1) * N_STF_PERIOD]
        block_b = stf[(rep + 1) * N_STF_PERIOD : (rep + 2) * N_STF_PERIOD]
        np.testing.assert_allclose(block_a, block_b, atol=1e-12)


def test_stf_matches_ieee_annex_g_table_g3():
    """Compare first 8 samples against Table G.3 (page 65 of 802.11a.pdf)."""
    stf = generate_stf()
    expected_first_8 = np.array(
        [
            0.046 + 0.046j,
           -0.132 + 0.002j,
           -0.013 - 0.079j,
            0.143 - 0.013j,
            0.092 + 0.000j,
            0.143 - 0.013j,
           -0.013 - 0.079j,
           -0.132 + 0.002j,
        ]
    )
    # Table G.3 prints values rounded to 3 decimal places
    np.testing.assert_allclose(np.round(stf[:8], 3), expected_first_8, atol=1e-3)


def test_ltf_structure_and_annex_g_table_g6():
    """
    Once you implement `generate_ltf()`, run pytest to verify:
      - ltf has 160 samples (32 GI2 + 64 T1 + 64 T2)
      - t_ltf has 64 samples
      - GI2 matches the last 32 samples of T1
      - T1 and T2 are identical and match Annex G Table G.6 (samples 32..35)!
    """
    ltf, t_ltf = generate_ltf()

    assert t_ltf.shape == (N_LTF_SYM,)                 # 64 samples
    assert ltf.shape == (N_GI2 + 2 * N_LTF_SYM,)       # 160 samples

    gi2 = ltf[:N_GI2]
    t1 = ltf[N_GI2 : N_GI2 + N_LTF_SYM]
    t2 = ltf[N_GI2 + N_LTF_SYM :]

    np.testing.assert_allclose(t1, t_ltf, atol=1e-12)
    np.testing.assert_allclose(t2, t_ltf, atol=1e-12)
    np.testing.assert_allclose(gi2, t_ltf[-N_GI2:], atol=1e-12)

    # Compare start of T1 (indices 32..35 of Table G.6, page 68 of 802.11a.pdf)
    expected_t1_start = np.array(
        [
            0.156 + 0.000j,
           -0.005 - 0.120j,
            0.040 - 0.111j,
            0.097 + 0.083j,
        ]
    )
    np.testing.assert_allclose(np.round(t1[:4], 3), expected_t1_start, atol=1e-3)
