"""
PLCP Preamble Generator: Short Training Field (STF) and Long Training Field (LTF).
Reference: IEEE Std 802.11a-1999, Clause 17.3.3 & Annex G.3.
"""

import numpy as np
from ofdm.constants import (
    LTF_K,
    LTF_VALS,
    N_GI2,
    N_STF_PERIOD,
    N_STF_REPS,
    STF_ACTIVE_K,
    STF_ACTIVE_VALS,
    subcarriers_to_ifft_bins,
)


def generate_stf() -> np.ndarray:
    """
    Generate the 160-sample Short Training Field (STF).

    How it works:
      1. Place the 12 non-zero STF values at subcarriers k = +/-4, +/-8, ..., +/-24
         inside a 64-point IFFT vector.
      2. Take a 64-point IFFT (`np.fft.ifft`). Because only multiples-of-4 subcarriers
         are used, this 64-sample output automatically consists of 4 identical copies
         of a 16-sample base pattern!
      3. Slice one 16-sample period and repeat (`np.tile`) it 10 times -> 160 samples.
    """
    # Step 1: Build the 64-subcarrier frequency vector
    X_stf = subcarriers_to_ifft_bins(STF_ACTIVE_K, STF_ACTIVE_VALS)

    # Step 2: Convert from frequency domain (64 singers) to time domain (64 samples)
    stf_64 = np.fft.ifft(X_stf)

    # Step 3: Take one 16-sample period and repeat it 10 times (10 * 16 = 160 samples)
    one_period = stf_64[:N_STF_PERIOD]
    stf = np.tile(one_period, N_STF_REPS)
    return stf


def generate_ltf() -> tuple[np.ndarray, np.ndarray]:
    """
    Generate the 160-sample Long Training Field (LTF) and single 64-sample reference symbol.

    Structure in IEEE 802.11a (Figure 110):
      LTF = [ GI2 (32 samples) | T1 (64 samples) | T2 (64 samples) ]  -> 160 samples total
    """
    X_ltf = subcarriers_to_ifft_bins(LTF_K, LTF_VALS)
    t_ltf_64 = np.fft.ifft(X_ltf)
    gi2 = t_ltf_64[-N_GI2:]
    ltf = np.concatenate([gi2, t_ltf_64, t_ltf_64])
    return (ltf, t_ltf_64)


def generate_preamble() -> np.ndarray:
    """
    Generate the complete 320-sample (16 us) PLCP preamble: [ STF (160) | LTF (160) ].
    """
    stf = generate_stf()
    ltf, _ = generate_ltf()
    return np.concatenate([stf, ltf])
