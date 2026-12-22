"""
IEEE 802.11a Physical-Layer Constants and Training Sequences.
Reference: IEEE Std 802.11a-1999, Clause 17.3 (Tables 78-81, Equations 6 & 8).
"""

import numpy as np

# Sampling and FFT/Timing parameters (Clause 17.3.2.3, Table 79)
FS = 20_000_000.0        # Baseband sampling rate: 20 MHz (1 sample = 50 ns)
N_FFT = 64               # IFFT / FFT size (3.2 us)
N_CP = 16                # Normal cyclic prefix length (0.8 us)
N_SYM = N_FFT + N_CP     # Total samples per OFDM symbol (80 samples = 4.0 us)

# Preamble parameters (Clause 17.3.3, Figure 110)
N_STF_PERIOD = 16        # One short training symbol length (0.8 us)
N_STF_REPS = 10          # Number of short symbol repetitions (10 * 16 = 160 samples)
N_GI2 = 32               # Double-length guard interval for LTF (1.6 us)
N_LTF_SYM = 64           # Single LTF symbol length (3.2 us)
N_PREAMBLE = 320         # Total preamble length: 160 (STF) + 160 (LTF)

# Subcarrier index lists (logical frequency offset k in [-26, +26])
PILOT_SUBCARRIERS = np.array([-21, -7, 7, 21], dtype=int)
DATA_SUBCARRIERS = np.array(
    [k for k in range(-26, 27) if k != 0 and k not in (-21, -7, 7, 21)],
    dtype=int,
)

# Short Training Sequence S_{-26..26} (Clause 17.3.3, Equation 6)
# Only multiples of 4 are non-zero, which forces the time-domain waveform
# to repeat every N_FFT / 4 = 16 samples!
STF_ACTIVE_K = np.array([-24, -20, -16, -12, -8, -4, 4, 8, 12, 16, 20, 24], dtype=int)
STF_ACTIVE_VALS = np.sqrt(13.0 / 6.0) * np.array(
    [
        1 + 1j, -1 - 1j,  1 + 1j, -1 - 1j, -1 - 1j,  1 + 1j,
       -1 - 1j, -1 - 1j,  1 + 1j,  1 + 1j,  1 + 1j,  1 + 1j,
    ],
    dtype=np.complex128,
)

# Long Training Sequence L_{-26..26} (Clause 17.3.3, Equation 8)
# Covers all 53 subcarriers from k = -26 to k = +26 (with 0 at DC k = 0).
LTF_K = np.arange(-26, 27, dtype=int)
LTF_VALS = np.array(
    [
        1,  1, -1, -1,  1,  1, -1,  1, -1,  1,  1,  1,  1,
        1,  1, -1, -1,  1,  1, -1,  1, -1,  1,  1,  1,  1,
        0,
        1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1, -1, -1,
       -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1,  1,  1,
    ],
    dtype=np.complex128,
)


def subcarriers_to_ifft_bins(k_indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    """
    Map logical subcarrier numbers k in [-26, +26] into a 64-point IFFT input vector.

    Per IEEE 802.11a Figure 109 (Clause 17.3.2.5):
      - Bin 0        -> DC (k = 0), set to 0
      - Bins 1..26   -> positive subcarriers k = +1..+26
      - Bins 27..37  -> guard subcarriers (zeros)
      - Bins 38..63  -> negative subcarriers k = -26..-1 (note: k % 64 maps -26 -> 38, -1 -> 63)
    """
    ifft_in = np.zeros(N_FFT, dtype=np.complex128)
    ifft_in[k_indices % N_FFT] = values
    return ifft_in


# Rate-dependent parameters (Clause 17.3.2.2 Table 78, 17.3.4 Table 80, 17.3.5.7 Table 81)
RATE_PARAMS: dict[int, dict] = {
    6: {
        "rate_bits": (1, 1, 0, 1),
        "modulation": "BPSK",
        "coding_rate": "1/2",
        "n_bpsc": 1,
        "n_cbps": 48,
        "n_dbps": 24,
        "k_mod": 1.0,
    },
    9: {
        "rate_bits": (1, 1, 1, 1),
        "modulation": "BPSK",
        "coding_rate": "3/4",
        "n_bpsc": 1,
        "n_cbps": 48,
        "n_dbps": 36,
        "k_mod": 1.0,
    },
    12: {
        "rate_bits": (0, 1, 0, 1),
        "modulation": "QPSK",
        "coding_rate": "1/2",
        "n_bpsc": 2,
        "n_cbps": 96,
        "n_dbps": 48,
        "k_mod": 1.0 / np.sqrt(2.0),
    },
    18: {
        "rate_bits": (0, 1, 1, 1),
        "modulation": "QPSK",
        "coding_rate": "3/4",
        "n_bpsc": 2,
        "n_cbps": 96,
        "n_dbps": 72,
        "k_mod": 1.0 / np.sqrt(2.0),
    },
    24: {
        "rate_bits": (1, 0, 0, 1),
        "modulation": "16-QAM",
        "coding_rate": "1/2",
        "n_bpsc": 4,
        "n_cbps": 192,
        "n_dbps": 96,
        "k_mod": 1.0 / np.sqrt(10.0),
    },
    36: {
        "rate_bits": (1, 0, 1, 1),
        "modulation": "16-QAM",
        "coding_rate": "3/4",
        "n_bpsc": 4,
        "n_cbps": 192,
        "n_dbps": 144,
        "k_mod": 1.0 / np.sqrt(10.0),
    },
    48: {
        "rate_bits": (0, 0, 0, 1),
        "modulation": "64-QAM",
        "coding_rate": "2/3",
        "n_bpsc": 6,
        "n_cbps": 288,
        "n_dbps": 192,
        "k_mod": 1.0 / np.sqrt(42.0),
    },
    54: {
        "rate_bits": (0, 0, 1, 1),
        "modulation": "64-QAM",
        "coding_rate": "3/4",
        "n_bpsc": 6,
        "n_cbps": 288,
        "n_dbps": 216,
        "k_mod": 1.0 / np.sqrt(42.0),
    },
}

# Base pilot values at subcarriers [-21, -7, +7, +21] (Clause 17.3.5.9 Equation 24)
PILOT_BASE = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.complex128)

# 127-element pilot polarity sequence p_{0..126} (Clause 17.3.5.9 Equation 25)
PILOT_POLARITY_SEQ = np.array(
    [
        1, 1, 1, 1, -1, -1, -1, 1, -1, -1, -1, -1, 1, 1, -1, 1,
        -1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, -1, 1,
        1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, 1, -1, -1, -1, 1,
        -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1,
        -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, -1,
        -1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1,
        -1, -1, -1, -1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1, -1,
        -1, 1, -1, -1, -1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
    ],
    dtype=np.float64,
)
