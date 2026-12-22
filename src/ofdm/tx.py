"""
IEEE 802.11a OFDM Transmitter: Constellation Mapping, Pilot Insertion, IFFT/CP,
and Complete PLCP Packet Generation.
Reference: IEEE Std 802.11a-1999, Clauses 17.3.5.7-17.3.5.9 (Tables 81-85, Annex G).
"""

import numpy as np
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
    PILOT_BASE,
    PILOT_POLARITY_SEQ,
    PILOT_SUBCARRIERS,
    RATE_PARAMS,
    subcarriers_to_ifft_bins,
)
from ofdm.preamble import generate_preamble

# Gray-coded axis lookup tables per IEEE 802.11a Clause 17.3.5.7 (Tables 82-85).
# Keys are tuple bit patterns on the I (or Q) axis; values are unnormalized integer levels.
_BPSK_MAP = {(0,): -1.0, (1,): 1.0}
_16QAM_AXIS = {(0, 0): -3.0, (0, 1): -1.0, (1, 1): 1.0, (1, 0): 3.0}
_64QAM_AXIS = {
    (0, 0, 0): -7.0,
    (0, 0, 1): -5.0,
    (0, 1, 1): -3.0,
    (0, 1, 0): -1.0,
    (1, 1, 0): 1.0,
    (1, 1, 1): 3.0,
    (1, 0, 1): 5.0,
    (1, 0, 0): 7.0,
}

_MOD_SPEC: dict[str, tuple[int, float]] = {
    "BPSK": (1, 1.0),
    "QPSK": (2, 1.0 / np.sqrt(2.0)),
    "16-QAM": (4, 1.0 / np.sqrt(10.0)),
    "64-QAM": (6, 1.0 / np.sqrt(42.0)),
}


def map_bits_to_symbols(bits: np.ndarray, modulation: str) -> np.ndarray:
    """
    Map coded & interleaved bits to Gray-coded, power-normalized complex symbols.

    Reference: Clause 17.3.5.7 (Equation 20, Tables 81-85, Figure 116).
    Supported `modulation` names: `"BPSK"`, `"QPSK"`, `"16-QAM"`, `"64-QAM"`.
    """
    if modulation not in _MOD_SPEC:
        raise ValueError(
            f"Unsupported modulation '{modulation}'. "
            f"Expected one of {tuple(_MOD_SPEC)}."
        )

    n_bpsc, k_mod = _MOD_SPEC[modulation]
    in_bits = np.asarray(bits, dtype=np.uint8)
    if len(in_bits) % n_bpsc != 0:
        raise ValueError(
            f"Length of bits ({len(in_bits)}) must be a multiple of "
            f"N_BPSC={n_bpsc} for {modulation}."
        )

    grouped = in_bits.reshape(-1, n_bpsc)
    syms = np.empty(len(grouped), dtype=np.complex128)

    if modulation == "BPSK":
        for idx, b in enumerate(grouped):
            syms[idx] = _BPSK_MAP[(int(b[0]),)]
    elif modulation == "QPSK":
        for idx, b in enumerate(grouped):
            i_val = _BPSK_MAP[(int(b[0]),)]
            q_val = _BPSK_MAP[(int(b[1]),)]
            syms[idx] = i_val + 1j * q_val
    elif modulation == "16-QAM":
        for idx, b in enumerate(grouped):
            i_val = _16QAM_AXIS[(int(b[0]), int(b[1]))]
            q_val = _16QAM_AXIS[(int(b[2]), int(b[3]))]
            syms[idx] = i_val + 1j * q_val
    else:  # 64-QAM
        for idx, b in enumerate(grouped):
            i_val = _64QAM_AXIS[(int(b[0]), int(b[1]), int(b[2]))]
            q_val = _64QAM_AXIS[(int(b[3]), int(b[4]), int(b[5]))]
            syms[idx] = i_val + 1j * q_val

    return k_mod * syms


def modulate_ofdm_symbol(data_syms: np.ndarray, symbol_index: int) -> np.ndarray:
    """
    Insert 4 BPSK pilots, perform 64-point IFFT, and prepend 16-sample CP.

    Reference: Clause 17.3.5.8-17.3.5.9 (Equations 24-25, Figure 117).
    Implementation guide:
      1. Cast `syms = np.asarray(data_syms, dtype=np.complex128)` and check
         `len(syms) == 48` (else raise `ValueError`).
      2. Compute the 4 pilot values for this OFDM symbol:
         `pilots = PILOT_POLARITY_SEQ[symbol_index % len(PILOT_POLARITY_SEQ)] * PILOT_BASE`
         (`symbol_index = 0` for SIGNAL; `1, 2, ...` for DATA symbols).
      3. Combine `np.concatenate([DATA_SUBCARRIERS, PILOT_SUBCARRIERS])` and
         `np.concatenate([syms, pilots])`, then call `subcarriers_to_ifft_bins(...)`
         to form the 64-element frequency-domain vector (DC k=0 and guards stay 0).
      4. Compute `time_64 = np.fft.ifft(ifft_in)`.
      5. Prepend the 16-sample cyclic prefix `cp = time_64[-N_CP:]` and return
         `np.concatenate([cp, time_64])` (80 complex samples, 4.0 us).
    """
    syms = np.asarray(data_syms, dtype=np.complex128)
    if len(syms) != 48:
        raise ValueError(
            f"Expected 48 data symbols for one OFDM symbol, got {len(syms)}."
        )
    pilots = PILOT_POLARITY_SEQ[symbol_index % len(PILOT_POLARITY_SEQ)] * PILOT_BASE
    ifft_in = subcarriers_to_ifft_bins(
        np.concatenate([DATA_SUBCARRIERS, PILOT_SUBCARRIERS]),
        np.concatenate([syms, pilots]),
    )
    time_64 = np.fft.ifft(ifft_in)
    cp = time_64[-N_CP:]
    return np.concatenate([cp, time_64])


def generate_packet(
    psdu_bytes: bytes,
    rate_mbps: int,
    scrambler_seed: int = 0b1011101,
) -> np.ndarray:
    """
    Generate a complete IEEE 802.11a complex baseband PPDU packet.

    Structure: `[ STF (160) | LTF (160) | SIGNAL (80) | DATA (80 * N_SYM) ]`
    using the normative rectangular OFDM pulse window (Clause 17.3.2.4).
    Implementation guide:
      1. Validate `rate_mbps in RATE_PARAMS` (else raise `ValueError`) and
         fetch `params = RATE_PARAMS[rate_mbps]`.
      2. Generate the 320-sample preamble via `preamble = generate_preamble()`.
      3. Build the 80-sample SIGNAL OFDM symbol (`symbol_index=0`, always BPSK R=1/2):
         `build_signal_bits(rate_mbps, len(psdu_bytes))` ->
         `convolutional_encode(..., "1/2")` -> `interleave(..., 1, 48)` ->
         `map_bits_to_symbols(..., "BPSK")` -> `modulate_ofdm_symbol(..., symbol_index=0)`.
      4. Build the DATA OFDM symbols (`symbol_index = 1, 2, ..., n_sym`):
         `prepare_data_bits(psdu_bytes, rate_mbps, scrambler_seed)` ->
         `convolutional_encode(..., params["coding_rate"])` ->
         `interleave(..., params["n_bpsc"], params["n_cbps"])` ->
         `map_bits_to_symbols(..., params["modulation"])`, then slice into
         48-symbol chunks `data_syms[m * 48 : (m + 1) * 48]` and call
         `modulate_ofdm_symbol(chunk, symbol_index=m + 1)`.
      5. Concatenate `[preamble, signal_sym, *data_ofdm_syms]` into one 1D
         `np.complex128` array of length `320 + 80 + 80 * n_sym`.
    """
    if rate_mbps not in RATE_PARAMS:
        raise ValueError(f"Unsupported 802.11a rate: {rate_mbps} Mbps.")
    params = RATE_PARAMS[rate_mbps]

    preamble = generate_preamble()
    
    signal_bits = build_signal_bits(rate_mbps, len(psdu_bytes))
    signal_encoded = convolutional_encode(signal_bits, coding_rate="1/2")
    signal_interleaved = interleave(signal_encoded, n_bpsc=1, n_cbps=48)
    signal_syms = map_bits_to_symbols(signal_interleaved, modulation="BPSK")
    signal_sym = modulate_ofdm_symbol(signal_syms, symbol_index=0)

    data_bits = prepare_data_bits(psdu_bytes, rate_mbps, scrambler_seed)
    data_encoded = convolutional_encode(data_bits, coding_rate=params["coding_rate"])
    data_interleaved = interleave(data_encoded, n_bpsc=params["n_bpsc"], n_cbps=params["n_cbps"])
    data_syms = map_bits_to_symbols(data_interleaved, modulation=params["modulation"])
    data_ofdm_syms = [modulate_ofdm_symbol(data_syms[m * 48 : (m + 1) * 48], symbol_index=m + 1) for m in range(len(data_syms) // 48)]

    frame = np.concatenate([preamble, signal_sym] + data_ofdm_syms)
    return frame

