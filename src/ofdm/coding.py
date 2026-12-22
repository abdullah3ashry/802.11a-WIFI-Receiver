"""
IEEE 802.11a PLCP Bit-Level Processing: SIGNAL Field, Scrambler, DATA Framing,
Convolutional Encoder, and Two-Step Block Interleaver.
Reference: IEEE Std 802.11a-1999, Clauses 17.3.4 & 17.3.5 (Annex G.4-G.6).
"""

import math
import numpy as np
from ofdm.constants import RATE_PARAMS


def build_signal_bits(rate_mbps: int, length_bytes: int) -> np.ndarray:
    """
    Construct the 24-bit uncoded PLCP SIGNAL field (Clause 17.3.4, Figure 111).

    Bit assignment (transmit order, bit 0 first):
      - Bits 0..3   : R1..R4 from Table 80 (`RATE_PARAMS[rate_mbps]["rate_bits"]`)
      - Bit  4      : Reserved (0)
      - Bits 5..16  : 12-bit PSDU LENGTH in octets, LSB first
      - Bit  17     : Even parity over bits 0..16
      - Bits 18..23 : 6 zero SIGNAL TAIL bits
    """
    if rate_mbps not in RATE_PARAMS:
        raise ValueError(f"Unsupported 802.11a rate: {rate_mbps} Mbps.")
    if not (1 <= length_bytes <= 4095):
        raise ValueError("length_bytes must be in [1, 4095].")

    bits = np.zeros(24, dtype=np.uint8)
    bits[0:4] = RATE_PARAMS[rate_mbps]["rate_bits"]
    bits[4] = 0
    for b in range(12):
        bits[5 + b] = (length_bytes >> b) & 1
    bits[17] = int(np.sum(bits[:17]) % 2)
    # Bits 18..23 remain 0 (SIGNAL TAIL)
    return bits


def scramble(bits: np.ndarray, init_state: int = 0b1011101) -> np.ndarray:
    """
    Frame-synchronous length-127 scrambler / descrambler (Clause 17.3.5.4, Figure 113).

    Generator polynomial: S(x) = x^7 + x^4 + 1.
    `init_state` is a non-zero 7-bit integer [X7, X6, X5, X4, X3, X2, X1] where
    the MSB corresponds to X7 (leftmost stage in Figure 113). Because the LFSR
    keystream depends only on `init_state`, calling `scramble()` twice with the
    same `init_state` recovers the original bits.
    """
    if not (1 <= init_state <= 127):
        raise ValueError("init_state must be a 7-bit non-zero integer (1..127).")

    in_bits = np.asarray(bits, dtype=np.uint8)
    reg = [(init_state >> shift) & 1 for shift in range(6, -1, -1)]
    out = np.empty(len(in_bits), dtype=np.uint8)

    for idx, bit in enumerate(in_bits):
        ks = reg[0] ^ reg[3]
        out[idx] = int(bit) ^ ks
        reg = reg[1:] + [ks]

    return out


def prepare_data_bits(
    psdu_bytes: bytes,
    rate_mbps: int,
    scrambler_seed: int = 0b1011101,
) -> np.ndarray:
    """
    Build and scramble the PLCP DATA bit stream (Clause 17.3.5.1-17.3.5.4).

    Steps:
      1. Compute N_SYM = ceil((16 + 8 * LENGTH + 6) / N_DBPS), N_DATA = N_SYM * N_DBPS.
      2. Assemble [16 zero SERVICE bits | PSDU octets (LSB first) | 6 TAIL zeros | PAD zeros].
      3. Scramble all N_DATA bits using `scrambler_seed`.
      4. Per Clause 17.3.5.2, replace the 6 scrambled TAIL bits at indices
         [16 + 8 * LENGTH : 16 + 8 * LENGTH + 6] with nonscrambled zero bits so
         the convolutional encoder returns cleanly to the zero state.
    """
    if rate_mbps not in RATE_PARAMS:
        raise ValueError(f"Unsupported 802.11a rate: {rate_mbps} Mbps.")
    length = len(psdu_bytes)
    if not (1 <= length <= 4095):
        raise ValueError("psdu_bytes length must be in [1, 4095] octets.")

    n_dbps = RATE_PARAMS[rate_mbps]["n_dbps"]
    n_sym = math.ceil((16 + 8 * length + 6) / n_dbps)
    n_data = n_sym * n_dbps

    raw = np.zeros(n_data, dtype=np.uint8)
    offset = 16  # 16 zero SERVICE bits precede PSDU
    for byte in psdu_bytes:
        for b in range(8):
            raw[offset] = (byte >> b) & 1
            offset += 1

    scrambled = scramble(raw, init_state=scrambler_seed)
    tail_start = 16 + 8 * length
    scrambled[tail_start : tail_start + 6] = 0
    return scrambled


def convolutional_encode(bits: np.ndarray, coding_rate: str = "1/2") -> np.ndarray:
    """
    Encode input bits using the IEEE 802.11a K=7 convolutional code + puncturing.

    Reference: Clause 17.3.5.5 (Figures 114 & 115, Table 86).
      - Mother code rate R = 1/2, constraint length K = 7 (6-bit shift register
        initialized to all zeros).
      - Generator polynomials:
          g0 = 133_8 = [1, 0, 1, 1, 0, 1, 1]  -> output bit A
          g1 = 171_8 = [1, 1, 1, 1, 0, 0, 1]  -> output bit B
        For each input bit `b`, form `window = [b] + reg`, compute
        `a = sum(w * g for w, g in zip(window, g0)) % 2` and `b_out` similarly,
        emit `[a, b_out]`, then shift `reg = [b] + reg[:-1]`.
      - Puncturing patterns (Figure 115):
          * "1/2": keep all [A, B]
          * "2/3": per 4 raw bits [A0, B0, A1, B1] -> keep [A0, B0, A1] (omit B1)
          * "3/4": per 6 raw bits [A0, B0, A1, B1, A2, B2] -> keep [A0, B0, A1, B2]
          * Any other `coding_rate` -> raise `ValueError`.
    """
    if coding_rate not in ("1/2", "2/3", "3/4"):
        raise ValueError(f"Unsupported coding_rate: {coding_rate}.")
    K = 7
    g0 = np.array([1, 0, 1, 1, 0, 1, 1], dtype=np.uint8)
    g1 = np.array([1, 1, 1, 1, 0, 0, 1], dtype=np.uint8)
    reg = np.zeros(K - 1, dtype=np.uint8)
    out_bits = []
    for b in bits:
        window = np.concatenate(([b], reg))
        a = np.sum(window * g0) % 2
        b_out = np.sum(window * g1) % 2
        out_bits.extend([a, b_out])
        reg = np.concatenate(([b], reg[:-1]))
    if coding_rate == "1/2":
        return np.array(out_bits, dtype=np.uint8)
    elif coding_rate == "2/3":
        # Keep [A0, B0, A1] for every 4 raw bits (omit B1)
        punctured = []
        for i in range(0, len(out_bits), 4):
            punctured.extend(out_bits[i:i+3])  # A0, B0, A1
        return np.array(punctured, dtype=np.uint8)
    elif coding_rate == "3/4":
        # Keep [A0, B0, A1, B2] for every 6 raw bits (omit B1, A2)
        punctured = [bit for idx, bit in enumerate(out_bits) if (idx % 6) in (0, 1, 2, 5)]
        return np.array(punctured, dtype=np.uint8)

def interleave(bits: np.ndarray, n_bpsc: int, n_cbps: int) -> np.ndarray:
    """
    Apply the IEEE 802.11a two-step block interleaver per N_CBPS-bit OFDM symbol.

    Reference: Clause 17.3.5.6 Equations (15)-(17).
    Implementation guide:
      1. Cast `in_bits = np.asarray(bits, dtype=np.uint8)`.
      2. If `len(in_bits) % n_cbps != 0`, raise `ValueError`.
      3. Process each `n_cbps`-bit block independently:
           - First permutation (Eq. 15), for `k = 0..n_cbps - 1`:
               `i = (n_cbps // 16) * (k % 16) + (k // 16)`
               `after1[i] = block[k]`
           - Second permutation (Eq. 16-17), with `s = max(n_bpsc // 2, 1)`,
             for `i = 0..n_cbps - 1`:
               `j = s * (i // s) + (i + n_cbps - (16 * i // n_cbps)) % s`
               `after2[j] = after1[i]`
      4. Concatenate all interleaved blocks into a `np.uint8` array.
    """
    in_bits = np.asarray(bits, dtype=np.uint8)
    if len(in_bits) % n_cbps != 0:
        raise ValueError(f"Length of bits ({len(in_bits)}) must be a multiple of n_cbps ({n_cbps}).")
    out = np.empty_like(in_bits)
    for block_start in range(0, len(in_bits), n_cbps):
        block = in_bits[block_start:block_start + n_cbps]
        after1 = np.empty(n_cbps, dtype=np.uint8)
        for k in range(n_cbps):
            i = (n_cbps // 16) * (k % 16) + (k // 16)
            after1[i] = block[k]
        s = max(n_bpsc // 2, 1)
        after2 = np.empty(n_cbps, dtype=np.uint8)
        for i in range(n_cbps):
            j = s * (i // s) + (i + n_cbps - (16 * i // n_cbps)) % s
            after2[j] = after1[i]
        out[block_start:block_start + n_cbps] = after2
    return out