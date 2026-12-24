"""
IEEE 802.11a Data Recovery: Constellation Demapping, Deinterleaving,
Viterbi Decoding, SIGNAL Header Parsing, and Descrambling.
Reference: CIE 478 Project Specification, Section 4.7 (Task 7) and
IEEE Std 802.11a-1999, Clauses 17.3.4-17.3.5.
"""

import numpy as np
from ofdm.coding import scramble
from ofdm.constants import RATE_PARAMS

_MOD_SPEC: dict[str, tuple[int, float]] = {
    "BPSK": (1, 1.0),
    "QPSK": (2, 1.0 / np.sqrt(2.0)),
    "16-QAM": (4, 1.0 / np.sqrt(10.0)),
    "64-QAM": (6, 1.0 / np.sqrt(42.0)),
}

_RATE_BITS_TO_MBPS: dict[tuple[int, int, int, int], int] = {
    params["rate_bits"]: rate for rate, params in RATE_PARAMS.items()
}

# 1D Gray-coded PAM level sets (S0, S1) per bit position matching tx.py Tables 82-85.
_PAM2_SETS: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-1.0]), np.array([1.0])),
)

_PAM4_SETS: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-3.0, -1.0]), np.array([1.0, 3.0])),
    (np.array([-3.0, 3.0]), np.array([-1.0, 1.0])),
)

_PAM8_SETS: tuple[tuple[np.ndarray, np.ndarray], ...] = (
    (np.array([-7.0, -5.0, -3.0, -1.0]), np.array([1.0, 3.0, 5.0, 7.0])),
    (np.array([-7.0, -5.0, 5.0, 7.0]), np.array([-3.0, -1.0, 1.0, 3.0])),
    (np.array([-7.0, -1.0, 1.0, 7.0]), np.array([-5.0, -3.0, 3.0, 5.0])),
)


def _pam_axis_soft_bits(
    axis_vals: np.ndarray,
    bit_sets: tuple[tuple[np.ndarray, np.ndarray], ...],
) -> np.ndarray:
    """Compute max-log soft bit metrics `0.25 * (min_{s in S0} (v-s)^2 - min_{s in S1} (v-s)^2)`."""
    cols = []
    for s0, s1 in bit_sets:
        d0_sq = np.min((axis_vals[:, None] - s0[None, :]) ** 2, axis=1)
        d1_sq = np.min((axis_vals[:, None] - s1[None, :]) ** 2, axis=1)
        cols.append(0.25 * (d0_sq - d1_sq))
    return np.column_stack(cols)


def demap_symbols_soft(
    symbols: np.ndarray,
    modulation: str,
    csi_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Soft-demap equalized complex symbols into max-log LLR-like bit metrics.

    Positive soft values favor bit `1`; negative soft values favor bit `0`.
    Decomposes square QAM into independent I and Q PAM axes using the exact
    IEEE 802.11a Clause 17.3.5.7 Gray mapping (Tables 82-85). When `csi_weights`
    (e.g., `|H[k]|^2`) is provided, each symbol's bit metrics are scaled by its
    channel reliability so deeply faded subcarriers contribute less to soft Viterbi.

    Parameters
    ----------
    symbols : np.ndarray
        1D complex array of equalized constellation symbols.
    modulation : str
        One of `"BPSK"`, `"QPSK"`, `"16-QAM"`, or `"64-QAM"`.
    csi_weights : np.ndarray | None, optional
        Optional 1D array of finite non-negative per-symbol reliability weights
        with the same length as `symbols`.

    Returns
    -------
    soft_bits : np.ndarray (float64)
        1D array of soft bit metrics of length `len(symbols) * n_bpsc`.
    """
    if modulation not in _MOD_SPEC:
        raise ValueError(
            f"Unsupported modulation '{modulation}'. "
            f"Expected one of {tuple(_MOD_SPEC)}."
        )

    syms = np.asarray(symbols, dtype=np.complex128)
    if syms.ndim != 1:
        raise ValueError("symbols must be a 1D array.")

    n_bpsc, k_mod = _MOD_SPEC[modulation]
    if csi_weights is not None:
        weights = np.asarray(csi_weights, dtype=np.float64)
        if (
            weights.ndim != 1
            or len(weights) != len(syms)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0.0)
        ):
            raise ValueError(
                "csi_weights must be a 1D array of finite non-negative values "
                "matching len(symbols)."
            )
    else:
        weights = None

    if len(syms) == 0:
        return np.empty(0, dtype=np.float64)

    u = syms / k_mod
    if modulation == "BPSK":
        soft_matrix = _pam_axis_soft_bits(u.real, _PAM2_SETS)
    elif modulation == "QPSK":
        soft_matrix = np.hstack(
            [
                _pam_axis_soft_bits(u.real, _PAM2_SETS),
                _pam_axis_soft_bits(u.imag, _PAM2_SETS),
            ]
        )
    elif modulation == "16-QAM":
        soft_matrix = np.hstack(
            [
                _pam_axis_soft_bits(u.real, _PAM4_SETS),
                _pam_axis_soft_bits(u.imag, _PAM4_SETS),
            ]
        )
    else:  # 64-QAM
        soft_matrix = np.hstack(
            [
                _pam_axis_soft_bits(u.real, _PAM8_SETS),
                _pam_axis_soft_bits(u.imag, _PAM8_SETS),
            ]
        )

    if weights is not None:
        soft_matrix *= weights[:, None]

    return soft_matrix.reshape(-1).astype(np.float64)


def demap_symbols_hard(symbols: np.ndarray, modulation: str) -> np.ndarray:
    """
    Hard-demap equalized complex symbols into binary bits (`uint8`).

    Parameters
    ----------
    symbols : np.ndarray
        1D complex array of equalized constellation symbols.
    modulation : str
        One of `"BPSK"`, `"QPSK"`, `"16-QAM"`, or `"64-QAM"`.

    Returns
    -------
    bits : np.ndarray (uint8)
        1D binary array of length `len(symbols) * n_bpsc`.
    """
    soft = demap_symbols_soft(symbols, modulation)
    return (soft >= 0.0).astype(np.uint8)


def deinterleave(values: np.ndarray, n_bpsc: int, n_cbps: int) -> np.ndarray:
    """
    Invert the IEEE 802.11a two-step block interleaver per N_CBPS-bit OFDM symbol.

    Reference: IEEE Std 802.11a-1999, Clause 17.3.5.6 Equations (18)-(19).
    Works identically on both hard `uint8` bits and soft `float64` LLR metrics,
    preserving the input element dtype.

    Parameters
    ----------
    values : np.ndarray
        1D array of interleaved hard bits (`uint8`) or soft bit metrics (`float64`),
        whose length is a multiple of `n_cbps`.
    n_bpsc : int
        Coded bits per subcarrier (`1`, `2`, `4`, or `6`).
    n_cbps : int
        Coded bits per OFDM symbol (`48`, `96`, `192`, or `288`).

    Returns
    -------
    out : np.ndarray
        Deinterleaved 1D array with the same shape and dtype as `values`.

    Implementation guide:
      1. Cast `in_arr = np.asarray(values)`. Validate `in_arr.ndim == 1`,
         `n_bpsc > 0`, `n_cbps > 0`, `n_cbps % 16 == 0`, and
         `len(in_arr) % n_cbps == 0` (raising `ValueError` otherwise).
      2. Allocate `out = np.empty_like(in_arr)` and set `s = max(n_bpsc // 2, 1)`.
      3. For each `n_cbps`-element block `block = in_arr[start : start + n_cbps]`:
           - Inverse of 2nd permutation (Eq. 18), for `j = 0..n_cbps - 1`:
               `i = s * (j // s) + (j + (16 * j // n_cbps)) % s`
               `after_inv2[i] = block[j]`
           - Inverse of 1st permutation (Eq. 19), for `i = 0..n_cbps - 1`:
               `k = 16 * i - (n_cbps - 1) * (16 * i // n_cbps)`
               `after_inv1[k] = after_inv2[i]`
           - Store `out[start : start + n_cbps] = after_inv1`.
      4. Return `out`.
    """
    in_arr = np.asarray(values)
    if in_arr.ndim != 1:
        raise ValueError("values must be a 1D array.")
    if n_bpsc <= 0:
        raise ValueError("n_bpsc must be positive.")
    if n_cbps <= 0 or n_cbps % 16 != 0:
        raise ValueError("n_cbps must be positive and a multiple of 16.")
    if len(in_arr) % n_cbps != 0:
        raise ValueError(
            f"Length of values ({len(in_arr)}) must be a multiple of n_cbps ({n_cbps})."
        )
    out = np.empty_like(in_arr)
    s = max(n_bpsc // 2, 1)
    for start in range(0, len(in_arr), n_cbps):
        block = in_arr[start : start + n_cbps]
        after_inv2 = np.empty(n_cbps, dtype=in_arr.dtype)
        for j in range(n_cbps):
            i = s * (j // s) + (j + (16 * j // n_cbps)) % s
            after_inv2[i] = block[j]
        after_inv1 = np.empty(n_cbps, dtype=in_arr.dtype)
        for i in range(n_cbps):
            k = 16 * i - (n_cbps - 1) * (16 * i // n_cbps)
            after_inv1[k] = after_inv2[i]
        out[start : start + n_cbps] = after_inv1
    return out


def depuncture(
    values: np.ndarray,
    coding_rate: str = "1/2",
    soft: bool = True,
) -> np.ndarray:
    """
    Reverse IEEE 802.11a puncturing by inserting 0.0 erasures at omitted positions.

    Reference: IEEE Std 802.11a-1999, Clause 17.3.5.5 (Figure 115, Table 86),
    inverting `convolutional_encode()` in `src/ofdm/coding.py`.

    Puncturing maps the rate-1/2 mother-code pairs `[A0, B0, A1, B1, A2, B2, ...]` as:
      - `"1/2"`: keep all `[A, B]` (2 -> 2)
      - `"2/3"`: keep `[A0, B0, A1]` and omit `B1` (3 -> 4, erasure at index 3)
      - `"3/4"`: keep `[A0, B0, A1, B2]` and omit `B1, A2` (4 -> 6, erasures at 3, 4)

    When `soft=False`, binary `{0, 1}` bits are mapped to bipolar `{-1.0, +1.0}`
    (`2*b - 1`) so `0.0` erasures stay strictly neutral between `0` (`-1`) and
    `1` (`+1`) inside the correlation-metric Viterbi decoder.

    Parameters
    ----------
    values : np.ndarray
        1D array of deinterleaved soft LLRs (`soft=True`) or hard `{0, 1}` bits
        (`soft=False`).
    coding_rate : str, optional
        One of `"1/2"`, `"2/3"`, or `"3/4"` (default: `"1/2"`).
    soft : bool, optional
        If True (default), validate finite floats and keep continuous LLR values.
        If False, validate `{0, 1}` inputs and convert to bipolar `{-1.0, +1.0}`.

    Returns
    -------
    mother_metrics : np.ndarray (float64)
        1D array of length `2 * N_steps` with `0.0` at every punctured position.
    """
    if coding_rate not in ("1/2", "2/3", "3/4"):
        raise ValueError(f"Unsupported coding_rate: {coding_rate}.")

    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError("values must be a 1D array.")

    if soft:
        arr = raw.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Soft input values must be finite.")
    else:
        if not np.all((raw == 0) | (raw == 1)):
            raise ValueError("Hard input values (soft=False) must contain only 0 and 1.")
        arr = 2.0 * raw.astype(np.float64) - 1.0

    if coding_rate == "1/2":
        if len(arr) % 2 != 0:
            raise ValueError(
                f"Length of values ({len(arr)}) must be a multiple of 2 for rate 1/2."
            )
        return arr.copy()

    if coding_rate == "2/3":
        if len(arr) % 3 != 0:
            raise ValueError(
                f"Length of values ({len(arr)}) must be a multiple of 3 for rate 2/3."
            )
        n_blocks = len(arr) // 3
        out = np.zeros(n_blocks * 4, dtype=np.float64)
        if n_blocks > 0:
            out.reshape(n_blocks, 4)[:, :3] = arr.reshape(n_blocks, 3)
        return out

    # coding_rate == "3/4"
    if len(arr) % 4 != 0:
        raise ValueError(
            f"Length of values ({len(arr)}) must be a multiple of 4 for rate 3/4."
        )
    n_blocks = len(arr) // 4
    out = np.zeros(n_blocks * 6, dtype=np.float64)
    if n_blocks > 0:
        blocks = arr.reshape(n_blocks, 4)
        out_view = out.reshape(n_blocks, 6)
        out_view[:, 0:3] = blocks[:, 0:3]
        out_view[:, 5] = blocks[:, 3]
    return out


def _build_trellis() -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute the 64-state K=7 IEEE 802.11a convolutional trellis tables.

    Generator polynomials (Clause 17.3.5.5): g0 = 133_8, g1 = 171_8.
    State encoding: 6-bit shift register where MSB (bit 5) is the most recent bit.
    """
    prev_state = np.empty((64, 2), dtype=np.int32)
    branch_out = np.empty((64, 2, 2), dtype=np.float64)
    g0 = 0o133
    g1 = 0o171

    for next_state in range(64):
        in_bit = next_state >> 5
        for dropped in (0, 1):
            ps = ((next_state & 0x1F) << 1) | dropped
            window = (in_bit << 6) | ps
            a = (window & g0).bit_count() & 1
            b = (window & g1).bit_count() & 1
            prev_state[next_state, dropped] = ps
            branch_out[next_state, dropped, 0] = 2.0 * a - 1.0
            branch_out[next_state, dropped, 1] = 2.0 * b - 1.0

    return prev_state, branch_out


_PREV_STATE, _BRANCH_OUT = _build_trellis()


def viterbi_decode(
    values: np.ndarray,
    coding_rate: str = "1/2",
    soft: bool = True,
    terminated: bool = False,
) -> np.ndarray:
    """
    Decode a punctured IEEE 802.11a K=7 convolutional code using Viterbi (ACS).

    Calls `depuncture(values, coding_rate=coding_rate, soft=soft)` to recover
    `2 * N_steps` mother-code soft/bipolar metrics, then runs Add-Compare-Select
    over the 64-state trellis (`_PREV_STATE`, `_BRANCH_OUT`) maximizing the
    correlation metric `r_a * c_a + r_b * c_b` (punctured `0.0` erasures naturally
    contribute `0.0` to both candidate branches).

    Why `terminated` differs between SIGNAL and DATA:
      - `SIGNAL` (24 bits) ends with 6 zero SIGNAL TAIL bits, so the encoder always
        returns to state `0` (`terminated=True`).
      - `DATA` has 6 zero TAIL bits *followed by scrambled PAD bits* before the end
        of the last OFDM symbol, so the final trellis state at the end of the coded
        buffer is NOT necessarily `0` (`terminated=False`, pick argmax over all 64).

    Parameters
    ----------
    values : np.ndarray
        1D array of deinterleaved soft LLRs (`soft=True`) or hard `{0, 1}` bits
        (`soft=False`).
    coding_rate : str, optional
        One of `"1/2"`, `"2/3"`, or `"3/4"` (default: `"1/2"`).
    soft : bool, optional
        Passed to `depuncture()` (default: `True`).
    terminated : bool, optional
        If True, traceback starts from state `0`; if False (default), traceback
        starts from `int(np.argmax(path_metrics))`.

    Returns
    -------
    decoded_bits : np.ndarray (uint8)
        1D decoded bit array of length `len(mother_metrics) // 2`.

    Implementation guide:
      1. Call `mother = depuncture(values, coding_rate=coding_rate, soft=soft)`.
         Compute `n_steps = len(mother) // 2`. If `n_steps == 0`, return
         `np.empty(0, dtype=np.uint8)`.
      2. Reshape `pairs = mother.reshape(n_steps, 2)`.
      3. Initialize `path_metrics = np.full(64, -np.inf, dtype=np.float64)` and set
         `path_metrics[0] = 0.0` (encoder starts in all-zero state).
         Allocate `survivors = np.empty((n_steps, 64), dtype=np.int32)`.
      4. Loop `for t in range(n_steps):`
           - `r_a, r_b = pairs[t]`
           - `branch_metrics = r_a * _BRANCH_OUT[:, :, 0] + r_b * _BRANCH_OUT[:, :, 1]`
             (shape `(64, 2)`)
           - `cand = path_metrics[_PREV_STATE] + branch_metrics` (shape `(64, 2)`)
           - `best_branch = np.argmax(cand, axis=1)` (0 or 1 for each next_state)
           - `path_metrics = cand[np.arange(64), best_branch]`
           - `survivors[t] = _PREV_STATE[np.arange(64), best_branch]`
      5. Choose final state:
         `state = 0 if terminated else int(np.argmax(path_metrics))`.
      6. Traceback from `t = n_steps - 1` down to `0`:
         - Allocate `decoded = np.empty(n_steps, dtype=np.uint8)`
         - `for t in range(n_steps - 1, -1, -1):`
               `decoded[t] = state >> 5`
               `state = int(survivors[t, state])`
         - Return `decoded`.
    """
    mother = depuncture(values, coding_rate=coding_rate, soft=soft)
    n_steps = len(mother) // 2
    if n_steps == 0:
        return np.empty(0, dtype=np.uint8)
    pairs = mother.reshape(n_steps, 2)
    path_metrics = np.full(64, -np.inf, dtype=np.float64)
    path_metrics[0] = 0.0
    survivors = np.empty((n_steps, 64), dtype=np.int32)
    for t in range(n_steps):
        r_a, r_b = pairs[t]
        branch_metrics = r_a * _BRANCH_OUT[:, :, 0] + r_b * _BRANCH_OUT[:, :, 1]
        cand = path_metrics[_PREV_STATE] + branch_metrics
        best_branch = np.argmax(cand, axis=1)
        path_metrics = cand[np.arange(64), best_branch]
        survivors[t] = _PREV_STATE[np.arange(64), best_branch]
    state = 0 if terminated else int(np.argmax(path_metrics))
    decoded = np.empty(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        decoded[t] = state >> 5
        state = int(survivors[t, state])
    return decoded


def parse_signal_bits(bits: np.ndarray) -> tuple[int, int, bool]:
    """
    Parse and validate the 24-bit decoded PLCP SIGNAL field.

    Reference: IEEE Std 802.11a-1999, Clause 17.3.4 (Figure 111, Table 80),
    inverting `build_signal_bits()` in `src/ofdm/coding.py`:
      - Bits 0..3   : R1..R4 rate code (`_RATE_BITS_TO_MBPS`)
      - Bit  4      : Reserved (must be 0)
      - Bits 5..16  : 12-bit PSDU LENGTH in octets, LSB first (`1..4095`)
      - Bit  17     : Even parity over bits 0..16
      - Bits 18..23 : 6 zero SIGNAL TAIL bits

    Parameters
    ----------
    bits : np.ndarray
        1D binary array of 24 decoded SIGNAL bits (`0` or `1`).

    Returns
    -------
    rate_mbps : int
        Decoded data rate in Mbps (or `0` if bits 0..3 are not a valid 802.11a rate).
    length_bytes : int
        Decoded PSDU length in octets (`0..4095`).
    is_valid : bool
        True iff rate is valid, reserved bit is 0, length is in `[1, 4095]`,
        even parity passes, and all 6 tail bits are 0.
    """
    raw = np.asarray(bits)
    if raw.ndim != 1 or len(raw) != 24:
        raise ValueError(f"bits must be a 1D array of length 24, got shape {raw.shape}.")
    if not np.all((raw == 0) | (raw == 1)):
        raise ValueError("bits must contain only binary values 0 and 1.")

    b = raw.astype(np.uint8)
    rate_key = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
    rate_mbps = _RATE_BITS_TO_MBPS.get(rate_key, 0)
    length_bytes = sum(int(b[5 + i]) << i for i in range(12))

    rate_ok = rate_mbps in RATE_PARAMS
    reserved_ok = int(b[4]) == 0
    length_ok = 1 <= length_bytes <= 4095
    parity_ok = (int(np.sum(b[:17])) % 2) == int(b[17])
    tail_ok = bool(np.all(b[18:24] == 0))
    is_valid = rate_ok and reserved_ok and length_ok and parity_ok and tail_ok

    return rate_mbps, length_bytes, is_valid


def recover_psdu(
    decoded_data_bits: np.ndarray,
    length_bytes: int,
) -> tuple[bytes, int]:
    """
    Recover the scrambler seed, descramble DATA bits, and extract PSDU octets.

    Reference: IEEE Std 802.11a-1999, Clause 17.3.5.1-17.3.5.4 (Figure 113),
    inverting `prepare_data_bits()` in `src/ofdm/coding.py`.

    Because the first 16 SERVICE bits are transmitted as all zeros before
    scrambling, the first 7 scrambled DATA bits `[ks_0..ks_6]` equal the LFSR
    state after 7 clock ticks. Stepping the scrambler LFSR (`S(x) = x^7 + x^4 + 1`)
    backward 7 times (`reg = [reg[6] ^ reg[2]] + reg[:6]`) recovers the original
    7-bit `scrambler_seed` `[X7..X1]`, and calling `scramble(bits, init_state=seed)`
    descrambles the entire DATA stream.

    Parameters
    ----------
    decoded_data_bits : np.ndarray
        1D binary array of Viterbi-decoded DATA bits (`0` or `1`) of length at
        least `16 + 8 * length_bytes`.
    length_bytes : int
        PSDU length in octets in `[1, 4095]` (from `parse_signal_bits()`).

    Returns
    -------
    psdu : bytes
        Recovered PSDU payload of length `length_bytes`.
    scrambler_seed : int
        Recovered 7-bit scrambler seed in `0..127` (`0` only if severe noise
        corrupted all 7 initial SERVICE bits, in which case descrambling is skipped).

    Implementation guide:
      1. Validate `length_bytes` is an integer (and not `bool`) in `[1, 4095]`
         (else raise `ValueError`).
      2. Cast `raw = np.asarray(decoded_data_bits)` and validate `raw.ndim == 1`,
         binary `{0, 1}`, and `len(raw) >= 16 + 8 * int(length_bytes)` (else `ValueError`).
         Cast `bits = raw.astype(np.uint8)`.
      3. Initialize `reg = [int(x) for x in bits[:7]]`, then step backward 7 times:
           `for _ in range(7): reg = [reg[6] ^ reg[2]] + reg[:6]`
         Convert `reg` (MSB-first `[X7..X1]`) to integer `seed`:
           `seed = sum(bit << (6 - idx) for idx, bit in enumerate(reg))`
      4. If `seed == 0`, set `descrambled = bits.copy()` (cannot pass 0 to `scramble()`).
         Otherwise call `descrambled = scramble(bits, init_state=seed)`.
      5. Slice `psdu_bits = descrambled[16 : 16 + 8 * int(length_bytes)]` and pack
         each 8-bit group LSB-first into bytes:
           `out = bytes(sum(int(psdu_bits[8 * k + b]) << b for b in range(8)) for k in range(int(length_bytes)))`
      6. Return `(out, seed)`.
    """
    if not isinstance(length_bytes, int) or isinstance(length_bytes, bool) or not (1 <= length_bytes <= 4095):
        raise ValueError("length_bytes must be an integer in [1, 4095].")
    raw = np.asarray(decoded_data_bits)
    if raw.ndim != 1 or not np.all((raw == 0) | (raw == 1)) or len(raw) < 16 + 8 * length_bytes:
        raise ValueError(
            "decoded_data_bits must be a 1D binary array of length at least "
            f"{16 + 8 * length_bytes}."
        )
    bits = raw.astype(np.uint8)
    reg = [int(x) for x in bits[:7]]
    for _ in range(7):
        reg = [reg[6] ^ reg[2]] + reg[:6]
    seed = sum(bit << (6 - idx) for idx, bit in enumerate(reg))
    if seed == 0:
        descrambled = bits.copy()
    else:
        descrambled = scramble(bits, init_state=seed)
    psdu_bits = descrambled[16 : 16 + 8 * length_bytes]
    out = bytes(sum(int(psdu_bits[8 * k + b]) << b for b in range(8)) for k in range(length_bytes))
    return out, seed

