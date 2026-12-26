# CIE 478 Technical Report: Synchronized IEEE 802.11a OFDM Receiver

**Course:** CIE 478 – Advanced Wireless Communication Systems (Fall 2026)  
**Project:** Synchronized OFDM Receiver Design — Algorithms, Verification, and Fixed-Point Implementation  
**Authors:** Abdullah Ahmed (202200206), Mohamed Ali (202200594), Ahmed Amgad (202200393)  
**Reference Standard:** IEEE Std 802.11a-1999 (Clause 17 & Annex G)

---

## 1. System Parameters and Frame Structure

The receiver targets the IEEE 802.11a complex baseband Orthogonal Frequency Division Multiplexing (OFDM) physical layer operating at a nominal sampling rate of $f_s = 20\text{ MHz}$ ($T_s = 50\text{ ns}$). Table 1 summarizes the standard system parameters used across all transmitter, channel, and receiver modules.

| Parameter | Symbol | Value | Time Duration | Standard Reference |
|---|---|---|---|---|
| Baseband sampling frequency | $f_s$ | $20\text{ MHz}$ | $T_s = 50\text{ ns}$ | Clause 17.3.2.5 |
| FFT / IFFT size | $N_{\text{FFT}}$ | $64\text{ samples}$ | $T_{\text{FFT}} = 3.2\ \mu\text{s}$ | Table 79 |
| Subcarrier spacing | $\Delta F$ | $312.5\text{ kHz}$ | $1 / T_{\text{FFT}}$ | Table 79 |
| Active subcarriers | $N_{\text{ST}}$ | $52$ ($48\text{ data} + 4\text{ pilot}$) | — | Table 79 |
| Normal Cyclic Prefix (CP) | $N_{\text{CP}}$ | $16\text{ samples}$ | $T_{\text{GI}} = 0.8\ \mu\text{s}$ | Table 79 |
| Data/SIGNAL OFDM symbol | $N_{\text{SYM}}$ | $80\text{ samples}$ | $T_{\text{SYM}} = 4.0\ \mu\text{s}$ | Table 79 |
| Short Training Field (STF) | $10 \times N$ | $10 \times 16 = 160\text{ samples}$ | $T_{\text{SHORT}} = 8.0\ \mu\text{s}$ | Clause 17.3.3 |
| Long Training Field (LTF) | $N_{\text{GI2}} + 2 N_{\text{LTF}}$ | $32 + 2(64) = 160\text{ samples}$ | $T_{\text{LONG}} = 8.0\ \mu\text{s}$ | Clause 17.3.3 |

---

## 2. Reference Baseband Signal Generator and Standard Verification

To support controlled, independent unit testing with known ground truth in Phase I and system-level BER testing in Phase II, a modular IEEE 802.11a baseband packet generator was implemented following Clause 17.3 (using the normative rectangular pulse window specified in Clause 17.3.2.4).

### 2.1 Subcarrier-to-IFFT Bin Mapping (`src/ofdm/constants.py`)
Logical subcarriers $k \in [-26, +26]$ (with $k = 0$ reserved as a null DC subcarrier and $k \in [-32, -27] \cup [+27, +31]$ set to zero as spectral guard bands) are mapped to 64-point IFFT bins $m \in [0, 63]$ via:
$$m = k \bmod 64$$
mapping positive frequencies $k \in [1, 26]$ to bins $1 \dots 26$ and negative frequencies $k \in [-26, -1]$ to bins $38 \dots 63$, in accordance with IEEE 802.11a Figure 109.

### 2.2 Short Training Field (STF) Generation and Verification (`src/ofdm/preamble.py`)
Per Clause 17.3.3 Equation (6), the STF excites 12 subcarriers at non-zero multiples of 4 ($k = \pm 4, \pm 8, \dots, \pm 24$) scaled by $\sqrt{13/6}$ so that the total symbol power matches the 52-subcarrier symbols ($12 \times |\pm 1 \pm j|^2 \times \frac{13}{6} = 52$). Applying a 64-point IFFT produces four identical 16-sample periods; extracting one 16-sample period and tiling it 10 times yields the 160-sample STF.

- **Verification Test (`tests/test_preamble.py`):**
  1. Verified exact 160-sample length and sample-accurate periodicity $s[n + 16] = s[n]$ across all 10 repetitions (maximum error $< 10^{-12}$).
  2. Verified the generated time-domain I/Q samples against IEEE Std 802.11a-1999 Annex G, Table G.3 (`[0.046+0.046j, -0.132+0.002j, -0.013-0.079j, 0.143-0.013j, ...]`), achieving an exact match to all 3 published decimal digits (`PASSED`).

### 2.3 Long Training Field (LTF) Generation and Verification (`src/ofdm/preamble.py`)
Per Clause 17.3.3 Equation (8), the LTF modulates all 52 active subcarriers ($k \in [-26, -1] \cup [1, 26]$, with $L_0 = 0$) using BPSK symbols ($\pm 1$) optimized for low Peak-to-Average Power Ratio (PAPR) and sharp time-domain autocorrelation. Applying a 64-point IFFT yields one 64-sample reference symbol $T_1$ (`t_ltf_64`, $3.2\ \mu\text{s}$). A double-length cyclic prefix $\text{GI}_2$ of length $N_{\text{GI2}} = 32$ samples ($1.6\ \mu\text{s}$) is extracted from the last 32 samples of $T_1$ and prepended to two identical copies $[T_1, T_2]$, forming the 160-sample ($8.0\ \mu\text{s}$) LTF. Concatenating the 160-sample STF and 160-sample LTF (`generate_preamble()`) yields the complete 320-sample ($16.0\ \mu\text{s}$) PLCP preamble.

- **Verification Test (`tests/test_preamble.py`):**
  1. Verified exact dimensions (`t_ltf_64` = 64 samples, `ltf` = 160 samples), exact cyclic extension $\text{GI}_2 = T_1[32:64]$, and sample-by-sample identity $T_1 = T_2$ (error $< 10^{-12}$).
  2. Verified the generated $T_1$ time-domain samples against IEEE Std 802.11a-1999 Annex G, Table G.6 (`[0.156+0.000j, -0.005-0.120j, 0.040-0.111j, 0.097+0.083j, ...]`), matching all published decimal digits (`PASSED`).

![Figure 1: IEEE 802.11a PLCP Preamble Time-Domain Waveforms (STF and LTF)](figures/fig1_preamble_waveforms.png)

*Figure 1 Explanation:* The top subplot confirms the exact 16-sample ($0.8\ \mu\text{s}$) periodicity across all ten STF repetitions ($t_1 \dots t_{10}$) and overlays the red/blue verification markers matching IEEE 802.11a Annex G Table G.3. The bottom subplot verifies the 160-sample LTF structure—showing the 32-sample double guard interval ($\text{GI}_2$, copied from the tail of $T_1$), two identical 64-sample training symbols ($T_1 = T_2$), and exact alignment with Annex G Table G.6 at the start of $T_1$ ($n = 32 \dots 35$).

### 2.4 Channel and Impairment Simulator (`src/ofdm/channel.py`)
To evaluate individual receiver blocks in Phase I and combined impairments in Phase II against known ground truth, a baseband impairment module is implemented with the following blocks:

- **Timing Offset (`apply_timing_offset`):** Prepends `leading_zeros` and appends `trailing_zeros` complex idle samples around the transmitted packet, shifting the ground-truth packet start index while raising `ValueError` on negative padding lengths.
- **Carrier Frequency Offset (`apply_cfo`):** Applies frequency offset $\Delta f$ strictly following the CIE 478 Section 4.2 complex baseband convention:
  $$r[n] = s[n] \, e^{j 2\pi \Delta f n / f_s}, \quad n = 0, \dots, N-1$$
  where positive $\Delta f$ corresponds to a positive phase progression ($+2\pi \Delta f / f_s$ rad/sample) and $-\Delta f$ provides ideal compensation.
- **Multipath FIR & AWGN (`apply_multipath`, `apply_awgn`):** Defined via linear FIR convolution $y = s * h$ (`mode="full"`) and complex circular Gaussian noise $\mathcal{CN}(0, \sigma_w^2)$ with $\sigma_I = \sigma_Q = \sqrt{P_{\text{sig}} / (2 \cdot 10^{\text{SNR}_{\text{dB}}/10})}$.
- **Verification Test (`tests/test_channel.py`):**
  1. Verified `apply_timing_offset()` exact padding dimensions, idle regions, payload alignment, and negative-input validation (`PASSED`).
  2. Verified `apply_cfo()` zero-offset identity, magnitude invariance, exact sign/magnitude phase slope via STF delayed autocorrelation ($\Delta f \in \{+100\text{ kHz}, -250\text{ kHz}\}$), and round-trip cancellation (`PASSED`).
  3. Verified `apply_multipath()` on identity taps (`[1.0]`), a 2-tap complex FIR impulse (`[1.0, 0.5j]`, `mode="full"`), a 2-sample delay (`[0.0, 0.0, 0.5]`), and empty-tap `ValueError` validation (`PASSED`).
  4. Verified `apply_awgn()` at $10\text{ dB}$ and $20\text{ dB}$ SNR (within $0.25\text{ dB}$), I/Q variance symmetry ($\sigma_I^2 \approx \sigma_Q^2 \approx P_{\text{noise}}/2$), seeded reproducibility, and zero-padded `signal_power` override at $15\text{ dB}$ (`PASSED`).
- **Additive Channel Enhancements:**
  - **`apply_gain(signal, gain)`:** Non-negative real amplitude scaling for path loss, AGC bonus evaluation, and Phase III dynamic-range tests.
  - **Initial Carrier Phase (`phase_rad=0.0` in `apply_cfo`):** Extends the CFO model to $r[n] = s[n] e^{j(2\pi \Delta f n / f_s + \phi_0)}$.
  - **Phase 2 Statistical Helper (`generate_rayleigh_taps`):** Generates Rayleigh exponential-PDP FIR taps ($E[|h[l]|^2] \propto e^{-l T_s / \tau_{\text{rms}}}$), defaulting to `normalize_energy=False` ($E[\sum |h|^2] = 1$) to preserve true Rayleigh fading statistics.
  - **Hardened Validation & Noise-Only Support:** Enforces 1D complex inputs, integer (non-boolean) padding lengths, finite parameters, empty-signal safety, `signal_power >= 0`, zero-energy passthrough, and integer seeds in `apply_awgn()`.
  - **SNR Definition & IEEE 802.11a Sensitivity Note:** IEEE Std 802.11a-1999 Clause 17.3.10.1 (Table 91) specifies minimum RF input sensitivity in dBm ($-82\text{ dBm}$ at $6\text{ Mbit/s}$ to $-65\text{ dBm}$ at $54\text{ Mbit/s}$, assuming $10\text{ dB}$ NF and $5\text{ dB}$ implementation margin) rather than a baseband simulation SNR formula. Simulations use full-bandwidth $\text{SNR}_{\text{TD}} = P_{\text{sig}} / P_{\text{noise}}$, converting via $\text{SNR}_{\text{subcarrier}} = \frac{64}{52}\,\text{SNR}_{\text{TD}}$ ($+0.90\text{ dB}$) and $\frac{E_b}{N_0} = \frac{80}{48 \cdot k_{\text{mod}} \cdot R}\,\text{SNR}_{\text{TD}}$ for analytical comparison.
  - Verified in `tests/test_channel.py` (`8/8 PASSED`; **`20/20`** full Milestone 1 suite passing).

![Figure 2: Baseband Channel Impairments — Timing Offset + AWGN, CFO Phase Progression, and Multipath Selectivity](figures/fig2_channel_impairments.png)

*Figure 2 Explanation:* The top panel demonstrates `apply_timing_offset()` followed by `apply_awgn()` at $\text{SNR} = 10\text{ dB}$, confirming that the leading ($n = 0 \dots 119$) and trailing ($n = 440 \dots 519$) idle regions contain realistic thermal noise scaled strictly to the active preamble power rather than artificial zeros. The middle panel verifies the CIE 478 Section 4.2 CFO sign convention: $+100\text{ kHz}$ produces a linear positive unwrapped phase slope, $-100\text{ kHz}$ produces the exact opposite negative slope, and cascading $-100\text{ kHz}$ after $+100\text{ kHz}$ flattens the phase error back to zero. The bottom panel plots $|H[k]|$ in dB across all 52 active subcarriers for a 3-tap multipath FIR channel, illustrating frequency-selective fading that motivates per-subcarrier equalization.

### 2.5 PLCP `SIGNAL` Header, Scrambler, Convolutional Coding, and Block Interleaving (`src/ofdm/coding.py`)
To extend the verified baseband generator beyond the preamble into full PLCP frames, bit-level header construction, scrambling, `DATA` framing, forward error correction, and block interleaving were implemented per Clause 17.3.4 and Clause 17.3.5:

- **`SIGNAL` Field (`build_signal_bits`):** Encodes the 24-bit unscrambled PLCP header consisting of 4 `RATE` bits (`R1–R4`, Table 80), 1 reserved zero bit, 12-bit PSDU `LENGTH` (LSB-first), 1 even-parity bit over bits `0..16`, and 6 zero `SIGNAL TAIL` bits.
- **Length-127 Frame-Synchronous Scrambler (`scramble`):** Implements the LFSR polynomial $S(x) = x^7 + x^4 + 1$ initialized with a 7-bit non-zero seed $[X_7, \dots, X_1]$ (default `1011101` per Annex G). Because the keystream depends only on the initial state, the same XOR operation performs both transmit scrambling and receive descrambling.
- **`DATA` Framing (`prepare_data_bits`):** Computes $N_{\text{SYM}} = \lceil (16 + 8 \cdot \text{LENGTH} + 6) / N_{\text{DBPS}} \rceil$, assembles `[16 SERVICE zeros | PSDU (LSB-first) | 6 TAIL zeros | PAD zeros]`, scrambles all $N_{\text{DATA}}$ bits, and zeroes the 6 tail bits at `[16 + 8 \cdot \text{LENGTH} : +6]` per Clause 17.3.5.2 to return the convolutional encoder to state 0.
- **Convolutional Encoder & Puncturing (`convolutional_encode`):** Implements the $K=7$ ($6$-bit shift register) mother code of rate $R=1/2$ with generator polynomials $g_0 = 133_8$ and $g_1 = 171_8$ (Clause 17.3.5.5, Figure 114), followed by standard puncturing masks (Figure 115) supporting $R \in \{1/2, 2/3, 3/4\}$ (e.g., retaining indices `(idx % 6) in (0, 1, 2, 5)` for $R=3/4$).
- **Two-Step Block Interleaver (`interleave`):** Processes each $N_{\text{CBPS}}$-bit OFDM symbol independently using Equations (15)–(17) (Clause 17.3.5.6) into a dedicated non-mutating output buffer—first spreading adjacent coded bits across non-adjacent subcarriers and second alternating bits across constellation MSB/LSB positions ($s = \max(\lfloor N_{\text{BPSC}}/2 \rfloor, 1)$).
- **Verification Test (`tests/test_coding.py`):**
  1. Verified `build_signal_bits(36, 100)` matches Annex G Table G.7 bit-for-bit (`PASSED`).
  2. Verified `scramble()` matches the 127-bit all-ones sequence in Clause 17.3.5.4, Annex G Table G.15 (`1011101`), and exact self-inverse recovery (`PASSED`).
  3. Verified `prepare_data_bits()` on the 100-octet Annex G Table G.1 payload at $36\text{ Mbit/s}$ (864 bits) matches Table G.16 and Table G.17 (`PASSED`).
  4. Verified `convolutional_encode()` matches Annex G Table G.8 (`SIGNAL`, $R=1/2$) and Table G.18 (`DATA` symbol 0, $R=3/4$), checks the $R=2/3$ rate length ($12\text{ in} \rightarrow 24\text{ mother} \rightarrow 18\text{ punctured bits}$), and validates invalid-rate rejection (`PASSED`).
  5. Verified `interleave()` matches Annex G Table G.9 (`SIGNAL`, BPSK) across single and multi-block inputs as well as exact 16-QAM ($N_{\text{BPSC}}=4, N_{\text{CBPS}}=192$) bit mappings from Annex G.6.2 / Tables G.19–G.21 (`PASSED`, `5/5` in `tests/test_coding.py`).

### 2.6 Subcarrier Modulation, Pilot Insertion, IFFT/CP, and Full PPDU Generation (`src/ofdm/tx.py`)
To complete the Milestone 1 reference baseband transmitter, constellation mapping, pilot insertion, OFDM modulation, and full packet assembly were implemented per Clause 17.3.5.7–17.3.5.9:

- **Gray-Coded Constellation Mapper (`map_bits_to_symbols`):** Maps groups of $N_{\text{BPSC}} \in \{1, 2, 4, 6\}$ bits to complex symbols for **BPSK**, **QPSK**, **16-QAM**, and **64-QAM** following IEEE Tables 82–85, and scales by $K_{\text{MOD}} \in \{1, 1/\sqrt{2}, 1/\sqrt{10}, 1/\sqrt{42}\}$ (Table 81) so every constellation achieves exact unit average power $\mathbb{E}[|d|^2] = 1.0$.
- **OFDM Symbol Modulator (`modulate_ofdm_symbol`):** Combines 48 data symbols (`DATA_SUBCARRIERS`) with 4 BPSK pilot subcarriers at $k \in \{-21, -7, +7, +21\}$ driven by `PILOT_POLARITY_SEQ[symbol_index % 127] * PILOT_BASE` (Clause 17.3.5.9 Equations 24–25), maps them via `subcarriers_to_ifft_bins()` (preserving null DC and guard subcarriers), takes the 64-point IFFT, and prepends the 16-sample cyclic prefix (`time_64[-16:]`) to produce an 80-sample ($4.0\ \mu\text{s}$) symbol.
- **Full PPDU Packet Generator (`generate_packet`):** Concatenates the 320-sample preamble, one 80-sample BPSK $R=1/2$ `SIGNAL` symbol (`symbol_index=0`), and $N_{\text{SYM}}$ `DATA` symbols (`symbol_index = 1..N_SYM`) for any IEEE 802.11a rate (`6, 9, 12, 18, 24, 36, 48, 54 Mbps`), yielding $320 + 80 + 80 N_{\text{SYM}}$ complex samples under the normative rectangular pulse window.
- **IEEE Std 802.11a-1999 Annex G Verification & Erratum Note (`tests/test_tx.py`):**
  1. Exhaustively verified every constellation point of BPSK (2 pts), QPSK (4 pts), 16-QAM (16 pts), and 64-QAM (64 pts) against Tables 82–85 and exact unit power ($\mathbb{E}[|d|^2] = 1.0$, error $< 10^{-12}$) (`PASSED`).
  2. Verified `map_bits_to_symbols()` and `modulate_ofdm_symbol()` on the Annex G `SIGNAL` symbol against Table G.10, Table G.11 (FFT subcarriers and pilots), and Table G.12 interior time-domain samples, as well as the `symbol_index=4` pilot flip ($p_4 = -1$, Table G.23) (`PASSED`).
  3. Verified `DATA 1` against **Table G.22** (frequency-domain subcarriers with `scrambler_seed = 0b1011101`) and verified the full 880-sample `36 Mbit/s` packet against **Table G.24** across `SIGNAL`, `DATA 1`, `DATA 4`, and `DATA 6`, noting the published IEEE Std 802.11a-1999 Annex G erratum in which Tables G.15–G.22 use `scrambler_seed = 1011101` (`93`) whereas Table G.24 was published using `scrambler_seed = 1111111` (`127`)—both match to all 3 published decimal digits (`PASSED`).
  4. Swept all 8 standard 802.11a rates (`6..54 Mbps`), confirming exact PPDU sample counts and finite complex waveforms (`PASSED`, `4/4` in `tests/test_tx.py`; **`16/16` Milestone 1 unit tests passing**).

![Figure 3: IEEE 802.11a Normalized Constellations, Full 880-Sample PPDU Envelope, and DATA Subcarrier Spectrum](figures/fig3_tx_constellations_and_packet.png)

*Figure 3 Explanation:* The top row displays exhaustive constellation plots from `map_bits_to_symbols()` across all four IEEE 802.11a modulations, confirming exact Gray-coded lattice geometry and $K_{\text{MOD}}$-normalized unit average power ($\mathbb{E}[|d|^2] = 1.000$ relative to the dashed unit circle). The middle panel shows the full 880-sample ($44.0\ \mu\text{s}$) time-domain envelope $|s[n]|$ generated by `generate_packet()` for the $36\text{ Mbit/s}$ Annex G frame (`STF | LTF | SIGNAL | DATA 1..6`), with red markers confirming exact interior sample agreement against Table G.24. The bottom panel shows the 64-point FFT magnitude spectrum $|X[k]|$ of `DATA` symbol 1, verifying the 48 active 16-QAM data subcarriers (three discrete radial amplitudes $\sqrt{2/10}, \sqrt{10/10}, \sqrt{18/10}$), 4 unit-magnitude BPSK pilots at $k \in \{-21, -7, +7, +21\}$, and zero energy on the DC ($k=0$) and 11 outer guard subcarriers.

---

## 3. Receiver Architecture

The complete synchronized IEEE 802.11a OFDM receiver is organized as a modular 9-stage baseband chain implemented in floating-point ([`src/ofdm/receiver.py`](../src/ofdm/receiver.py)) and mirrored in configurable signed two's-complement `Qm.n` fixed-point arithmetic ([`src/ofdm/fixed_point.py`](../src/ofdm/fixed_point.py)):

```text
raw r[n] ─► [0. AGC (src/ofdm/agc.py)] ─► [ADC Q2.8] ─► [1. STF Plateau Detect]
         ─► [2. Coarse CFO + NCO] ─► [3. Bounded LTF Timing] ─► [4. Fine CFO + NCO]
         ─► [5. CP Removal & 64-pt FFT (float)] ─► [6. LTF H_hat[k] & sigma_n^2]
         ─► [7. ZF/MMSE Eq. + 4-Pilot CPE + CP Check] ─► [8. Soft CSI Viterbi + Blind LFSR]
```

| Stage | Module | Key Signals / Parameters | Output Hand-Off |
|---|---|---|---|
| **0. Optional AGC** | `agc.py` (`run_agc`) | Causal EMA ($\alpha = 0.125$), log loop ($\mu = 0.25$), $P_{\text{target}} = 0.0625$, causal STF lock | Gain-regulated stream + constant `agc_gain` |
| **1. STF Detection** | `sync.py` / `fixed_point.py` | $N = 16, L = 32, \gamma = 0.40, K = 16$, `energy_eps = 1e-12` | `detected`, `stf_start_idx`, `P(d)` |
| **2. Coarse CFO & NCO** | `sync.py` / `fixed_point.py` | Reuses `P(d)` (`offset=32, avg_len=32`), $\pm 625\text{ kHz}$ range | `coarse_cfo_hz`, `rx_coarse` |
| **3. LTF Timing** | `sync.py` / `fixed_point.py` | Bounded `[stf+100, stf+280)`, `dual_normalized` + `first_peak(0.4, 16)` | Sample-exact `t1_idx`, `t2_idx = t1+64` |
| **4. Fine CFO & NCO** | `sync.py` / `fixed_point.py` | `T1`/`T2` lag-64 ($\pm 156.25\text{ kHz}$), 20-bit FCW + 10-bit LUT NCO | `fine_cfo_hz`, `total_cfo_hz`, `rx_fine` |
| **5–6. FFT & Channel Est.** | `equalizer.py` | Matched `early_shift = 16 - cp_offset`, 64-pt FFT (float), 2-sym LTF avg | $\widehat{H}[k]$, $\widehat{\sigma}_n^2$ |
| **7. Eq., CPE & CP Check** | `equalizer.py`, `sync.py` | ZF or MMSE, MRC 4-pilot tracking, post-$T_2$ `cp_sym_start_idx` check | Corrected 48 data symbols/OFDM sym |
| **8. Viterbi & Descramble** | `decoder.py` | `\|H\|^2` CSI soft Max-Log LLRs, `terminated=True/False` $K=7$ Viterbi, 7-step LFSR | `rate_mbps`, `length_bytes`, `psdu` |

*(In Phase III, [`src/ofdm/fixed_point.py`](../src/ofdm/fixed_point.py) executes the identical 9-stage flow using `Qm.n` fixed-point registers—selected default `W = 10`: `Q2.8` samples/phasor, `Q10.8` MAC accumulators, `Q3.7` metric/phase, `Q4.6` eq, `Q8.2` LLR, `20-bit FCW + 10-bit LUT` NCO—while retaining floating-point 64-pt FFTs per CIE 478 Section 6.)*

---

## 4. Phase I: Independent Algorithm Development and Unit Testing

### 4.1 Task 1: STF-Based Packet Detection (`src/ofdm/sync.py`)

- **Purpose & Module Interface:**
  - `stf_autocorrelation(signal, window_len=32, lag=16, energy_eps=1e-12) -> (p, metric, e1, e2)`: Computes the delayed conjugate autocorrelation $P(d)$, trailing/leading window energies $E_1(d), E_2(d)$, and the energy-guarded normalized metric $M(d) \in [0, 1]$ over any complex baseband stream $r[n]$.
  - `detect_packet(signal, window_len=32, threshold=0.4, min_plateau=16, lag=16, energy_eps=1e-12) -> (detected, start_idx, metric)`: Scans $M(d)$ for the first contiguous run of at least $K = \text{min\_plateau}$ samples satisfying $M(d) \ge \gamma$ rather than triggering on a single-sample peak.
- **Equations Implemented (CIE 478 Section 4.1, $N = 16$):**
  $$P(d) = \sum_{n=0}^{L-1} r[d + n + N]\,r^*[d + n], \qquad E_1(d) = \sum_{n=0}^{L-1} |r[d + n]|^2, \qquad E_2(d) = \sum_{n=0}^{L-1} |r[d + n + N]|^2$$
  $$M(d) = \begin{cases} \dfrac{|P(d)|^2}{E_1(d)\,E_2(d)}, & E_1(d) > \epsilon \text{ and } E_2(d) > \epsilon, \\ 0, & \text{otherwise.} \end{cases}$$
- **Design Choices & Parameter Justification ($L = 32,\ \gamma = 0.40,\ K = 16$):**
  1. **Integration Window Length ($L = 32$):** Across the 160-sample STF, the noiseless correlation plateau spans $160 - N - L + 1 = 145 - L$ samples ($129, 113, 97, 81$ for $L \in \{16, 32, 48, 64\}$). Under pure complex AWGN, $M(d) \sim \text{Beta}(1, L - 1)$ with mean $1/L$ and single-sample false-alarm tail $(1 - \gamma)^{L-1}$. Choosing $L = 32$ lowers the single-sample false-alarm probability by $>3500\times$ relative to $L = 16$ ($1.33\times 10^{-7}$ vs. $4.70\times 10^{-4}$ at $\gamma = 0.40$) while retaining a wide **113-sample plateau** and keeping the 10 dB start offset tighter ($-15.2$ samples vs. $-40.4$ at $L = 64$), preserving $84.5\%$ detection at $2\text{ dB}$ SNR (vs. $64.5\%$ at $L = 64$).
  2. **Detection Threshold ($\gamma = 0.40$):** Sweeping $\gamma \in [0.20, 0.80]$ with $L=32, K=16$ shows that raising $\gamma$ above $0.50$ severely degrades low-SNR sensitivity ($P_D$ at $2\text{ dB}$ drops from $84.5\%$ at $\gamma=0.40$ to $21.5\%$ at $\gamma=0.50$ and $1.5\%$ at $\gamma=0.60$), whereas $\gamma = 0.40$ sits squarely in the balanced operating region ($P_D = 84.5\%$ at $2\text{ dB}$, $99.5\%$ at $4\text{ dB}$, $100\%$ at $\ge 6\text{ dB}$) with **$0$ observed false alarms** across $2,000$ noise-only frames even at $K=1$.
  3. **Plateau Persistence ($K = \text{min\_plateau} = 16$):** Requiring $K = 16$ consecutive samples ($1$ STF repetition period) above $\gamma$ filters transient interference and short periodic bursts while firing on average $46.8$ samples into the 160-sample STF at $10\text{ dB}$ SNR—leaving **113.2 clean STF samples** ahead of LTF for Task 2 coarse CFO averaging.
- **Controlled Unit Test Results (`tests/test_sync.py` — `5/5` passed; `21/21` suite):**
  1. Zero-input and ultra-low-energy (`1e-9 * preamble`) inputs produce exact `0.0` metric without `NaN`/`Inf`; noiseless plateau `[120, 233)` stays at `1.0` under `0`, `+250 kHz`, and `-400 kHz` CFO while `angle(P)` matches $2\pi\Delta f N / f_s$ (`PASSED`).
  2. Noiseless full packet detection succeeds with default `(L=32, gamma=0.4, K=16)` and rejects a 30-sample short periodic burst in random background that triggers `K=1` (`PASSED`).
  3. AWGN SNR sweep (`20, 10, 5, 0, -5 dB`, 30 trials/SNR): `100%` valid detection at `10` & `20 dB` and `>= 85%` at `5 dB` (`PASSED`).
  4. Noise-only test (200 frames $\times$ 400 samples): `0` false alarms ($P_{FA} = 0.0$) and empirical $\mathbb{E}[M] \approx 0.03125 = 1/32$ (`PASSED`).
  5. Parameter sweeps verify exact `145 - L` plateau widths, strictly decreasing noise floors across $L \in \{16, 32, 48, 64\}$, sensitivity vs. false-alarm trade-offs across $\gamma \in [0.20, 0.80]$, and noise-spike suppression across $K \in [1, 150]$ (`PASSED`).
- **Observed Limitations:**
  - Because $M(d)$ ramps upward over the $L$ samples preceding $d_0$, `start_idx` exhibits an intentional negative bias of roughly $-15$ samples at $10\text{ dB}$ SNR (rising-edge trigger), which is refined to sample-exact alignment by LTF cross-correlation in Task 3.
  - At very low SNR ($\le 0\text{ dB}$), $\mathbb{E}[M(d) \mid H_1] \approx (\frac{\text{SNR}}{\text{SNR}+1})^2 \le 0.25$, so `gamma=0.40, K=16` drops to $12.0\%$ valid detection at $0\text{ dB}$—well below IEEE 802.11a's minimum operating SNR (~4–6 dB for BPSK $R=1/2$).

![Figure 4: STF Normalized Autocorrelation Metric Overview and Null Distribution](figures/fig4_stf_metric_overview.png)

*Figure 4 Explanation:* Top: $M(d)$ computed by `stf_autocorrelation(..., L=32)` across noiseless, 10 dB, 5 dB, and 0 dB packets arriving at $d_0 = 120$, showing the characteristic 113-sample plateau ($d \in [120, 232]$), threshold $\gamma = 0.40$, and rising-edge detection marker at 10 dB ($d=104$). Bottom: Empirical noise-only histograms across $2,000 \times 400$-sample frames match the exact $\text{Beta}(1, L - 1)$ density $(L-1)(1-m)^{L-2}$ and mean $1/L$, demonstrating the exponential tail shrinkage as $L$ grows from $16$ to $64$.

![Figure 4a: STF Window Length L Parameter Sweep](figures/fig4a_sweep_window_len.png)

*Figure 4a Explanation:* Four-panel sweep of $L \in \{16, 32, 48, 64\}$ at $\gamma = 0.40, K = 16$ (200 packet trials/SNR; 2,000 noise frames). Increasing $L$ drives single-sample $P_{FA}$ down by orders of magnitude (top right) at the expense of narrower plateau width $145 - L$ (bottom left), earlier rising-edge offset (bottom right), and slightly reduced $2\text{ dB}$ sensitivity (top left). $L = 32$ balances all four axes.

![Figure 4b: STF Threshold Gamma Parameter Sweep](figures/fig4b_sweep_threshold.png)

*Figure 4b Explanation:* Sweep of $\gamma \in [0.20, 0.80]$ at $L = 32, K = 16$. Lowering $\gamma$ improves low-SNR $P_D$ (left), while $\gamma = 0.20$ incurs an $8.25\%$ frame $P_{FA}$ at $K=1$ (center). The summary trade-off plot (right) places $\gamma = 0.40$ inside the balanced operating band (`0.35–0.50`), achieving $84.5\%$ valid $P_D$ at $2\text{ dB}$ and $99.5\%$ at $4\text{ dB}$ with zero observed false alarms ($< 5\times 10^{-4}$).

![Figure 4c: STF Plateau Persistence K Parameter Sweep](figures/fig4c_sweep_min_plateau.png)

*Figure 4c Explanation:* Sweep of `min_plateau` $K \in [1, 96]$ at $L = 32$. Under low-threshold stress tests ($\gamma = 0.12, 0.16, 0.20$, middle panel), requiring $K$ consecutive samples produces a multi-decade waterfall reduction in frame $P_{FA}$ while $\gamma = 0.40$ stays below the $5\times 10^{-4}$ floor across all $K$. Right: At $10\text{ dB}$, $K = 16$ confirms detection $46.8$ samples into the STF, leaving $113.2$ STF samples before the LTF starts for Task 2 coarse CFO averaging.

### 4.2 Task 2: Coarse CFO Estimation and Compensation (`src/ofdm/sync.py`)

- **Purpose & Module Interface:**
  - `estimate_coarse_cfo(p, start_idx, offset=32, avg_len=32, lag=16, fs=20e6) -> float`: Reuses the precomputed STF autocorrelation array $P(d)$ from `stf_autocorrelation()` directly—eliminating redundant complex multiplications—skips `offset=32` samples past the rising-edge `start_idx`, coherently sums `avg_len=32` consecutive autocorrelation values across the clean STF plateau, and returns $\widehat{\Delta f}_{\text{coarse}}$ in Hz.
  - `compensate_cfo(signal, cfo_hz, fs=20e6, initial_phase=0.0) -> np.ndarray`: Applies a Numerically Controlled Oscillator (NCO) counter-rotating complex phasor to remove the estimated frequency offset from the received baseband stream.
- **Equations Implemented (CIE 478 Section 4.2, $N = 16$, $f_s = 20\text{ MHz}$):**
  $$P_{\text{acc}} = \sum_{d = \text{start\_idx} + \text{offset}}^{\text{start\_idx} + \text{offset} + \text{avg\_len} - 1} P(d), \qquad \widehat{\Delta f}_{\text{coarse}} = \frac{f_s}{2\pi N}\,\arg(P_{\text{acc}})$$
  $$r_c[n] = r[n]\,e^{-j\left(2\pi \widehat{\Delta f}_{\text{coarse}} n / f_s + \phi_0\right)}, \qquad n = 0, \dots, \text{len}(r) - 1$$
  Because $\arg(P_{\text{acc}}) \in (-\pi, \pi]$, the unambiguous estimation range is $|\Delta f| \le \frac{f_s}{2N} = \pm 625\text{ kHz}$, with periodic wrap-around (aliasing period $f_s / N = 1,250\text{ kHz}$) outside that band.
- **Design Choices & Parameter Justification (`offset = 32`, `avg_len = 32`, Direct $P(d)$ Reuse):**
  1. **Direct Reuse of $P(d)$:** Computing $\widehat{\Delta f}_{\text{coarse}}$ from the already-computed Task 1 autocorrelation array `p` keeps Task 1 and Task 2 modular while avoiding extra conjugate multipliers in both floating-point and Phase III fixed-point datapaths.
  2. **Rising-Edge Guard (`offset = 32`):** Because `detect_packet()` triggers on the STF rising edge (mean offset $-15.2$ samples at $10\text{ dB}$ SNR), evaluating `P(start_idx)` directly would include pre-packet thermal noise. Skipping `offset = 32` samples moves the evaluation start squarely inside the clean STF plateau ($d \ge d_0$).
  3. **Coherent Averaging Length (`avg_len = 32` vs. Single-Point `avg_len = 1` and `avg_len >= 64`):** Summing `avg_len = 32` consecutive $P(d)$ samples adds only complex additions and lowers AWGN CFO RMSE across the IEEE 802.11a operating regime relative to single-point `avg_len = 1` ($12.73$ vs. $19.41\text{ kHz}$ at $4\text{ dB}$; $5.40$ vs. $8.03\text{ kHz}$ at $10\text{ dB}$; $1.51$ vs. $2.70\text{ kHz}$ at $20\text{ dB}$), while preserving a **49-sample late-trigger STF safety margin** before `P(d)` enters LTF $\text{GI}_2$. By contrast, `avg_len = 64` shrinks that margin to 17 samples and degrades at very low SNR ($32.53\text{ kHz}$ at $2\text{ dB}$ and $95.54\text{ kHz}$ at $0\text{ dB}$) when late STF triggers spill into the uncorrelated LTF. Across all tested SNRs $\ge 2\text{ dB}$, worst-case `avg_len = 32` error stays $\le 134.02\text{ kHz}$ ($\le 45.33\text{ kHz}$ for $\text{SNR} \ge 4\text{ dB}$), guaranteeing reliable handoff into Task 4's LTF fine-CFO capture range ($\pm 156.25\text{ kHz}$).
- **Controlled Unit Test Results (`tests/test_sync.py` — `9/9` passed; `25/25` full suite):**
  1. **Zero, positive, negative, and near-boundary CFO:** Verified across $\{0, +50, -120, +250, -400, \pm 600, \pm 620\}\text{ kHz}$ with both `avg_len=32` and `avg_len=1` (maximum noiseless error $< 10^{-6}\text{ Hz}$, plus zero-array safety and input validation) (`PASSED`).
  2. **Out-of-range wrap-around:** Verified exact $1,250\text{ kHz}$ aliasing at $\pm 700\text{ kHz} \rightarrow \mp 550\text{ kHz}$, $\pm 800\text{ kHz} \rightarrow \mp 450\text{ kHz}$, and $\pm 1,250\text{ kHz} \rightarrow 0\text{ Hz}$, and confirmed that compensating $+700\text{ kHz}$ by $-550\text{ kHz}$ leaves a $+1,250\text{ kHz}$ sample-by-sample phase slope across the preamble (`PASSED`).
  3. **NCO compensation:** Verified exact full-packet waveform recovery (`atol=1e-9`) and residual CFO cancellation ($< 10^{-6}\text{ Hz}$) across $\{0, +250, -400, \pm 600\}\text{ kHz}$, plus `initial_phase` rotation and invalid-input checks (`PASSED`).
  4. **AWGN accuracy & averaging gain:** Across $20, 10, 5, 0\text{ dB}$ SNR (`+250 kHz`) and `10 dB` (`-300 kHz`), verified monotonic RMSE reduction with SNR, strict RMSE improvement of `avg_len=32` over `avg_len=1`, and all residuals at $\ge 5\text{ dB}$ strictly inside $\pm 156.25\text{ kHz}$ (`PASSED`).
- **Observed Limitations:**
  - **Hard $\pm 625\text{ kHz}$ unambiguous ceiling:** Offsets exceeding $\pm 625\text{ kHz}$ wrap modulo $1,250\text{ kHz}$, leaving an integer multiple of $4\Delta F = 1,250\text{ kHz}$ that cancels in STF periodicity and cannot be fixed by downstream LTF fine-CFO estimation ($\pm 156.25\text{ kHz}$).
  - **Low-SNR late-trigger spillover:** At $0\text{ dB}$ SNR (below standard 802.11a operating SNR), delayed plateau triggers shift the `offset + avg_len` window toward LTF $\text{GI}_2$, increasing `avg_len=32` RMSE on detected bursts to $62.59\text{ kHz}$ (max $233.94\text{ kHz}$).

![Figure 5: Coarse CFO Estimator Linearity, Wrap-Around Behavior, NCO Phase Cancellation, and 10 dB AWGN Residual](figures/fig5_coarse_cfo_verification.png)

*Figure 5 Explanation:* Top: Estimator sweep from $-1,000$ to $+1,000\text{ kHz}$ proves exact $y=x$ tracking across $[-625, +625]\text{ kHz}$ (maximum noiseless error $5.68\times 10^{-11}\text{ Hz}$) and sawtooth aliasing outside $\pm 625\text{ kHz}$ (e.g., $\pm 700\text{ kHz} \rightarrow \mp 550\text{ kHz}$). Bottom-left: Unwrapped relative phase drift over the 320-sample preamble collapses flat to $0\text{ rad}$ after `compensate_cfo()` for all in-range offsets ($+250, -400, +600\text{ kHz}$), whereas the aliased $+700\text{ kHz}$ case retains a $+40\pi$ drift ($+1,250\text{ kHz}$ residual). Bottom-right: At $10\text{ dB}$ AWGN across $\{-600 \dots +600\}\text{ kHz}$, NCO compensation cuts initial CFO down to a uniform $4.88\text{–}5.68\text{ kHz}$ residual RMSE—more than $27\times$ below Task 4's $156.25\text{ kHz}$ fine-CFO capture limit.

![Figure 5a: Coarse CFO AWGN RMSE vs. SNR and Coherent P(d) Averaging Length Trade-Off](figures/fig5a_coarse_cfo_awgn_sweep.png)

*Figure 5a Explanation:* Left: End-to-end Task 1 $\rightarrow$ Task 2 RMSE vs. SNR for $250\text{ kHz}$ CFO (`200` trials/SNR, `500` at $0\text{ dB}$). For $\text{SNR} \ge 4\text{ dB}$, `avg_len=32` improves accuracy over `avg_len=1` and `avg_len=16` while keeping all errors well below the $156.25\text{ kHz}$ Task 4 boundary. Right: Sweeping `avg_len` from $1$ to $96$ illustrates the core design trade-off—longer coherent sums reduce variance at $6$ and $10\text{ dB}$, but shrink the late-trigger STF safety margin (`81 - avg_len`), causing $2\text{ dB}$ RMSE to climb once `avg_len >= 48` spills into LTF $\text{GI}_2$. Selecting `avg_len = 32` secures most of the coherent gain ($5.40\text{ kHz}$ @ $10\text{ dB}$) while preserving a 49-sample margin.

### 4.3 Task 3: LTF-Based Packet Timing Acquisition (`src/ofdm/sync.py`)

- **Purpose & Module Interface:**
  - `ltf_cross_correlation(signal, ltf_ref=None, energy_eps=1e-12) -> (corr, metric)`: Slides the standard 64-sample time-domain LTF symbol $t_{\text{ltf}}$ (generated via `generate_ltf()[1]` from IEEE 802.11a Clause 17.3.3 Eqs. 8–9) across the received stream $r_c[n]$ and returns the raw matched-filter output $C(d)$ alongside the energy-guarded normalized correlation metric $M_{\text{LTF}}(d) \in [0, 1]$.
  - `acquire_ltf_timing(signal, search_start=0, search_end=None, ltf_ref=None, method="dual_normalized", peak_rule="first_peak", first_peak_ratio=0.4, first_peak_lookback=16, energy_eps=1e-12) -> (t1_idx, t2_idx, metric)`: Locates the sample-exact start index `t1_idx` of $T_1$ and verifies `t2_idx = t1_idx + 64` ($T_2$). Supports `[search_start, search_end)` windowing for Phase II integration.
- **Equations Implemented & Academic / Standard References:**
  $$C(d) = \sum_{n=0}^{63} r_c[d + n]\, t_{\text{ltf}}^*[n], \qquad E(d) = \sum_{n=0}^{63} |r_c[d + n]|^2, \qquad E_{\text{ref}} = \sum_{n=0}^{63} |t_{\text{ltf}}[n]|^2$$
  $$M_{\text{LTF}}(d) = \begin{cases} \dfrac{|C(d)|^2}{E(d)\, E_{\text{ref}}}, & E(d) > \epsilon \text{ and } E_{\text{ref}} > \epsilon, \\ 0, & \text{otherwise,} \end{cases} \qquad \text{score}_{\text{dual}}[d] = M_{\text{LTF}}[d] + M_{\text{LTF}}[d + 64]$$
  - *Reference waveform $t_{\text{ltf}}[n]$:* IEEE Std 802.11a-1999 Clause 17.3.3, Equations (8)–(9) and Figure 110 (`[GI2 (32) | T1 (64) | T2 (64)]`).
  - *Matched filter $C(d)$:* CIE 478 Project Specification Section 4.3, and standard discrete-time cross-correlation in Oppenheim & Schafer (*Discrete-Time Signal Processing*) and Proakis & Salehi (*Digital Communications*).
  - *Energy normalization $M_{\text{LTF}}(d)$:* Cauchy–Schwarz / squared normalized cross-correlation (same normalization principle as CIE 478 Section 4.1 Task 1), widely applied in IEEE 802.11a OFDM baseband receivers (Heiskala & Terry, *OFDM Wireless LANs: A Theoretical and Practical Guide*; Schmidl & Cox, *IEEE Trans. Commun.*, 1997).
  - *Dual-symbol score $\text{score}_{\text{dual}}[d]$:* Direct structural exploitation of the two identical LTF symbols (`T1`, `T2`) 64 samples apart (Clause 17.3.3 Fig. 110) to satisfy CIE 478 Section 4.3 (*identify the first 64-sample LTF symbol and verify the second begins 64 samples later*).
  - *First-arriving-path detection (`first_peak`):* Standard leading-edge time-of-arrival (TOA) rule for NLOS multipath channels (Heiskala & Terry; Molisch, *Wireless Communications*).
- **Design Progression & Quantitative Justification:**
  1. **Peak Identification (`single_normalized` $\rightarrow$ `dual_normalized`):** We initially tested single-symbol normalized peak picking (`single_normalized`: $\arg\max M_{\text{LTF}}[d]$) across 200 AWGN trials per SNR at $20, 10,$ and $5\text{ dB}$. Because $T_1$ and $T_2$ yield identical correlation peaks ($M_{\text{LTF}} = 1.0$), random noise causes `single_normalized` to confuse $T_2$ for $T_1$ ($+64$-sample error) nearly half the time even at $20\text{ dB}$ ($45.5\%$–$51.0\%$ across seeds; $47.0\%, 47.0\%, 50.5\%$ in `fig6`). Switching to `dual_normalized` ($M_{\text{LTF}}[d] + M_{\text{LTF}}[d + 64]$) eliminated $T_2$ confusion completely, achieving **$200/200$ ($100.0\%$) exact $T_1$ acquisition** at $20, 10,$ and $5\text{ dB}$.
  2. **Energy Normalization (`dual_raw` $\rightarrow$ `dual_normalized`):** Next, we tested unnormalized `dual_raw` ($|C[d]| + |C[d+64]|$) to verify whether energy division is strictly necessary. When a $5\times$- or $10\times$-amplitude non-LTF burst was injected ahead of the packet (`[10:150]`), `dual_raw` locked onto the interference burst (`error = -341` samples), whereas `dual_normalized` held **`0`-sample error** and remained strictly scale-invariant ($M_{\text{LTF}}[T_1] = 1.000000$ across $0.01\times$, $1\times$, and $100\times$ gain).
  3. **Task-1-Guided Search Window (Phase I vs. Phase II):** While Phase I standalone tests default to `search_start=0, search_end=None`, Phase II integration restricts the search to `[max(0, start_idx + 100), start_idx + 280)` using Task 1's `start_idx`. Because $T_1 = d_0 + 192$ and Task 1 triggers within $[d_0 - 32, d_0 + 60]$ under normal operating SNRs, `T1 - start_idx` across 200 end-to-end Task 1 $\rightarrow$ 2 $\rightarrow$ 3 trials ($+250\text{ kHz}$ CFO) remained strictly within $[202, 214]$ at $10\text{ dB}$ and $[173, 211]$ at $5\text{ dB}$—staying $>65$ samples clear of both bounds while scanning only 180 candidates.
  4. **Multipath Peak Rule (`argmax` vs. `first_peak` in Rayleigh NLOS):** Because `generate_rayleigh_taps()` models **NLOS** fading (zero-mean complex Gaussian taps), even an exponentially decaying PDP ($\tau_{\text{rms}} = 50\text{ ns}, T_s = 50\text{ ns}$) yields $P(|h[1]|^2 > |h[0]|^2) = e^{-1}/(1 + e^{-1}) \approx 26.9\%$ ($31.6\%$ across 5 taps), causing `argmax` to shift late onto stronger delayed echoes. Because $\text{GI}_2$ overlaps the second half of $T_1$, sliding to $T_1 - 64$ creates a sidelobe $M_{\text{LTF}}[T_1 - 64] \approx 0.286$ ($\text{score}_{\text{dual}} \approx 1.29$, or $64\%$ of peak); bounding `first_peak_lookback = N_CP = 16` samples before the global peak stays inside the CP delay-spread span and avoids `-64` false triggers. Comparing both rules at $10\text{ dB}$ AWGN (`fig6` & Monte Carlo benchmark):
     - *Deterministic LOS (`[0.85, 0.45j, 0.25]`):* Both `argmax` and `first_peak(0.4)` achieve **$100.0\%$** exact $T_1$ ($\text{MAE} = 0.00$).
     - *Deterministic NLOS (`[0.55, 0.80, 0.25]`, Tap 1 > Tap 0):* `argmax` drops to **$0.0\%$** exact ($+1$ late, $\text{MAE} = 1.00$), whereas `first_peak(0.4)` recovers **$99.5\%$** exact $T_1$ ($\text{MAE} = 0.01$).
     - *Random Rayleigh Exp-PDP (`num_taps=5, rms_delay=50 ns`, 500 draws @ $10\text{ dB}$):* `first_peak(0.4)` improves exact $T_1$ acquisition from **$67.0\%$** ($\text{MAE} = 0.43$, `fig6`) to **$83.8\%$** ($\text{MAE} = 0.18$, `fig6`) [$68.6\% \rightarrow 85.4\%$ on independent 500-draw validation] while preserving **$0.0\%$ early false triggers** (whereas `ratio=0.3` begins leaking $1.0\%$–$1.2\%$ early triggers).
- **Controlled Unit Test Results (`tests/test_sync.py` — `14/14` passed; `34/34` full suite):**
  1. Verified `ltf_cross_correlation()` hits exact `1.000` normalized peaks at `T1` and `T2 = T1 + 64`, confirms the physical `~0.286` `GI2` sidelobe `< 0.35`, and returns exact zeros on zero-energy input (`PASSED`).
  2. Verified `acquire_ltf_timing()` recovers exact 0-sample errors across known offsets (`0, 50, 120, 400`), restricted search windows, and invalid-input validation (`PASSED`).
  3. Verified `0`-sample timing error under AWGN at `20, 10, 5 dB`, confirmed `single_normalized` $+64$ `T2` confusion, and verified `dual_normalized` immunity to $10\times$ interference bursts where `dual_raw` fails (`PASSED`).
  4. Verified large-CFO limitation (`+250 kHz` destroys uncompensated LTF peak, $M_{\text{LTF}}[T_1] < 0.2$) and full Task 1 $\rightarrow$ Task 2 $\rightarrow$ Task 3 handoff recovery (`PASSED`).
  5. Verified `argmax` (`+1` sample late) vs. `first_peak(0.4)` (`0` error) on deterministic NLOS multipath (`PASSED`).
- **Observed Limitations:**
  - **Requires prior coarse CFO correction:** Uncompensated frequency offsets on the order of $\ge 150\text{–}250\text{ kHz}$ cause phase rotation across the 64-sample LTF integration window and collapse the correlation peak; Task 2 must run first.
  - **Very weak first-arriving NLOS tap:** If the earliest tap carries $< 40\%$ of the strongest tap's power (e.g., `[0.30, 0.90, 0.25]`, where Tap 0 power is $11\%$ of Tap 1), `first_peak(0.4)` also falls back to the stronger delayed tap (`+1` sample late), requiring downstream CP FFT-window backoff (Task 5) to prevent ISI.

![Figure 6: LTF Cross-Correlation Timing Acquisition, Burst Normalization Immunity, Dual-Peak Identification, and Multipath Peak Rules](figures/fig6_ltf_timing_acquisition.png)

*Figure 6 Explanation:* Top-left: $M_{\text{LTF}}(d)$ and normalized dual-symbol score $\frac{1}{2}(M_{\text{LTF}}[d] + M_{\text{LTF}}[d+64])$ lock onto exact sample indices $T_1 = 342$ and $T_2 = 406 = T_1 + 64$ at $10\text{ dB}$ SNR while revealing the expected `~0.29` $\text{GI}_2$ partial-overlap sidelobe 64 samples before $T_1$. Top-right: Under a $5\times$-amplitude pre-packet interference burst (`[10:150]`), unnormalized `dual_raw` triggers falsely at `-341` samples, whereas `dual_normalized` stays locked at `0`-sample error. Bottom-left: Across 200 AWGN trials at $20, 10,$ and $5\text{ dB}$, `single_normalized` confuses $T_2$ for $T_1$ in $47.0\%\text{–}50.5\%$ of trials, while `dual_normalized` achieves $100.0\%$ exact $T_1$ detection. Bottom-right: Under $10\text{ dB}$ multipath, `first_peak(ratio=0.4, lookback=16)` matches `argmax` on LOS (`100.0%`), improves NLOS `[0.55, 0.80, 0.25]` from `0.0%` to `99.5%`, and raises exact $T_1$ acquisition across 500 random $50\text{ ns}$ Rayleigh channels from `67.0%` ($\text{MAE}=0.43$) to `83.8%` ($\text{MAE}=0.18$).

### 4.4 Task 4: Fine CFO Estimation and Compensation Using the LTF

#### Purpose & Mathematical Formulation
After Task 2 reduces large initial CFO to a coarse residual well inside $\pm 156.25\text{ kHz}$ and Task 3 locks onto the exact start of the first LTF training symbol $T_1$ (`t1_idx`), `estimate_fine_cfo(signal, t1_idx)` (`src/ofdm/sync.py`) estimates the remaining residual CFO by correlating the two identical $64$-sample LTF symbols $T_1$ and $T_2$ spaced $N_{\text{LTF}} = 64$ samples apart:

$$P_{\text{LTF}}(d_{T_1}) = \sum_{n=0}^{63} r_c[d_{T_1} + n + 64]\, r_c^*[d_{T_1} + n], \qquad \widehat{\Delta f}_{\text{fine}} = \frac{f_s}{2\pi \cdot 64} \arg\!\big(P_{\text{LTF}}(d_{T_1})\big)$$

The coarse-compensated stream $r_c[n]$ is then derotated by calling `compensate_cfo(r_c, f_fine)` (completing total frequency correction $\widehat{\Delta f}_{\text{total}} = \widehat{\Delta f}_{\text{coarse}} + \widehat{\Delta f}_{\text{fine}}$). Because the correlation lag is $4\times$ wider than the STF ($64$ vs. $16$ samples), the unambiguous range narrows by $4\times$ to $\pm f_s / (2 \cdot 64) = \pm 156.25\text{ kHz}$ (wrapping modulo $312.5\text{ kHz}$), while frequency estimation precision improves substantially across all SNRs. Crucially, correlation must start at **`T1`** ($d_0 + 192$) rather than **`GI2`** ($d_0 + 160$) because $\text{GI}_2$ absorbs trailing multipath echoes from the STF, breaking strict $64$-sample periodicity across the STF/LTF boundary.

#### Interface, Verification Setup & Quantitative Results
- **Function (`src/ofdm/sync.py`):** `estimate_fine_cfo(signal, t1_idx, ltf_len=64, fs=20e6) -> float` with zero-energy safety (`0.0` return) and strict index/length validation.
- **Verification (`tests/test_sync.py` — 5/5 new tests, `fig7`):**
  1. **Noiseless & Wrap-Around:** Exact recovery across $[0, \pm 150]\text{ kHz}$ (max error $2.91\times 10^{-11}\text{ Hz}$); $+200\text{ kHz}$ wraps cleanly modulo $312.5\text{ kHz}$ to $-112.50\text{ kHz}$.
  2. **Coarse vs. Fine AWGN Accuracy (200 trials/SNR):** Cuts CFO RMSE by $\approx 2.4\text{–}3.2\times$ relative to Task 2 coarse CFO (`5.10 -> 2.06 kHz` at $10\text{ dB}$; `1.52 -> 0.64 kHz` at $20\text{ dB}$; `0.86 -> 0.34 kHz` at $25\text{ dB}$).
  3. **`T1` vs. `GI2` Under Multipath ($L_{\text{ch}}=4$ taps):** Starting inside `GI2` creates an irreversible $1.39\text{ kHz}$ noiseless bias floor (`1.49 kHz` RMSE at $20\text{ dB}$), whereas starting at `T1` achieves $4.55\times 10^{-13}\text{ Hz}$ noiseless error (`0.61 kHz` RMSE at $20\text{ dB}$).
  4. **End-to-End Task 1 $\rightarrow$ 2 $\rightarrow$ 3 $\rightarrow$ 4 Chain ($+250\text{ kHz}$, $-480\text{ kHz}$):** Across 200 trials per SNR, fine CFO reduces 15-symbol RMS carrier phase drift from $142.7^\circ$ to $56.3^\circ$ at $10\text{ dB}$ (`5.06 -> 1.99 kHz` RMS residual) and from $44.2^\circ$ to $17.2^\circ$ at $20\text{ dB}$ (`1.57 -> 0.61 kHz`).

![Figure 7: Fine LTF CFO Capture Range, Coarse vs. Fine AWGN RMSE, T1 vs. GI2 Multipath Isolation, and E2E Phase Drift](figures/fig7_fine_cfo_verification.png)

*Figure 7 Explanation:* Top-left: Linear recovery across $[-156.25, +156.25]\text{ kHz}$ and modulo-$312.5\text{ kHz}$ wrapping outside (confirming why Task 2 coarse CFO must hand off within $\pm 156.25\text{ kHz}$). Top-right: Fine LTF CFO improves on coarse STF CFO RMSE by $2.48\times\text{–}3.23\times$ across $0\text{–}25\text{ dB}$ SNR. Bottom-left: Under 4-tap multipath, starting inside `GI2` stalls at a `1.39 kHz` floor due to STF echo leakage, whereas starting at `T1` remains unbiased. Bottom-right: Across 200 full Task 1–4 chains at $+250\text{ kHz}$, fine CFO reduces cumulative 15-symbol constellation phase drift by $> 2.5\times$, enabling clean downstream pilot tracking in Phase I Task 6.

---

### 4.5 Task 5: CP-Based OFDM Symbol Timing and Delay-Spread Analysis

#### Purpose & Mathematical Formulation
Every IEEE 802.11a OFDM symbol (`SIGNAL` starting at $d_0 + 320$ and subsequent `DATA` symbols spaced by $N_{\text{SYM}} = 80$) begins with an $N_{\text{CP}} = 16$-sample cyclic prefix copied from the last $16$ samples of its $N_{\text{FFT}} = 64$-sample body. `cp_correlation()` and `estimate_cp_symbol_timing()` (`src/ofdm/sync.py`) slide a 16-sample conjugate window spaced by $N_{\text{FFT}} = 64$ and average across $M$ consecutive OFDM symbols:

$$P_{\text{CP}}(d) = \sum_{n=0}^{15} r[d + n + 64]\, r^*[d + n], \qquad M_{\text{CP}}(d) = \frac{|P_{\text{CP}}(d)|^2}{E_1(d)\,E_2(d)}, \qquad S_M(d) = \frac{1}{M}\sum_{m=0}^{M-1} M_{\text{CP}}(d + 80m)$$

Unlike the known deterministic LTF preamble, a single 16-sample CP correlates unknown data samples, yielding lower standalone acquisition SNR (and high correlation inside the $16$-periodic STF if searched blindly without LTF priming). Therefore, CP correlation is used downstream of LTF (`search_start >= t1_hat + 64`) for **symbol-boundary verification/tracking** and for placing the 64-point FFT window safely inside the ISI-free margin $[D, N_{\text{CP}}]$ under multipath channels with maximum echo lag $D = L_{\text{ch}} - 1$.

#### Interface, Verification Setup & Quantitative Results
- **Functions (`src/ofdm/sync.py`):**
  - `cp_correlation(signal, cp_len=16, fft_len=64, energy_eps=1e-12) -> (p_cp, metric_cp)`
  - `estimate_cp_symbol_timing(signal, num_symbols=1, symbol_len=80, cp_len=16, fft_len=64, search_start=0, search_end=None, metric_mode="normalized", energy_eps=1e-12) -> (sym_start, score)`
- **Verification (`tests/test_sync.py` — 4/4 new tests, `fig8`):**
  1. **Known Symbol Boundaries & Multi-Symbol Averaging Gain (200 trials):** At $5\text{ dB}$ SNR, normalized multi-symbol averaging cuts symbol timing RMSE from `0.75` (`1` symbol) to `0.32` (`4` symbols), `0.07` (`6` symbols), and `0.00` (`12` symbols); at $10\text{ dB}$, normalized `M_CP` hits `0.00` RMSE from `2` symbols onward while unnormalized `|P_CP|` suffers `0.99`–`1.73` samples RMSE at `1–2` symbols.
  2. **Delay Spread vs. Valid 64-pt FFT Window (`EVM` Analysis):** Under a causal 5-tap channel ($D = 4 \le N_{\text{CP}} = 16$), every FFT window offset $\in [4, 16]$ achieves exact zero-ISI circular convolution (`EVM <= 0.0001%`), whereas sampling too early (`offset = 0 < D`, `EVM = 10.61%`) or too late (`offset = 18 > N_CP`, `EVM = 31.04%`) incurs severe ISI/ICI; an excessive channel with $D = 20 > N_{\text{CP}}$ leaves **no** ISI-free window (`min EVM = 27.50%`).
  3. **Interference Immunity (`normalized` vs. `magnitude`):** Under a $25\times$ pre-symbol broadband burst (`[d0+260:d0+315]` at $10\text{ dB}$ SNR), `metric_mode="magnitude"` triggers falsely inside the burst (`-64` samples error), whereas `metric_mode="normalized"` remains locked at `0`-sample error.

![Figure 8a: CP Sliding Correlation, Multi-Symbol Averaging RMSE, Delay-Spread FFT Window EVM, and Normalized vs. Magnitude Burst Immunity](figures/fig8_cp_symbol_timing.png)

*Figure 8a Explanation:* Top-left: $6$-symbol averaging suppresses spurious single-symbol fluctuations and aligns cleanly on the $80$-sample OFDM symbol grid ($d = 470, 550, 630$). Top-right: Averaging $\ge 6$ symbols drives timing RMSE below `0.08` samples even at $5\text{ dB}$ SNR, with energy-normalized $M_{\text{CP}}$ strictly outperforming unnormalized $|P_{\text{CP}}|$. Bottom-left: Empirical proof of the cyclic prefix condition—for maximum channel lag $D = 4 \le N_{\text{CP}}$, all FFT offsets in $[4, 16]$ sit on a zero-ISI plateau ($\le 10^{-4}\%$ EVM), while exceeding the CP ($D = 20$) yields an irreducible $27.5\%$ EVM floor. Bottom-right: Energy normalization prevents a $25\times$ broadband interference spike before `SIGNAL` from pulling the symbol detector off $d = 470$ (`-64` error with raw $|P_{\text{CP}}|$ vs. `0` with $M_{\text{CP}}$).

### 4.6 Task 6: Channel Estimation and Frequency-Domain Equalization (`src/ofdm/equalizer.py`)

- **Purpose & Module Interface:**
  - `remove_cp_and_fft(symbol, cp_offset=16) -> (fft_bins, data_syms, pilot_syms)`: Extracts the 64-sample FFT window starting at `cp_offset` $\in [0, 16]$, computes the 64-point FFT, and slices the 48 `DATA_SUBCARRIERS` and 4 `PILOT_SUBCARRIERS`. Supporting configurable `cp_offset < 16` allows the receiver to absorb multipath delay spread without ISI, with any common early sample shift absorbed cleanly into the LTF channel estimate.
  - `estimate_channel_ltf(ltf_t1, ltf_t2) -> (h_est, noise_var)`: Estimates the 64-bin channel frequency response on all 52 active subcarriers ($k \in [-26, -1] \cup [1, 26]$, zeroing DC and guard bins) and extracts the per-subcarrier noise variance for MMSE equalization.
  - `equalize_zf(rx_syms, h_syms, eps=1e-12)` & `equalize_mmse(rx_syms, h_syms, noise_var, signal_var=1.0, eps=1e-12)`: Frequency-domain per-subcarrier equalizers.
  - `track_pilot_phase(eq_data, eq_pilots, symbol_index, pilot_weights=None) -> (corrected_data, phase_rad)`: Estimates and removes symbol-by-symbol Common Phase Error (CPE) from the 4 known BPSK pilots (`PILOT_POLARITY_SEQ[symbol_index % 127] * [1, 1, 1, -1]`), with optional MRC weights $w_i = |\widehat{H}[k_{p,i}]|^2$ to suppress faded pilots.
- **Equations Implemented (CIE 478 Section 4.6 & IEEE 802.11a Clause 17.3.5.9):**
  $$\widehat{H}[k] = \frac{\frac{1}{2}\big(Y_1[k] + Y_2[k]\big)}{L[k]}, \qquad \widehat{\sigma}_n^2 = \frac{1}{2 \cdot 52} \sum_{k \in \mathcal{A}} \big|Y_1[k] - Y_2[k]\big|^2$$
  $$\widehat{X}_{\text{ZF}}[k] = \frac{Y[k]}{\widehat{H}[k]}, \qquad \widehat{X}_{\text{MMSE}}[k] = \frac{\widehat{H}^*[k]}{|\widehat{H}[k]|^2 + \widehat{\sigma}_n^2 / \sigma_s^2}\,Y[k]$$
  $$\widehat{\phi}_m = \arg\!\left(\sum_{i=0}^{3} w_i\,\widehat{X}_{\text{pilot}}[i]\,P_m^*[i]\right), \qquad \widehat{X}_{\text{corr}}[k] = \widehat{X}[k]\,e^{-j\widehat{\phi}_m}$$
- **Controlled Unit Test Results (`tests/test_equalizer.py` — `5/5` passed):**
  1. Verified exact round-trip of 48 data + 4 pilot subcarriers, zero DC/guard energy, and exact linear phase ramp $e^{-j 2\pi k \cdot 4 / 64}$ under early `cp_offset = 12` (`PASSED`).
  2. Verified flat (`1+0j`) and 4-tap multipath channel estimation (`atol=1e-12` vs. `np.fft.fft(h_taps, 64)`) and confirmed that matched 4-sample early shifts in $\text{GI}_2$ and $\text{CP}$ cancel cleanly in `equalize_zf` (`PASSED`).
  3. Verified ~3 dB channel-estimation MSE reduction from averaging $T_1, T_2$ (`ratio = 0.497` at $10\text{ dB}$: $0.04230$ vs. $0.08515$) and unbiased `noise_var` recovery across $5, 10, 20\text{ dB}$ AWGN (`PASSED`).
  4. Verified noiseless 16-QAM multipath equalization (`atol=1e-12`) and confirmed that under a deep spectral null (`h = [1.0, -0.95]`) with AWGN, `equalize_mmse` reduces equalized symbol MSE from `1.2975` to `0.2318` at $10\text{ dB}$ and from `2.8058` to `0.1268` at $15\text{ dB}$ (`PASSED`).
  5. Verified `track_pilot_phase()` across `mod-127` pilot flips, reduced 16-QAM constellation MSE from `0.2571` to `0.1628` under $1200\text{ Hz}$ residual CFO + 4-tap multipath + $20\text{ dB}$ AWGN, and confirmed MRC pilot weights ($|H|^2$) cut phase RMSE by $>2\times$ when one pilot is in a $26\text{ dB}$ fade (`PASSED`).
- **Observed Limitations:**
  - Zero-Forcing (`equalize_zf`) amplifies noise by $1 / |\widehat{H}[k]|^2$ on spectral nulls—especially when noisy LTF estimates dip near zero (`15 dB` ZF MSE `2.8058`)—so downstream soft demapping must weight ZF outputs by `csi_weights = |H_hat|^2` (or use MMSE).
  - Single-tap equalization and common-phase pilot tracking assume channel coherence time spans the packet and delay spread remains within the cyclic prefix ($N_{\text{CP}} = 16$ samples $= 0.8\ \mu\text{s}$).

![Figure 8b: Task 6 Verification — LTF Channel Estimation, ZF vs. MMSE Deep-Null MSE, and Pilot Phase Tracking](figures/fig8_channel_est_and_equalization.png)

*Figure 8b Explanation:* Top-left compares 1-symbol vs. 2-symbol averaged LTF $|H[k]|$ against the true 4-tap multipath response at $15\text{ dB}$ AWGN. Top-right shows exact $\sim 3\text{ dB}$ MSE improvement (`0.08515` $\rightarrow$ `0.04230` at $10\text{ dB}$) matching the theoretical $\sigma_W^2 / 2$ curve across $0\text{–}25\text{ dB}$. Bottom-left demonstrates MMSE avoiding ZF's spectral-null noise amplification on `h = [1, -0.95]` (`0.2318` vs. `1.2975` at $10\text{ dB}$; `0.1268` vs. `2.8058` at $15\text{ dB}$). Bottom-right illustrates 16-QAM constellation recovery before (`MSE = 0.2571`) and after (`MSE = 0.1628`) pilot phase tracking under $1200\text{ Hz}$ residual CFO and $20\text{ dB}$ AWGN.

### 4.7 Task 7: Subcarrier Demapping and Viterbi Data Recovery (`src/ofdm/decoder.py`)

- **Purpose & Module Interface:**
  - `demap_symbols_soft(symbols, modulation, csi_weights=None)` & `demap_symbols_hard(symbols, modulation)`: Decompose square Gray-coded constellations (`BPSK`, `QPSK`, `16-QAM`, `64-QAM`) into independent I/Q PAM axes and compute max-log soft bit metrics $\Lambda_b = \frac{1}{4}(\min_{s \in S_0}(v - s)^2 - \min_{s \in S_1}(v - s)^2)$, optionally scaled by per-subcarrier CSI reliability `csi_weights = |H[k]|^2`.
  - `deinterleave(values, n_bpsc, n_cbps)`: Exact inverse of `interleave()` per Clause 17.3.5.6 Equations (18)–(19), preserving element `dtype` (`uint8` or `float64`).
  - `depuncture(values, coding_rate="1/2", soft=True)` & `viterbi_decode(values, coding_rate="1/2", soft=True, terminated=False)`: Re-inserts `0.0` erasures at punctured slots (`1/2`, `2/3`, `3/4`), maps hard bits to bipolar `{-1, +1}`, and runs vectorized 64-state $K=7$ (`g0 = 133_8`, `g1 = 171_8`) Add–Compare–Select maximizing correlation $r_a c_a + r_b c_b$ (`terminated=True` for `SIGNAL`; `terminated=False` argmax for `DATA` due to scrambled `PAD` bits).
  - `parse_signal_bits(bits) -> (rate_mbps, length_bytes, is_valid)` & `recover_psdu(decoded_data_bits, length_bytes) -> (psdu, scrambler_seed)`: Validates `SIGNAL` rate, reserved bit, length, even parity, and 6 tail bits; rewinds the $S(x) = x^7 + x^4 + 1$ LFSR 7 ticks from the first 7 zero-`SERVICE` bits to recover the exact 7-bit scrambler seed blindly, descrambles, and packs PSDU bytes LSB-first.
- **Controlled Unit Test Results (`tests/test_decoder.py` — `5/5` passed; `39/39` full suite):**
  1. Exhaustive hard & soft demapper round-trip verified across every point of BPSK (2), QPSK (4), 16-QAM (16), and 64-QAM (64), plus `csi_weights` scaling (`PASSED`).
  2. Verified `deinterleave()` exact index bijection across all four IEEE 802.11a modes `(1, 48)`, `(2, 96)`, `(4, 192)`, `(6, 288)` for both `uint8` and `float64` (`PASSED`).
  3. Verified `depuncture()` erasure positions and noiseless `viterbi_decode()` across rates `1/2`, `2/3`, `3/4`, plus $>2\times$ fewer bit errors with soft vs. hard Viterbi under AWGN (`PASSED`).
  4. Verified `parse_signal_bits()` across all 8 rates and single-bit error flags, plus exhaustive `recover_psdu()` recovery across all **127 valid scrambler seeds (`1..127`)** and `seed=0` fallback (`PASSED`).
  5. Verified full Milestone 4 decode (`LTF -> Equalizer -> Pilot Track -> SIGNAL -> DATA -> PSDU`) across **all 8 IEEE 802.11a rates (`6..54 Mbps`)** under a 4-tap multipath channel with **0 bit errors**, and confirmed CSI-weighted soft Viterbi (`|H|^2`) strictly outperforms unweighted hard Viterbi under a deep spectral null (`PASSED`).
- **Observed Limitations:**
  - Feeding **unweighted** soft LLRs from a ZF equalizer into Viterbi degrades performance under deep spectral nulls (`BER = 0.0419` vs. `0.0000` at $20\text{ dB}$ for hard Viterbi) because $1/\widehat{H}[k]$ creates large spurious LLRs on faded subcarriers. Multiplying by `csi_weights = |H_hat[k]|^2` restores exact ML bit metrics ($|Y[k] - \widehat{H}[k] s|^2$) and eliminates the error floor, reaching `0` observed errors (`< 8.7e-5`) by $14\text{ dB}$ SNR (`fig9`).

![Figure 9: Task 7 Verification — AWGN Hard vs. Soft Viterbi Coding Gain and Deep-Null CSI Subcarrier Weighting](figures/fig9_decoder_viterbi_verification.png)

*Figure 9 Explanation:* Left (`11,520 bits/SNR` in AWGN): Soft-decision Viterbi delivers a consistent $\approx 2\text{ dB}$ coding gain over hard-decision Viterbi across BPSK $R=1/2$ (`6 Mbps`: `0.0218` vs. `0.1649` at $-2\text{ dB}$), QPSK $R=3/4$ (`18 Mbps`: `0.00226` vs. `0.1596` at $4\text{ dB}$), and 64-QAM $R=3/4$ (`54 Mbps`: `0.0398` vs. `0.2938` at $14\text{ dB}$). Right (`24 Mbps` 16-QAM $R=1/2$ on deep null `h = [1, -0.95]`): Unweighted ZF soft Viterbi suffers severe error-floor degradation from noise-amplified LLRs on the null bin (`0.0419` at $20\text{ dB}$), whereas `ZF + CSI Soft Viterbi (|H[k]|^2)` achieves $>4\text{ dB}$ gain over hard ZF/MMSE (`0.0256` at $10\text{ dB}$, `0` errors by $14\text{ dB}$ vs. $18\text{ dB}$ for hard Viterbi).

---

## 5. Phase II: Receiver Integration and System-Level Evaluation

All seven independently verified Phase I blocks are integrated into a single blind end-to-end complex baseband receiver in [`src/ofdm/receiver.py`](../src/ofdm/receiver.py) (`receive_packet()`, returning a structured `ReceiverResult` dataclass, plus `ber_upper_bound()` for zero-error confidence bounds). The receiver operates directly on a raw complex I/Q stream with **zero prior knowledge** of arrival delay $d_0$, carrier frequency offset, channel impulse response, data rate, PSDU length, or scrambler seed.

### 5.1 Integrated 9-Stage Processing Chain (`src/ofdm/receiver.py`)

0. **Stage 0 — Automatic Gain Control (Bonus, Section 8):** `run_agc()` regulates the input to $P_{\text{target}} = 0.0625$ ($-12\text{ dBFS}$) and freezes the gain on STF confirmation (`enable_agc=True` by default; can be disabled for the pure Section 3 chain).
1. **Stage 1 — STF Packet Detection:** Runs `detect_packet(rx, window_len=32, threshold=0.4, min_plateau=16)` and aborts cleanly with `detected=False` on noise-only or truncated inputs.
2. **Stage 2 — Coarse CFO Estimation & Compensation:** Reuses `stf_autocorrelation()` $P(d)$ with `offset=32, avg_len=32` inside `estimate_coarse_cfo()` and applies time-domain NCO derotation via `compensate_cfo()`.
3. **Stage 3 — Bounded LTF Packet Timing Acquisition:** Searches `acquire_ltf_timing(rx_coarse)` over `[max(0, stf_start + 100), stf_start + 280)` using `dual_normalized` + `first_peak(0.4, lookback=16)` to locate exact $T_1$ and $T_2 = T_1 + 64$.
4. **Stage 4 — Fine CFO Estimation & Compensation:** Runs `estimate_fine_cfo(rx_coarse, t1_idx)` across $T_1/T_2$ (excluding $\text{GI}_2$ for multipath isolation), records `total_cfo_hz = coarse + fine`, and applies a second NCO derotation.
5. **Stage 5 — LTF Channel & Noise Estimation:** Slices `T1` and `T2` shifted by `early_shift = N_CP - cp_offset` inside $\text{GI}_2$ (so any early FFT window backoff cancels identically in equalization) and computes $\widehat{H}[k]$ and $\widehat{\sigma}_n^2$ via `estimate_channel_ltf()`.
6. **Stage 6 — `SIGNAL` Decoding & Validation:** Starts at `sig_start = t1_idx + 128`, runs `remove_cp_and_fft`, ZF/MMSE equalization, MRC-weighted 4-pilot CPE tracking (`symbol_index = 0`), CSI-weighted soft BPSK demapping, deinterleaving, `terminated=True` Viterbi decoding, and `parse_signal_bits()`. Any parity/tail/rate/length failure aborts cleanly (`signal_valid = False`).
7. **Stage 7 — CP Symbol-Timing Consistency Check:** Runs `estimate_cp_symbol_timing()` post-$T_2$ (`[max(t2_idx, sig_start - 32), sig_start + 32)`) across up to `6` OFDM symbols to independently verify symbol-grid alignment (`cp_sym_start_idx`).
8. **Stage 8 — `DATA` Decoding & Blind PSDU Recovery:** Loops over `n_data_syms` symbols with MRC pilot tracking (`symbol_index = 1..n_data_syms`), CSI-weighted (`|H_d|^2`) soft demapping, deinterleaving, `terminated=False` Viterbi decoding, and blind 7-step backward-LFSR `recover_psdu()`.

### 5.2 Required System-Level Tests (CIE 478 Section 5.1)

All seven required system-level impairment tests (plus a 4-tap multipath extension in Test 6b and a `500–670 kHz` boundary stress sweep in Test 7) are automated in [`tests/test_receiver.py`](../tests/test_receiver.py) (`12/12` passed; **`65/65`** full repository suite) and plotted in Figure 10 using a `24 Mbps` (`16-QAM`, $R = 1/2$, `84`-byte PSDU) packet (`30` Monte Carlo trials per AWGN scenario):

| Test | Applied Channel & Impairments | Expected Behavior | Trials | Mean STF Offset (`stf - d0`) | Max LTF `T1` Err | Max CP Err | Coarse CFO RMS Err | Combined CFO RMS Err | Exact PSDU Match |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **T1 — Ideal** | `d0 = 0`, `CFO = 0 Hz`, noiseless, flat | Exact sync & lossless PSDU | 1 | `0.0` samp | `0` samp | `0` samp | `0.00 Hz` | `0.00 Hz` | **100.0%** |
| **T2 — AWGN Only** | `d0 = 0`, `CFO = 0 Hz`, `SNR = 15 dB` | Stable timing, fine CFO cuts jitter | 30 | `0.0` samp | `0` samp | `0` samp | `3051.44 Hz` | `1178.99 Hz` | **100.0%** |
| **T3 — Timing Only** | `d0 = 250`, `CFO = 0 Hz`, noiseless | Idle rejected, exact `T1 = d0+192` | 1 | `-20.0` samp | `0` samp | `0` samp | `0.00 Hz` | `0.00 Hz` | **100.0%** |
| **T4 — CFO Only** | `d0 = 0`, `CFO = +250 kHz`, `phi0 = 0.5 rad` | Exact coarse+fine lock & PSDU | 1 | `0.0` samp | `0` samp | `0` samp | `0.00 Hz` | `0.00 Hz` | **100.0%** |
| **T5 — Timing + CFO** | `d0 = 195`, `CFO = -280 kHz`, `phi0 = 0.5 rad` | Joint timing & negative CFO lock | 1 | `-20.0` samp | `0` samp | `0` samp | `0.00 Hz` | `0.00 Hz` | **100.0%** |
| **T6a — AWGN+T+CFO** | `d0 = 220`, `CFO = +240 kHz`, `SNR = 15 dB` | Full noisy blind recovery | 30 | `-18.8` samp | `0` samp | `0` samp | `2533.48 Hz` | `986.28 Hz` | **100.0%** |
| **T6b — + 4-Tap MP** | `d0 = 220`, `CFO = +240 kHz`, 4-tap FIR, `18 dB` | Full multipath + sync recovery | 30 | `-18.9` samp | `0` samp | `0` samp | `1992.70 Hz` | `806.16 Hz` | **100.0%** |
| **T7 — Near Boundary** | `d0 = 180`, `CFO = +590 kHz`, `SNR = 18 dB` | Lock inside $\pm 625\text{ kHz}$; fail beyond | 30 | `-19.6` samp | `0` samp | `0` samp | `1862.75 Hz` | `661.28 Hz` | **100.0%** |

*Test 7 Boundary Stress Sweep (`500..670 kHz` @ `18 dB` AWGN, `30` packets/point):* Exact PSDU recovery stays at **`100.0%`** for all offsets from `500 kHz` through **`620 kHz`** (`99.2%` of the theoretical $+625\text{ kHz}$ ceiling), falls to **`56.7%`** right at **`625 kHz`** (where AWGN pushes roughly half of the coarse phase estimates past $+\pi$), and drops cleanly to **`0.0%`** for all offsets $\ge 635\text{ kHz}$ (`+660 kHz` aliases to `-590 kHz` in `test_phase2_sys7_cfo_near_unambiguous_boundary`).

![Figure 10: Phase II Section 5.1 — Integrated Receiver Verification Across All 7 Required System-Level Scenarios](figures/fig10_phase2_system_tests.png)

*Figure 10 Explanation:* Top-left shows Stage 1 STF intentionally triggering ~19–20 samples early on the rising edge of delayed packets (`T3, T5, T6a, T6b, T7`), while Stage 3 LTF timing and Stage 7 CP timing lock consistently to **`0`-sample error** on every single test and trial. Top-right shows Stage 4 Fine CFO reducing 30-trial RMS frequency error by `~2.5x–2.8x` on every noisy case (`3051 -> 1179 Hz` in T2; `2533 -> 986 Hz` in T6a; `1863 -> 661 Hz` in T7) while noiseless cases hit `< 1e-5 Hz`. Bottom-left contrasts the smeared raw uncompensated `16-QAM` RX constellation (`T6b`) against tight recovered clusters for both `T6b` (multipath + delay + `+240 kHz`) and `T7` (`+590 kHz`). Bottom-right maps the exact Test 7 hard wrap wall at `+625 kHz`.

#### Experimentally Verified Phase II Limitations
1. **Hard Coarse-CFO Wrap Ceiling ($\pm 625\text{ kHz}$):** Exceeding $\pm f_s / (2 \cdot 16) = \pm 625\text{ kHz}$ aliases the STF phase modulo $1,250\text{ kHz}$, yielding `0%` recovery above `635 kHz` (`fig10` Panel D). Under IEEE 802.11a's $\pm 20\text{ ppm}$ crystal tolerance ($\pm 232\text{ kHz}$ max combined TX+RX at $5.8\text{ GHz}$), this still leaves $> 390\text{ kHz}$ of margin.
2. **Low-SNR Detection & `SIGNAL` Header Dropouts ($\text{SNR} \le 4\text{ dB}$):** At `0–2 dB`, STF detection drops (`18%–74%` in Section 5.3 below, consistent with `fig4b`), and uncorrectable `SIGNAL` errors fail parity/tail validation (`signal_valid = False`), aborting decoding cleanly before `DATA`.
3. **Multipath Delay Spread ($D > 16$) & Weak-First-Tap NLOS:** Zero-ISI equalization requires channel echoes to stay within the 16-sample (`0.8 us`) CP (`D = 20 > 16` yields an irreducible `27.50%` EVM floor in `fig8_cp_symbol_timing`). Under severe `50 ns` Rayleigh NLOS, `first_peak(0.4)` locks exactly on `83.8%` of draws (`fig6`), and small timing slips can be absorbed via matched early `cp_offset < 16` shifting on LTF $\text{GI}_2$ and OFDM symbols (verified in `test_receiver_options_and_ber_upper_bound`).
4. **Floating-Point Scope & Extreme Unscaled Inputs:** This section evaluates the floating-point receiver; finite word-length effects are evaluated in Section 6 and the AGC in Section 8. Without AGC, very weak signals near `1e-9` amplitude fall below the correlator `energy_eps = 1e-12` zero-guard (`test_sync.py`).

### 5.3 BER Versus SNR Evaluation (CIE 478 Section 5.2)

#### Simulation Conditions & Statistical Confidence Bound Methodology
- **Packet & Impairment Setup:** Each Monte Carlo packet transmits `125` random PSDU bytes (`1,000` bits/packet) with a fresh random valid scrambler seed (`1..127`), arrival delay `d0 = 180` samples (`100` trailing zeros), `CFO = +240 kHz`, uniform random carrier phase $\phi_0 \sim \mathcal{U}[0, 2\pi)$, and AWGN scaled to active-packet time-domain `SNR_TD`.
- **Sample Size:** `50` packets (`50,000` payload bits) per SNR point for AWGN and 4-tap fixed multipath curves; `80` packets (`80,000` payload bits, independent Rayleigh channel draw per packet via `generate_rayleigh_taps(5, rms_delay_ns=50.0, normalize_energy=False)`) per SNR point for the 5-tap Rayleigh NLOS curve.
- **Honest End-to-End Error Accounting:** Whenever STF fails to detect a packet or `SIGNAL` fails validation (`signal_valid = False` or wrong length), the missed packet is counted as `50%` random bit errors (`500` errors) rather than discarded, alongside explicit reporting of detection (`Det%`) and valid-header (`Hdr%`) rates.
- **Zero-Error 95% Statistical Upper Confidence Bound:** Whenever `0` bit errors are observed out of $N$ tested bits, BER is **never** reported as `0`; instead `ber_upper_bound(N, 0.95)` computes the exact one-sided binomial bound:
  $$P(0\text{ errors} \mid \text{BER} = p) = (1 - p)^N \le 1 - 0.95 \implies p_{\text{upper},95\%} = 1 - 0.05^{1/N} \approx \frac{3}{N}$$
  giving **$p_{\text{upper},95\%} = 5.99 \times 10^{-5}$** for $N = 50{,}000$ bits and **$3.74 \times 10^{-5}$** for $N = 80{,}000$ bits.

#### Table 5.3a — Multi-Rate Full Blind Receiver BER vs. SNR (AWGN + `d0 = 180` + `CFO = +240 kHz`, `50,000` bits/SNR)

| Rate & Mode | SNR (dB) | Transmitted Bits | Observed Bit Errors | Effective BER (or 95% UCB) | Det / Hdr OK |
|---|---:|---:|---:|---:|---:|
| **6 Mbps** (BPSK $R=1/2$) | `0.0` | `50,000` | `22,567` | `4.513e-1` | `18.0% / 12.0%` |
| | `1.0` | `50,000` | `17,217` | `3.443e-1` | `34.0% / 32.0%` |
| | `2.0` | `50,000` | `7,106` | `1.421e-1` | `74.0% / 72.0%` |
| | `3.0` | `50,000` | `510` | `1.020e-2` | `98.0% / 98.0%` |
| | `4.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| | `6.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| **12 Mbps** (QPSK $R=1/2$) | `2.0` | `50,000` | `13,123` | `2.625e-1` | `80.0% / 80.0%` |
| | `3.0` | `50,000` | `4,916` | `9.832e-2` | `96.0% / 96.0%` |
| | `4.0` | `50,000` | `1,052` | `2.104e-2` | `100.0% / 100.0%` |
| | `5.0` | `50,000` | `163` | `3.260e-3` | `100.0% / 100.0%` |
| | `6.0` | `50,000` | `9` | `1.800e-4` | `100.0% / 100.0%` |
| | `8.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| | `10.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| **24 Mbps** (16-QAM $R=1/2$) | `6.0` | `50,000` | `13,575` | `2.715e-1` *(Ideal: `2.828e-1`)* | `100.0% / 100.0%` |
| | `7.0` | `50,000` | `6,710` | `1.342e-1` *(Ideal: `1.186e-1`)* | `100.0% / 100.0%` |
| | `8.0` | `50,000` | `1,656` | `3.312e-2` *(Ideal: `4.838e-2`)* | `100.0% / 100.0%` |
| | `9.0` | `50,000` | `808` | `1.616e-2` *(Ideal: `1.050e-2`)* | `100.0% / 100.0%` |
| | `10.0` | `50,000` | `59` | `1.180e-3` *(Ideal: `5.400e-4`)* | `100.0% / 100.0%` |
| | `12.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** *(Ideal: `0`)* | `100.0% / 100.0%` |
| | `14.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** *(Ideal: `0`)* | `100.0% / 100.0%` |
| **54 Mbps** (64-QAM $R=3/4$) | `12.0` | `50,000` | `23,653` | `4.731e-1` | `100.0% / 100.0%` |
| | `13.0` | `50,000` | `21,595` | `4.319e-1` | `100.0% / 100.0%` |
| | `14.0` | `50,000` | `17,712` | `3.542e-1` | `100.0% / 100.0%` |
| | `15.0` | `50,000` | `10,402` | `2.080e-1` | `100.0% / 100.0%` |
| | `16.0` | `50,000` | `4,460` | `8.920e-2` | `100.0% / 100.0%` |
| | `17.0` | `50,000` | `1,129` | `2.258e-2` | `100.0% / 100.0%` |
| | `18.0` | `50,000` | `66` | `1.320e-3` | `100.0% / 100.0%` |
| | `20.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |

#### Table 5.3b — Channel Model Comparison at `12 Mbps` QPSK $R=1/2$ (`d0 = 180`, `CFO = +240 kHz`)

| Channel Model | SNR (dB) | Transmitted Bits | Observed Bit Errors | Effective BER (or 95% UCB) | Det / Hdr OK |
|---|---:|---:|---:|---:|---:|
| **4-Tap Fixed Multipath** | `2.0` | `50,000` | `17,030` | `3.406e-1` | `82.0% / 80.0%` |
| `[0.82, 0.42e^-0.8j, 0.28e^1.2j, 0.14]` | `4.0` | `50,000` | `3,168` | `6.336e-2` | `100.0% / 100.0%` |
| | `5.0` | `50,000` | `1,092` | `2.184e-2` | `100.0% / 100.0%` |
| | `6.0` | `50,000` | `134` | `2.680e-3` | `100.0% / 100.0%` |
| | `7.0` | `50,000` | `19` | `3.800e-4` | `100.0% / 100.0%` |
| | `8.0` | `50,000` | `3` | `6.000e-5` | `100.0% / 100.0%` |
| | `10.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| | `12.0` | `50,000` | `0` | **`< 5.99e-5` (95% UCB)** | `100.0% / 100.0%` |
| **5-Tap Rayleigh 50 ns NLOS** | `4.0` | `80,000` | `17,863` | `2.233e-1` | `80.0% / 77.5%` |
| `(80 fresh draws/SNR)` | `6.0` | `80,000` | `15,120` | `1.890e-1` | `83.8% / 82.5%` |
| | `8.0` | `80,000` | `3,749` | `4.686e-2` | `97.5% / 97.5%` |
| | `10.0` | `80,000` | `1,515` | `1.894e-2` | `98.8% / 98.8%` |
| | `12.0` | `80,000` | `610` | `7.625e-3` | `100.0% / 100.0%` |
| | `14.0` | `80,000` | `117` | `1.463e-3` | `100.0% / 100.0%` |
| | `16.0` | `80,000` | `0` | **`< 3.74e-5` (95% UCB)** | `100.0% / 100.0%` |
| | `18.0` | `80,000` | `0` | **`< 3.74e-5` (95% UCB)** | `100.0% / 100.0%` |
| | `22.0` | `80,000` | `0` | **`< 3.74e-5` (95% UCB)** | `100.0% / 100.0%` |

![Figure 11: Phase II Section 5.2 — Full Integrated Receiver BER vs. SNR Across Rates and Channel Models](figures/fig11_phase2_ber_vs_snr.png)

*Figure 11 Discussion:*
1. **Expected Rate Separation & Waterfall Slopes (Left):** Across combined timing (`d0 = 180`) and CFO (`+240 kHz`) impairments, `6 Mbps` (BPSK $R=1/2$), `12 Mbps` (QPSK $R=1/2$), `24 Mbps` (16-QAM $R=1/2$), and `54 Mbps` (64-QAM $R=3/4$) reach `BER < 10^-3` near `3.5 dB`, `5.5 dB`, `10.1 dB`, and `18.1 dB` respectively, transitioning cleanly into `0` observed bit errors (`< 5.99e-5` at 95% confidence) at `4`, `8`, `12`, and `20 dB`.
2. **Low-SNR Front-End Bottleneck (`0–2 dB`):** At `6 Mbps`, the `0–2 dB` region is dominated by STF packet detection (`18% -> 74%`) and `SIGNAL` validation (`12% -> 72%`), matching our Task 1 sweep (`fig4b`); once `SNR >= 4 dB`, synchronization and header recovery reach `100.0%`.
3. **Negligible Synchronization Implementation Loss (`< 0.3 dB`):** Comparing `24 Mbps` Full Blind RX directly against the genie-aided `24 Mbps` Ideal-Sync reference confirms that blind STF detection, coarse+fine CFO cancellation, LTF timing, and 4-pilot tracking add less than `0.3 dB` SNR loss across the entire waterfall (`1.18e-3` vs. `5.40e-4` at `10 dB`, both reaching `0` errors by `12 dB`).
4. **Multipath Frequency-Selectivity & Rayleigh Fading (Right):** At `12 Mbps`, the fixed 4-tap multipath channel adds `~1.5 dB` SNR penalty relative to flat AWGN (reaching `0` errors by `10 dB` vs. `8 dB`), while the random 5-tap `50 ns` Rayleigh NLOS channel exhibits the expected shallower fading slope (`~8 dB` penalty at `BER = 10^-3`) because individual deep-fade realizations drop instantaneous SNR — yet `ZF + |H|^2` CSI soft Viterbi exploits subcarrier frequency diversity across the 48 interleaved tones and reaches `0 / 80,000` errors (`< 3.74e-5` at 95% confidence) by `16 dB`.

### 5.4 Comprehensive Decision-Variable Parameter Sweeps (`tests/test_decision_sweeps.py`)

Every remaining design parameter not covered by the earlier Task 1–6 sweeps was independently swept and verified in [`tests/test_decision_sweeps.py`](../tests/test_decision_sweeps.py) (`7/7` passed) and [`fig13_decision_variable_sweeps.png`](figures/fig13_decision_variable_sweeps.png):

| Decision Variable | Swept Range | Key Quantitative Result | Selected Value |
|---|---|---|---|
| **Coarse CFO `offset`** | `{0, 8, 16, 32, 48, 64, 80, 96, 112}` | `offset=0` suffers rising-edge noise (`10.32 kHz` @ 6 dB, `7.53 kHz` @ 10 dB); `offset=112` spills into $\text{GI}_2$ (`18.43 kHz` @ 6 dB, `8.14 kHz` @ 10 dB); flat floor across `32..64` (`8.28–8.75 kHz` @ 6 dB, `5.07–5.47 kHz` @ 10 dB). | **`offset = 32`** |
| **LTF `first_peak_ratio`** | `{0.15, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00}` | Over 250 50 ns Rayleigh NLOS draws @ 10 dB: `0.15` leaks `6.0%` early false triggers; `1.00` (`argmax`) drops to `69.2%` exact $T_1$; `0.40` achieves `86.4%` exact $T_1$ with **`0.0%` early triggers**. | **`0.40`** |
| **LTF `first_peak_lookback`** | `{0, 4, 8, 16, 32, 64}` | On 2-tap delayed NLOS `[0.62, 0.25j, 0.80, 0.20]`: `lb=0` misses `+2` late; `lb in {4, 8, 16, 32}` hits `0` error; **`lb=64` fails (`-62` samples)** by hitting the $\text{GI}_2$ partial-overlap sidelobe. | **`16` (`N_CP`)** |
| **LTF Search Window** | `[+195, +205)` vs `[+100, +280)` vs `[0, max)` | Unbounded search locks onto a fake pre-packet LTF (`index 20`); `[+195, +205)` misses early STF triggers; `[+100, +280)` locks `25/25` across `4–20 dB`. | **`[stf+100, stf+280)`** |
| **Correlator `energy_eps`** | `{1e-18, 1e-12, 1e-6, 1e-2, 1.0}` | `1.0` suppresses nominal packets (`E1 ≈ 0.406`); `1e-18` passes `-140 dB` numerical noise; `1e-12` passes `-40 dB` packets while zeroing `1e-7` residual. | **`1e-12`** |
| **Integrated `cp_offset`** | `{0, 2, 4, 6, 8, 10, 12, 14, 16}` (54 Mbps NLOS, $D=8$) | With `+4` late LTF lock, `0` hits post-cursor ISI (`BER = 0.0502`), `14–16` hit pre-cursor ISI (`0.1674–0.3595`), and **`[4, 12]` sits on the zero-ISI floor (`<= 1e-4`)**. | **`16` default; `8–12` NLOS backoff** |
| **Equalizer & Viterbi Mode** | `{ZF, MMSE} x {Soft CSI, Hard}` + MRC Pilots | On `h=[1, -0.92]` @ 14 dB (`24 Mbps`): `ZF/MMSE + CSI Soft` hit `< 1e-4` BER vs `0.0716–0.0796` Hard; MRC pilot weights `|H_p|^2` cut faded-pilot phase RMSE `> 2x`. | **`ZF + |H|^2 Soft` (or `MMSE + Soft`) + MRC** |

![Figure 13: Decision-Variable Parameter Sweeps Across Coarse CFO, LTF First-Peak, NLOS CP Backoff, and Equalizer Modes](figures/fig13_decision_variable_sweeps.png)

*Figure 13 Explanation:* Top-left maps the U-shaped coarse CFO `offset` curve between pre-packet rising-edge noise (`offset=0`) and LTF $\text{GI}_2$ spillover (`offset=112`). Top-right confirms `first_peak_ratio = 0.40` captures `86.4%` exact first-path locks on $50\text{ ns}$ Rayleigh NLOS channels with `0.0%` early false triggers. Bottom-left verifies the two-sided `[4, 12]` ISI-free `cp_offset` plateau on 54 Mbps 64-QAM under late-locked NLOS multipath. Bottom-right demonstrates `~4 dB` gain for CSI-weighted soft Viterbi (`ZF`/`MMSE`) over hard-decision Viterbi under a deep spectral notch.

---

## 6. Phase III: Fixed-Point Implementation and Evaluation

The receiver synchronization and integration datapath is converted from IEEE-754 `float64` to configurable signed two's-complement `Qm.n` fixed-point arithmetic in [`src/ofdm/fixed_point.py`](../src/ofdm/fixed_point.py) (`receive_packet_fixed()` and mirrored `*_fixed()` primitives), verified in [`tests/test_fixed_point.py`](../tests/test_fixed_point.py) (`6/6` passed). Per CIE 478 Section 6, the algorithmic flow matches `src/ofdm/sync.py` and `src/ofdm/receiver.py` directly aside from explicit `Qm.n` register quantization, while the 64-point FFT inside `remove_cp_and_fft` and `estimate_channel_ltf` remains floating-point.

### 6.1 Numerical Formats, Guard Bits, Rounding & Overflow Strategy (`FixedPointConfig`)

The selected hardware operating point uses **`W = 10` bits** across all standard datapath registers (paired with 18-bit MAC accumulators containing 8 integer guard bits), while `FixedPointConfig.from_word_length(16)` provides the 16-bit high-precision benchmark:

| Register / Datapath Stage | Selected Default (`W = 10`) | 16-bit Benchmark | Selected Width | Representable Range (`W=10`) | LSB $\Delta$ (`W=10`) | Analytical Justification |
|---|---|---|---:|---|---:|---|
| **ADC / I/Q Samples & LTF Ref** (`sample_fmt`) | `Q2.8` | `Q2.14` | 10 bits | $[-2.0,\ +1.996094]$ | $3.91\times 10^{-3}$ | With AGC regulating $P_{\text{target}} = 0.0625$ ($\sigma = 0.25$), `[-2, +2)` gives `18.1 dB` headroom ($8\sigma$) against OFDM PAPR peaks while achieving `52.75 dB` SQNR (`Q2.8`) vs. `88.84 dB` (`Q2.14`). |
| **Correlator & MAC Accumulators** (`acc_fmt`) | `Q10.8` | `Q10.14` | 18 bits | $[-512.0,\ +511.996094]$ | $3.91\times 10^{-3}$ | Products of `Q2` inputs peak below `4`; summing up to $64$ taps (`LTF`, `avg_len=32`) adds $\log_2(64) = 6$ bits of word growth (`<= 256`), so `m=10` (8 guard bits) guarantees `0` MAC overflows. |
| **Normalized Sync Metrics** (`metric_fmt`) | `Q3.7` | `Q3.13` | 10 bits | $[-4.0,\ +3.992188]$ | $7.81\times 10^{-3}$ | `M(d)` lies in `[0, 1]`, while `dual_normalized` LTF score `M[d]+M[d+64]` reaches **`2.0`**—which would clip `Q2.n` (`max < 2.0`) but fits cleanly inside `Q3.7`. |
| **CFO & CPE Phase Angles** (`phase_fmt`) | `Q3.7` | `Q3.13` | 10 bits | $[-4.0,\ +3.992188]$ | $7.81\times 10^{-3}$ | `arg(...)` spans $(-\pi, +\pi] \approx \pm 3.1416\text{ rad}$; `Q2.n` clips any coarse CFO $> 397.9\text{ kHz}$ (verified at $+550\text{ kHz}$ in `test_fixed_point.py`), whereas `Q3.7` covers all angles with `0` clipping (`388.6 Hz` fine LSB). |
| **NCO Phase Acc. / LUT / Phasor** | `20-bit FCW` + `10-bit LUT` + `Q2.8` | `20-bit FCW` + `10-bit LUT` + `Q2.14` | 20 / 10 / 10 | $\phi \in [0, 2\pi)$; phasor $[-2, +2)$ | $19.07\text{ Hz}$ / $3.91\times 10^{-3}$ | `20-bit` FCW gives $20\text{ MHz} / 2^{20} = 19.07\text{ Hz}$ resolution; `1024`-entry LUT + `Q2.8` (holds exact $\pm 1.0$, avoiding `Q1.n` `+1.0` overflow) saturates cleanly at the `10-bit` datapath noise floor (`-67.6 dB` at `W=16`). |
| **Post-FFT Eq. & Channel $\widehat{H}[k]$** (`eq_fmt`) | `Q4.6` | `Q4.12` | 10 bits | $[-8.0,\ +7.984375]$ | $1.56\times 10^{-2}$ | Absorbs AGC-scaled `\|H[k]\| ≈ 2.22` plus multipath constructive peaks (`<= 6.5`) and `64-QAM` symbols without saturation. |
| **Soft Demapper LLRs** (`llr_fmt`) | `Q8.2` | `Q8.8` | 10 bits | $[-128.0,\ +127.75]$ | $0.25$ | With AGC scaling `\|H\|^2 ≈ 4.92`, outer `64-QAM` PAM-8 metrics reach `16 * 4.92 = 78.8` (up to `~110` in noise)—overflowing `Q6.n` (`[-32, +32)`), whereas `Q8.2` records `0` overflows. |

- **Rounding (`round` vs. `trunc`):** Convergent round-to-nearest (`np.rint`) achieves zero mean quantization error and tracks the theoretical $+6.02\text{ dB/bit}$ SQNR curve exactly (`28.66 -> 52.75 -> 76.81 -> 88.84 dB` for $n \in \{4, 8, 12, 14\}$), whereas two's-complement truncation (`trunc`) injects a $-\Delta / 2$ DC bias and loses $\approx 6\text{ dB}$ SQNR across all bit widths (`22.61 -> 46.81 -> 70.82 -> 82.91 dB`, `fig14` Panel A).
- **Overflow Handling (`saturate` vs. `wrap`):** Saturation clamps out-of-range values to `[min_val, max_val]` (preserving sign and strong LLR magnitude), whereas wrap-around inverts sign abruptly (e.g., `+2.25` wraps modulo `4.0` to `-1.75` in `Q2.6`). In a 10-bit receiver without AGC (`fig14` Panel D), `+15 dB` gain saturates cleanly (`100%` recovery) under `saturate` but collapses to `0%` under `wrap`, while **pre-ADC AGC (`agc_pre_adc=True`) eliminates all ADC overflows and restores `100%` 54 Mbps recovery from `-40 dB` to `+25 dB` even with 10-bit `wrap`!**

### 6.2 Synchronization, CFO, and End-to-End BER Parity vs. Floating-Point

1. **Synchronization Metrics & CFO Parity (`fig14` Panels B–C):**
   - Across word lengths $W \in \{6, 8, 10, 12, 14, 16\}$ (`test_fixed_point.py` & `fig14`), normalized STF metric MAE drops from `1.21e-1` (`W=6`) to `1.42e-2` (`W=10`), `5.23e-3` (`W=12`), and **`2.93e-4` (`W=16`)**; LTF MAE drops from `1.47e-1` (`W=6`) to `7.96e-3` (`W=10`), `7.58e-4` (`W=12`), and **`3.42e-5` (`W=16`)**.
   - Total blind CFO discrepancy vs. `float64` drops from `2,899.6 Hz` (`W=6`) to `208.9 Hz` (`W=8..10`), `14.6 Hz` (`W=12..14`), and **`63.2 Hz` (`W=16` with 10-bit NCO LUT)** (`< 0.03%` of `240 kHz`).
   - Across **all 7 CIE 478 §5.1 system-level tests (`T1`–`T7`)**, **both** `receive_packet_fixed` (**`W = 10` selected default** and `W = 16` benchmark) achieve **100% PSDU parity**, **0-sample `T1`/CP timing difference vs. float**, `0` overflows across all registers (`adc`, `acc`, `phase`, `llr`), total CFO discrepancy `<= 236 Hz` at `W=10` (`< 150 Hz` at `W=16`), and reproduce the `+660 kHz` wrap-around failure cleanly.
2. **Float vs. Fixed-Point BER vs. SNR (`fig15`, `20,480` bits/SNR, `d0=160`, `CFO=+240 kHz`):**

| Mode & Rate | Config | Low/Mid-Slope SNR | Waterfall Knee SNR | Zero-Error SNR (`< 1.46e-4` 95% UCB) | Implementation Loss vs. Float64 |
|---|---|---:|---:|---:|---|
| **12 Mbps QPSK $R=1/2$** | **Float64 Ref** | `3 dB: 1.109e-1` | `5 dB: 3.467e-3` | **`6 dB`** | Baseline (`0.0 dB`) |
| | **Fixed `W=16`** (`Q2.14`) | `3 dB: 1.111e-1` | `5 dB: 3.467e-3` | **`6 dB`** | `< 0.02 dB` (16-bit benchmark) |
| | **Fixed `W=10` *(Selected)*** (`Q2.8`) | `3 dB: 1.008e-1` | `5 dB: 3.467e-3` | **`6 dB`** | **`< 0.05 dB`** (Pareto knee) |
| | **Fixed `W=8`** (`Q2.6`) | `4 dB: 2.910e-2` | `6 dB: 6.836e-4` | **`8 dB`** | `~0.7 dB` quantization floor tail |
| | **Fixed `W=6`** (`Q2.4`) | `4 dB: 4.350e-1` | `10 dB: 5.000e-1` | *Never* | Fails (insufficient dynamic range/SQNR) |
| **54 Mbps 64-QAM $R=3/4$** | **Float64 Ref** | `16 dB: 9.136e-2` | `18 dB: 3.467e-3` | **`20 dB`** | Baseline (`0.0 dB`) |
| | **Fixed `W=16`** (`Q2.14`, round) | `16 dB: 9.067e-2` | `18 dB: 3.906e-3` | **`20 dB`** | `< 0.05 dB` (16-bit benchmark) |
| | **Fixed `W=12`** (`Q2.10`, round) | `16 dB: 8.896e-2` | `18 dB: 5.518e-3` | **`20 dB`** | `< 0.08 dB` |
| | **Fixed `W=10` *(Selected)*** (`Q2.8`, round) | `16 dB: 1.061e-1` | `18 dB: 4.004e-3` | **`20 dB`** | **`~0.1 dB`** (`37.5%` narrower than `W=16`) |
| | **Fixed `W=10`** (`Q2.8`, trunc) | `16 dB: 1.181e-1` | `18 dB: 5.225e-3` | **`20 dB`** | `~0.35 dB` (`trunc` bias penalty vs `round`) |
| | **Fixed `W=8`** (`Q2.6`, round) | `16 dB: 1.564e-1` | `18 dB: 1.553e-2` | **`> 22 dB`** (`22 dB: 1.953e-4`) | `~1.0–1.5 dB` (unusable error tail on 64-QAM) |

![Figure 14: Phase III Fixed-Point Quantization SQNR, Sync Metric Parity, NCO LUT Sweep, and Pre-ADC AGC Rescue](figures/fig14_fixed_point_quantization_and_sync.png)

*Figure 14 Explanation:* Top-left confirms the exact $+6.02\text{ dB/bit}$ SQNR law and $6\text{ dB}$ rounding advantage over truncation. Top-right shows STF/LTF metric MAE and CFO deviation shrinking monotonically toward `float64` across $W = 6 \dots 16$. Bottom-left verifies $B_{\text{lut}} = 10$ bits (`1024` entries) reaches the `W=12` quantization floor and keeps `W=16` NCO RMS error at `4.16e-4` (`-67.6 dB`). Bottom-right proves that without AGC a 10-bit ADC clips/wraps at `+15..+25 dB` and starves below `-20 dB`, whereas pre-ADC AGC yields `100%` recovery across the entire range even with wrap overflow.

![Figure 15: Phase III Floating-Point vs. Fixed-Point BER Comparison (12 Mbps QPSK & 54 Mbps 64-QAM)](figures/fig15_fixed_point_vs_float_ber.png)

*Figure 15 Explanation:* Left (`12 Mbps`): `W=10` (selected) and `W=16` track `Float64` indistinguishably into `< 1.46e-4` (95% UCB) at `6 dB`, `W=8` trails slightly (`6 dB: 6.84e-4`), and `W=6` collapses to `~0.50` BER. Right (`54 Mbps` 64-QAM): `W=10 (round)`, `W=12`, and `W=16` all converge to zero observed errors at `20 dB` within `~0.1 dB` of `Float64` (`W=10` achieves `4.00e-3` vs `Float64` `3.47e-3` at `18 dB`), `W=10` truncation lags `W=10` rounding by `~0.2–0.3 dB`, and `W=8` incurs `> 1 dB` implementation loss with residual bit errors (`1.95e-4`) persisting at `22 dB`. Consequently, **`W = 10` (`Q2.8` datapath, `Q10.8` MACs, `Q3.7` phase/metric, `Q4.6` eq, `Q8.2` LLR)** sits cleanly at the Pareto hardware knee—delivering `~0.1 dB` 64-QAM fidelity and `100%` §5.1 test parity while saving **`37.5%` register/bus width** and **`~61%` multiplier area** ($10^2$ vs. $16^2$) relative to `W = 16`.

---

## 7. Engineering Decision Matrix

*The matrix below records every major design decision across Phases I–III and the Bonus AGC. For each decision it lists the alternatives considered, the evaluation criteria with their relative importance (High / Medium / Low), the selected option, and the quantitative evidence (unit tests and figures) supporting the choice.*

| Design Decision / Subsystem | Alternatives Considered | Key Criteria (Relative Importance) | Selected Option | Quantitative Trade-Off & Justification |
|---|---|---|---|---|
| **Multipath Channel Model** | (1) Deterministic fixed FIR taps only; (2) Random Rayleigh exp-PDP taps only; (3) Fractional-delay sinc FIR; (4) Generic FIR + Phase 2 Rayleigh helper | Unit-test exactness (High), statistical realism for BER (High), complexity (Medium) | Generic `apply_multipath(signal, channel_taps)` (`mode="full"`) + `generate_rayleigh_taps()` (`normalize_energy=False` default) | Enables exact known $H[k]$ in Phase I tests and true Rayleigh indoor delay-spread statistics in Phase II without duplicating FIR code; `mode="full"` preserves echo tails. |
| **Timing Offset Model** | (1) Circular shift (`np.roll`); (2) Integer-sample zero padding; (3) Fractional-delay resampling | Physical realism (High), exact sample ground truth (High), complexity (Low) | Integer-sample zero padding with AWGN applied *after* padding | Avoids wrap-around artifacts of `np.roll`, gives exact `true_start = leading_zeros` for Task 1/3 testing, and ensures idle regions carry thermal noise. |
| **AWGN SNR Reference & RNG** | (1) Whole-buffer average power + global RNG; (2) Active-packet `signal_power` (`SNR_TD`) + local `default_rng` | SNR accuracy under padding (High), test reproducibility (High), clarity (Medium) | Active-packet `SNR_TD` via optional `signal_power` + `np.random.default_rng(rng)` | Prevents zero padding from diluting `P_sig` and distorting SNR; enables noise-only Task 1 tests and deterministic runs; converts cleanly to active-subcarrier SNR (+0.90 dB) and $E_b/N_0$. |
| **Channel Cascade Order** | (1) AWGN before timing offset; (2) `Multipath → Gain → Timing → CFO → AWGN` | Physical fidelity (High), false-alarm test validity (High) | `Multipath → Gain → Timing → CFO → AWGN` | Matches real RF reception where LO mismatch (CFO) and thermal noise (AWGN) occur inside the receiver across both idle and active samples. |
| **Amplitude Scaling / Path Loss** | (1) Assume fixed unit-amplitude packet; (2) Explicit `apply_gain(signal, gain)` before timing offset | AGC bonus readiness (High), Phase III dynamic-range testing (High), complexity (Low) | `apply_gain(signal, gain)` + measure `signal_power` *after* gain and *before* padding | Supports arbitrary received amplitudes for AGC convergence and fixed-point overflow/underflow tests while keeping `apply_awgn` SNR accurate. |
| **Initial Carrier Phase** | (1) Fix initial phase $\phi_0 = 0$; (2) Optional `phase_rad=0.0` in `apply_cfo` | Realism (Medium), backward compatibility (High), complexity (Low) | Optional `phase_rad=0.0` default | Preserves zero-phase default for existing tests while allowing explicit validation of phase-insensitive sync and channel estimation. |
| **STF Integration Window ($L$)** | $L \in \{16, 32, 48, 64\}$ | False-alarm suppression (High), plateau length / timing margin (High), low-SNR $P_D$ (High) | **$L = 32$** | Cuts theoretical single-sample $P_{FA}$ at $\gamma=0.40$ from $4.70\times 10^{-4}$ ($L=16$) to $1.33\times 10^{-7}$, retains a 113-sample plateau (vs. 81 at $L=64$), and holds $P_D = 84.5\%$ at $2\text{ dB}$ SNR (`fig4a`). |
| **STF Detection Threshold ($\gamma$)** | $\gamma \in [0.20, 0.80]$ | False-alarm immunity (High), low-SNR detection probability $P_D$ (High) | **$\gamma = 0.40$** | Avoids the high noise vulnerability of $\gamma \le 0.20$ ($P_{FA}=8.25\%$ at $K=1$) while preserving $84.5\%$ valid $P_D$ at $2\text{ dB}$ and $99.5\%$ at $4\text{ dB}$ (vs. $21.5\%$ at $2\text{ dB}$ for $\gamma=0.50$) (`fig4b`). |
| **STF Plateau Persistence ($K$)** | $K \in \{1, 4, 8, 16, 32, 48, 64, 96\}$ | Residual spike rejection (High), remaining STF budget for CFO (High) | **$K = 16$** | Equal to 1 STF period; crushes residual noise spikes by $>2\text{ decades}$ under stress thresholds while leaving $113.2$ STF samples before LTF for coarse CFO estimation (`fig4c`). |
| **Coarse CFO Estimation & $P(d)$ Averaging** | Single-point `avg_len=1`, or `avg_len` $\in \{16, 48, 64, 80, 96\}$, or separate correlator | Hardware multiplier cost (High), CFO RMSE (High), late-trigger margin vs. LTF (High) | **Direct $P(d)$ reuse (`offset=32`, `avg_len=32`)** | Reuses Task 1 `P(d)` with zero extra complex multipliers; skips rising-edge noise (`offset=32`); cuts 10 dB RMSE from $8.03\text{ kHz}$ (`avg_len=1`) to $5.40\text{ kHz}$ while preserving a 49-sample late-trigger margin against LTF spillover (`fig5a`). |
| **Time-Domain CFO Compensation** | Frequency-domain bin shifting only | Pre-FFT ICI cancellation (High), Phase III NCO readiness (Medium), accuracy (High) | **Complex NCO phasor `exp(-j*(2*pi*df*n/fs + phi0))`** | Cancels inter-carrier interference (ICI) across all subcarriers prior to LTF cross-correlation and FFT; achieves $< 10^{-6}\text{ Hz}$ residual in noiseless tests and supports `initial_phase` handoff for Phase III fixed-point NCO (`fig5`). |
| **LTF Correlation Normalization** | Raw matched filter $\|C[d]\|+\|C[d+64]\|$ (`dual_raw`) vs. Energy-normalized $M_{\text{LTF}}[d]+M_{\text{LTF}}[d+64]$ (`dual_normalized`) | Interference/gain invariance (High), AWGN accuracy (High), complexity (Low) | **`dual_normalized`** ($M_{\text{LTF}}(d) = |C(d)|^2 / (E(d) E_{\text{ref}})$) | `dual_raw` locked falsely onto a $5\times$ pre-packet burst (`-341` sample error), whereas `dual_normalized` stayed at `0` error and kept $M_{\text{LTF}}[T_1] = 1.000000$ across $0.01\times\text{–}100\times$ scaling (`fig6`). |
| **LTF Peak Identification (`T1` vs. `T2`)** | Single-symbol peak (`single_normalized`) vs. Dual-symbol joint score (`dual_normalized`) | Exact `T1` vs. `T2` disambiguation (High), compliance with §4.3 (High) | **`dual_normalized`** ($M_{\text{LTF}}[d] + M_{\text{LTF}}[d+64]$) | `single_normalized` confused $T_2$ for $T_1$ ($+64$ error) in $47.0\%\text{–}50.5\%$ of $5\text{–}20\text{ dB}$ AWGN trials (`fig6`), while `dual_normalized` achieved $100.0\%$ exact $T_1$ lock. |
| **LTF Timing Search Window** | Full-buffer search `[0, max)` vs. Task-1-guided bounded search `[max(0, start_idx+100), start_idx+280)` | Phase I standalone flexibility (High), Phase II false-peak immunity & speed (High) | Full-buffer default for Phase I; **bounded `[+100, +280)`** for Phase II | Across 200 Task 1 $\rightarrow$ 2 $\rightarrow$ 3 trials at $5\text{–}10\text{ dB}$ ($+250\text{ kHz}$ CFO), `T1 - start_idx` stayed inside `[173, 214]`, well inside `[100, 280)` ($100\%$ detection over 180 candidates). |
| **LTF Multipath Peak Rule** | Global maximum `argmax` vs. `first_peak` (`ratio=0.4, lookback=16`) | Exact first-path lock in Rayleigh NLOS (High), zero early false triggers (High) | **`first_peak` (`ratio=0.4, lookback=16`)** | Matches `argmax` on LOS (`100.0%`), lifts NLOS `[0.55, 0.80, 0.25]` from `0.0%` to `99.5%`, and improves 500-draw $50\text{ ns}$ Rayleigh exact $T_1$ rate from `67.0%` to `83.8%` (`MAE` `0.43 -> 0.18`, `0.0%` early triggers); `lookback=16` avoids the `-64` $\text{GI}_2$ sidelobe (`fig6`). |
| **Fine CFO Estimator Window** | Start at `GI2` (`d0 + 160`) vs. start at **`T1`** (`d0 + 192`, `N_LTF = 64`) | Multipath echo isolation (High), frequency RMSE (High) | **Start at `T1` (`estimate_fine_cfo`)** | Starting in `GI2` stalls at a `1.39 kHz` noiseless multipath floor (`1.49 kHz` at $20\text{ dB}$), while starting at `T1` stays unbiased ($4.55\times 10^{-13}\text{ Hz}$ noiseless) and reaches `2.06 kHz` at $10\text{ dB}$ and `0.64 kHz` at $20\text{ dB}$, cutting 15-symbol phase drift by $> 2.5\times$ (`fig7`). |
| **CP Symbol Timing Averaging & Metric** | Single-symbol `num_symbols=1` vs. multi-symbol `num_symbols >= 6`; raw `magnitude` (`\|P_CP\|`) vs. `normalized` (`M_CP`) | Timing accuracy at low SNR (High), interference & gain immunity (High), packet priming (`T2` search bound) | **`normalized` `M_CP` with multi-symbol averaging (`>= 6`), bounded post-`T2`** | Energy normalization eliminates `-64`-sample false locks under $25\times$ pre-symbol bursts and cuts $10\text{ dB}$ 2-symbol RMSE from `1.73` to `0.00` samples; 6-symbol averaging lowers $5\text{ dB}$ RMSE from `0.75` to `0.07` samples (`fig8`). Post-`T2` search avoids `16`-periodic STF false matches. |
| **Valid FFT Window Placement (`[D, N_CP]`)** | Early (`offset < D`), inside `[D, N_CP]`, vs. past CP (`offset > N_CP`) | Zero-ISI circular convolution (High), next-symbol spill avoidance (High) | **Place 64-pt FFT strictly inside `[D, N_CP]`** | For channel lag $D=4 \le 16$, every offset in $[4, 16]$ achieves $\le 10^{-4}\%$ EVM, whereas `offset = 0 < D` incurs `10.61%` ISI EVM and `+2` late (`offset = 18`) hits next-symbol energy (`31.04%` EVM); standard `offset = 16` requires zero phase compensation with Task 6 (`fig8`). |
| **LTF Channel & Noise Estimation** | (1) Single-symbol LTF (`T1` only); (2) Two-symbol averaged `T1, T2` + `Y1-Y2` noise variance; (3) Frequency-domain smoothing across neighbors | Estimation MSE (High), MMSE noise-var availability (High), computational cost (Low) | **2-symbol LTF averaging + `0.5 * mean(\|Y1 - Y2\|^2)`** | Halves channel estimation variance (`ratio = 0.497`, exact $3.0\text{ dB}$ gain vs. 1-symbol at $10\text{ dB}$) without smoothing out sharp frequency-selective notches, and provides unbiased $\widehat{\sigma}_n^2$ (`fig8_channel_est_and_equalization`). |
| **Frequency-Domain Equalization** | (1) Zero-Forcing (`Y / H_hat`); (2) Regularized MMSE (`H_hat^* / (\|H_hat\|^2 + sigma_n^2/sigma_s^2) * Y`) | Equalized symbol MSE (High), spectral-null noise immunity (High), decoder compatibility (High) | **MMSE for hard/constellation MSE; ZF + CSI `\|H\|^2` for soft Viterbi** | MMSE cuts deep-null symbol MSE from `1.2975` to `0.2318` at $10\text{ dB}$ and `2.8058` to `0.1268` at $15\text{ dB}$ (`fig8_channel_est_and_equalization`), while ZF scaled by `\|H\|^2` yields exact unweighted ML bit LLRs for QAM Viterbi decoding (`fig9_decoder_viterbi_verification`). |
| **Residual Phase Tracking** | (1) Open-loop after LTF fine CFO; (2) Unweighted 4-pilot CPE tracking; (3) MRC-weighted (`\|H\|^2`) 4-pilot tracking | Residual CFO robustness (High), faded-pilot immunity (Medium), complexity (Low) | **4-pilot CPE tracking with optional MRC `\|H\|^2` weights** | Cuts 16-QAM MSE from `0.2571` to `0.1628` under $1200\text{ Hz}$ residual CFO (`fig8_channel_est_and_equalization`) and cuts phase RMSE $>2\times$ when one pilot experiences a deep fade. |
| **Demapping & Viterbi Metric** | (1) Hard-decision Hamming; (2) Unweighted ZF soft LLR; (3) CSI-weighted (`\|H\|^2`) soft Max-Log LLR | Multipath & AWGN BER (High), complexity (Medium) | **Soft Max-Log LLR + CSI `\|H[k]\|^2` weighting** | Delivers $\approx 2\text{ dB}$ AWGN gain across BPSK/QPSK/64-QAM and $>4\text{ dB}$ deep-null gain over hard Viterbi while eliminating unweighted ZF's `0.0419` error floor (`fig9_decoder_viterbi_verification`). |
| **`DATA` Viterbi Traceback** | (1) Always terminate at state `0` (`terminated=True`); (2) Terminate `SIGNAL` at state `0`, `DATA` at `argmax(path_metrics)` (`terminated=False`) | End-of-packet bit accuracy (High), standard compliance (High) | **`terminated=True` for `SIGNAL`; `terminated=False` for `DATA`** | `SIGNAL` ends on 6 zero tail bits, whereas `DATA` appends scrambled `PAD` bits after the 6 tail bits—leaving the encoder in a non-zero final state. |
| **Scrambler Seed Recovery** | (1) Hardcoded `0b1011101` seed; (2) Blind 7-step backward LFSR recovery from first 7 zero-`SERVICE` bits | Interoperability with arbitrary TX seeds (High), complexity (Low) | **Blind 7-step backward LFSR recovery (`seed == 0` fallback)** | Recovers all 127 valid IEEE 802.11a scrambler seeds (`1..127`) automatically with zero side-channel knowledge and guards against all-zero corruption. |
| **Integrated FFT/LTF Backoff Alignment (`cp_offset`)** | (1) Hardcode `cp_offset = 16` only; (2) Configurable `cp_offset` $\in [0, 16]$ applied identically to LTF $\text{GI}_2$ and OFDM CP | Multipath timing-slip robustness (High), phase-ramp cancellation (High), simplicity (High) | **Configurable `cp_offset` (`16` default) with matched `early_shift = 16 - cp_offset` on LTF** | Keeps zero-phase default at `cp_offset = 16` while letting `cp_offset < 16` absorb small early/late timing slips automatically inside $\widehat{H}[k]$ without an explicit phase-slope corrector (`test_receiver_options_and_ber_upper_bound`). |
| **`SIGNAL` Header Failure Policy & BER Accounting** | (1) Decode `DATA` with guessed defaults; (2) Abort cleanly (`signal_valid = False`) and count missed/invalid packets as `50%` bit errors in end-to-end BER | Receiver robustness (High), unbiased low-SNR BER reporting (High) | **Fail-fast abort on invalid `SIGNAL` + `50%` bit-error accounting in §5.2 BER** | Prevents decoding random noise when `RATE`/`LENGTH` are corrupted and avoids artificially optimistic low-SNR BER from silently dropping failed packets (`fig11_phase2_ber_vs_snr`). |
| **Zero-Error BER Confidence Reporting** | (1) Report `BER = 0` or omit point from log plot; (2) Report exact one-sided 95% binomial upper bound `1 - 0.05^(1/N)` | Statistical rigor (High), compliance with CIE 478 §5.2 (High) | **Exact 95% binomial UCB (`ber_upper_bound(N, 0.95)`) plotted as open `▼`** | Quantifies statistical certainty rigorously (`< 5.99e-5` at `50,000` bits; `< 3.74e-5` at `80,000` bits) instead of making unsupported zero-BER claims (`fig11_phase2_ber_vs_snr`). |
| **AGC Power Estimation & Loop Law** *(Bonus §10)* | (1) Sliding window + linear power-error loop; (2) Causal EMA (`alpha=0.125`) + log-domain dB loop (`mu=0.25`, `min_power=1e-16` squelch) | Convergence speed & scale invariance (High), silence stability (High), hardware cost (Medium) | **Causal EMA (`alpha=0.125`) + log-domain loop (`mu=0.25`) + squelch** | Linear loop stalls at `-40 dB` and slams `min_gain` at `+30 dB`; log loop settles within `±0.05 dB` across `-60..+40 dB` in `< 25` samples and rescues `-120 dB` (`80%` PSR) where raw detector fails (`fig12`). |
| **AGC Target Power & Gain-Freeze Timing** *(Bonus §10)* | (1) Target `0.5` (`-3 dBFS`) & free-running AGC; (2) Target `0.0625` (`-12 dBFS`) + causal STF-confirmation freeze (`confirm_idx`) | OFDM PAPR clipping headroom (High), LTF/QAM amplitude stability (High) | **`target_power = 0.0625` + freeze at STF `confirm_idx`** | `-12 dBFS` leaves `12 dB` crest-factor headroom for 64-QAM/OFDM peaks (`0` ADC overflows); freezing on STF confirmation eliminates `5.3–6.9 dB` p-p DATA gain ripple across LTF and QAM symbols (`fig12`). |
| **Coarse CFO Start `offset` & LTF `first_peak` Bounds** | `offset` $\in [0, 112]$; `first_peak_ratio` $\in [0.15, 1.0]$; `lookback` $\in [0, 64]$; `energy_eps` $\in [10^{-18}, 1]$ | Noise/$\text{GI}_2$ margin (High), NLOS $T_1$ rate vs early triggers (High) | **`offset=32`, `ratio=0.40`, `lookback=16`, `energy_eps=1e-12`** | Avoids rising-edge (`10.3 kHz`) and $\text{GI}_2$ spillover (`18.4 kHz`), holds `86.4%` NLOS $T_1$ lock with `0.0%` early triggers, avoids `-62` sample $\text{GI}_2$ false locks seen at `lb=64`, and blocks `1e-7` numerical noise (`fig13`). |
| **Fixed-Point Datapath & MAC Word Lengths** *(Phase III)* | Uniform `W` $\in \{6, 8, 10, 12, 16\}$ with `Q2.(W-2)` samples & `Q10.(W-2)` MAC accumulators | Float-vs-fixed BER loss (High), hardware area / bus width (High), zero MAC/phase/LLR overflow (High) | **`W=10` (`Q2.8` samples, `Q10.8` 18-bit MACs, `Q3.7` metric/phase, `Q4.6` eq, `Q8.2` LLR)** | Pareto-optimal knee: `W=6` fails (`0.50` BER); `W=8` loses `~1.0–1.5 dB` on 64-QAM; **`W=10`** achieves `< 0.05 dB` (12 Mbps) and `~0.1 dB` (54 Mbps 64-QAM) loss with `100%` §5.1 parity & `0` overflows while cutting bus width `37.5%` and multiplier area `~61%` vs. `W=16` (`fig14`, `fig15`). |
| **Fixed-Point NCO & Arithmetic Policy** *(Phase III)* | `trunc` vs `round`; `wrap` vs `saturate`; LUT width `4..14` bits | SQNR / BER bias (High), overflow safety (High), ROM size (Medium) | **`round` + `saturate` + 20-bit FCW + 10-bit LUT (`Q2.8`)** | `round` yields `+6 dB` SQNR over `trunc` (`0.2–0.3 dB` BER gain at 10-bit 64-QAM); `saturate` prevents `+2.25 -> -1.75` sign flips; `10-bit` LUT (`1024` entries) saturates the `10-bit` NCO error floor (`fig14`, `fig15`). |

---

## 8. Optional Bonus Task: Automatic Gain Control (`src/ofdm/agc.py`)

To satisfy CIE 478 Section 10 (+2 bonus marks), a causal Automatic Gain Control front-end was implemented in [`src/ofdm/agc.py`](../src/ofdm/agc.py) (`update_agc_step()`, `run_agc()`, `AgcResult`) and integrated as **Stage 0** ahead of STF detection in [`src/ofdm/receiver.py`](../src/ofdm/receiver.py) (`enable_agc=True` default) and [`src/ofdm/fixed_point.py`](../src/ofdm/fixed_point.py), verified across 5 independent/integrated tests in [`tests/test_agc.py`](../tests/test_agc.py) (`5/5` passed).

- **Signal Power Estimation & Gain Adjustment Law:**
  $$P_{\text{in}}[n] = (1 - \alpha)\,P_{\text{in}}[n - 1] + \alpha\,|r[n]|^2 \quad (\alpha = 0.125), \qquad \widehat{P}_{\text{out}}[n] = g[n]^2\,P_{\text{in}}[n]$$
  $$\ln g[n+1] = \ln g[n] + \frac{\mu}{2}\,\ln\!\left(\frac{P_{\text{target}}}{\widehat{P}_{\text{out}}[n]}\right) \quad (\mu = 0.25,\ P_{\text{target}} = 0.0625 = -12\text{ dBFS})$$
  - *Squelch / Zero-Input Safety (`min_power = 1e-16`):* When $|r[n]|^2 < 10^{-16}$, gain and EMA state freeze completely, preventing infinite gain windup on digital silence while waking immediately (`new_p_in = |r[n]|^2`) on packet arrival.
  - *Causal STF-Confirmation Gain Freeze:* Upon STF plateau confirmation at `confirm_idx = stf_start + L + N + K - 1`, Stage 0 locks `g[n] = g[confirm_idx]` for all remaining samples (`LTF`, `SIGNAL`, `DATA`), guaranteeing identical linear channel gain across $\widehat{H}[k]$ estimation and 64-QAM constellations.
- **Verification Summary (`fig12_agc_verification.png`):**
  1. **Scale-Invariant Convergence (`-60..+40 dB`):** Output power settles within **`±0.046 dB`** of `-12 dBFS` before LTF across the entire 100 dB input sweep (`fig12` Panel A).
  2. **Multi-Step Log vs. Linear Loop (`-25 -> +20 -> -15 dB`):** The log loop tracks all 45 dB upward and 35 dB downward steps smoothly (`< 25` samples), whereas the linear loop stalls at `-40 dB` and slams to `min_gain = 1e-3` on `+30 dB` (`fig12` Panel B).
  3. **160 dB Integrated Rescue & Non-Disruption (`54 Mbps` 64-QAM, 4-tap multipath, `+240 kHz` CFO, `22 dB` AWGN):** Achieves `100%` PSDU recovery from `-100 dB` to `+40 dB`, rescues **`80%`** of packets at **`-120 dB`** where `enable_agc=False` drops to **`0%`** below `energy_eps = 1e-12` (`fig12` Panel D), and yields `0` false alarms across `200` noise-only frames.

![Figure 12: (Bonus) AGC Scale-Invariant Regulation, Log vs. Linear Step Response, mu Trade-Off, and 160 dB Receiver Integration](figures/fig12_agc_verification.png)

*Figure 12 Explanation:* Top-left shows identical `< 20`-sample settling across 100 dB of input scaling (`±0.046 dB` LTF error). Top-right contrasts smooth log-domain step tracking against linear-loop collapse/stalling. Bottom-left plots the $\mu$ convergence-vs-ripple trade-off justifying $\mu = 0.25$ paired with STF-confirmation gain freezing. Bottom-right proves non-disruption across `-100..+40 dB` and rescue of `-120 dB` packets below `energy_eps`.

---

## 9. Conclusions

1. **Complete, independently verified receiver:** All nine processing stages required by CIE 478 Section 3 were implemented as separate modules, each verified against known ground truth (IEEE 802.11a Annex G tables, known delays, known CFOs, known channels) before integration. The full suite of **83 automated tests passes**.
2. **System-level robustness:** The integrated blind receiver achieves sample-exact `T1`/CP timing and **100% exact PSDU recovery** in all seven Section 5.1 scenarios, holds 100% recovery up to `+620 kHz` CFO (99.2% of the theoretical `±625 kHz` limit), and the synchronization front-end costs `< 0.3 dB` relative to a genie-aided ideal-sync reference.
3. **Statistically honest BER reporting:** BER curves use `50,000–80,000` bits per SNR point, count dropped/invalid packets as 50% bit errors, and replace every zero-error point with an exact one-sided 95% binomial upper confidence bound.
4. **Fixed-point design:** A `W = 10` datapath (`Q2.8` samples, `Q10.8` 18-bit accumulators, `Q3.7` metric/phase, `Q4.6` equalizer, `Q8.2` LLRs, `20-bit FCW + 10-bit LUT` NCO, round-to-nearest with saturation) matches floating-point performance within `< 0.05 dB` (12 Mbit/s) and `~0.1 dB` (54 Mbit/s 64-QAM) with zero overflows, while using 37.5% narrower buses than a 16-bit design.
5. **Bonus AGC:** A causal log-domain AGC regulates power within `±0.05 dB` across a 100 dB input range in fewer than 25 samples, does not disrupt synchronization, and rescues packets that are otherwise undetectable.
6. **Main limitations:** the hard `±625 kHz` coarse-CFO ambiguity, detection loss below about 3 dB SNR, channels whose delay spread exceeds the 16-sample CP, and reduced first-path timing accuracy on NLOS channels whose first tap is very weak.

---

## Appendix A: Source Code, Tests, and Reproduction

| Deliverable (CIE 478 Section 8) | Location in Submission |
|---|---|
| Floating-point receiver source code | `src/ofdm/` — `constants.py`, `preamble.py`, `channel.py`, `coding.py`, `tx.py`, `sync.py`, `equalizer.py`, `decoder.py`, `receiver.py` |
| Independent algorithm tests (Phase I) | `tests/test_preamble.py`, `test_channel.py`, `test_coding.py`, `test_tx.py`, `test_sync.py`, `test_equalizer.py`, `test_decoder.py`, `test_decision_sweeps.py` |
| Integrated receiver tests (Phase II) | `tests/test_receiver.py` (7 system-level scenarios, boundary sweep, BER confidence bound) |
| Fixed-point implementation (Phase III) | `src/ofdm/fixed_point.py` and `tests/test_fixed_point.py` |
| Bonus AGC | `src/ofdm/agc.py` and `tests/test_agc.py` |
| Engineering decision matrix | Section 7 of this report |
| Figures and their generator | `docs/figures/` (Figures 1–15) and `scripts/generate_figures.py` |

**Reproduction (Python 3.12):** `pip install -r requirements.txt`, then `pytest -v` runs all 83 tests (about 7 s), and `python scripts/generate_figures.py` regenerates every figure (`--only fig15` regenerates a single figure).
