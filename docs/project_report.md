# CIE 478 Technical Report (Draft): Synchronized IEEE 802.11a OFDM Receiver

**Course:** CIE 478 – Advanced Wireless Communication Systems (Fall 2026)  
**Project:** Synchronized OFDM Receiver Design — Algorithms, Verification, and Fixed-Point Implementation  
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

*(To be populated as receiver pipeline modules are integrated: STF Packet Detection $\rightarrow$ Coarse CFO Estimation/Compensation $\rightarrow$ LTF Packet Timing $\rightarrow$ Fine CFO Estimation/Compensation $\rightarrow$ CP Symbol Timing $\rightarrow$ CP Removal & FFT $\rightarrow$ LTF Channel Estimation $\rightarrow$ Frequency-Domain Equalization $\rightarrow$ Subcarrier Demapping & Viterbi Decoding.)*

---

## 4. Phase I: Independent Algorithm Development and Unit Testing

*(Each module below will document: Inputs/Outputs, Algorithm Equations, Controlled Test Conditions, Expected vs. Actual Results, Plots/Metrics, and Observed Limitations.)*

- **4.1 Task 1:** STF-Based Packet Detection
- **4.2 Task 2:** Coarse CFO Estimation and Compensation
- **4.3 Task 3:** LTF-Based Packet Timing Acquisition
- **4.4 Task 4:** Fine CFO Estimation and Compensation Using the LTF
- **4.5 Task 5:** CP-Based OFDM Symbol Timing and Delay-Spread Analysis
- **4.6 Task 6:** Channel Estimation and Frequency-Domain Equalization
- **4.7 Task 7:** Subcarrier Demapping and Viterbi Data Recovery

---

## 5. Phase II: Receiver Integration and System-Level Evaluation

*(To be populated with the 7 required system-level impairment test tables and BER vs. SNR curves including 95% statistical upper confidence bounds at zero-error SNR points.)*

---

## 6. Phase III: Fixed-Point Implementation and Evaluation

*(To be populated with `Qm.n` word-length specifications, rounding/overflow strategies, quantization error analysis, NCO evaluation, and fixed- vs. floating-point BER comparison.)*

---

## 7. Engineering Decision Matrix

*(Populated continuously as design decisions are evaluated across Phases I–III. Receiver synchronization, equalization, and fixed-point entries will be added in Milestones 2–7.)*

| Design Decision | Alternatives Considered | Key Criteria (Relative Importance) | Selected Option | Justification |
|---|---|---|---|---|
| **Multipath Channel Model** | (1) Deterministic fixed FIR taps only; (2) Random Rayleigh exp-PDP taps only; (3) Fractional-delay sinc FIR; (4) Generic FIR + Phase 2 Rayleigh helper | Unit-test exactness (High), statistical realism for BER (High), complexity (Medium) | Generic `apply_multipath(signal, channel_taps)` (`mode="full"`) + `generate_rayleigh_taps()` (`normalize_energy=False` default) | Enables exact known $H[k]$ in Phase I tests and true Rayleigh indoor delay-spread statistics in Phase II without duplicating FIR code; `mode="full"` preserves echo tails. |
| **Timing Offset Model** | (1) Circular shift (`np.roll`); (2) Integer-sample zero padding; (3) Fractional-delay resampling | Physical realism (High), exact sample ground truth (High), complexity (Low) | Integer-sample zero padding with AWGN applied *after* padding | Avoids wrap-around artifacts of `np.roll`, gives exact `true_start = leading_zeros` for Task 1/3 testing, and ensures idle regions carry thermal noise. |
| **AWGN SNR Reference & RNG** | (1) Whole-buffer average power + global RNG; (2) Active-packet `signal_power` (`SNR_TD`) + local `default_rng` | SNR accuracy under padding (High), test reproducibility (High), clarity (Medium) | Active-packet `SNR_TD` via optional `signal_power` + `np.random.default_rng(rng)` | Prevents zero padding from diluting `P_sig` and distorting SNR; enables noise-only Task 1 tests and deterministic runs; converts cleanly to active-subcarrier SNR (+0.90 dB) and $E_b/N_0$. |
| **Channel Cascade Order** | (1) AWGN before timing offset; (2) `Multipath → Gain → Timing → CFO → AWGN` | Physical fidelity (High), false-alarm test validity (High) | `Multipath → Gain → Timing → CFO → AWGN` | Matches real RF reception where LO mismatch (CFO) and thermal noise (AWGN) occur inside the receiver across both idle and active samples. |
| **Amplitude Scaling / Path Loss** | (1) Assume fixed unit-amplitude packet; (2) Explicit `apply_gain(signal, gain)` before timing offset | AGC bonus readiness (High), Phase III dynamic-range testing (High), complexity (Low) | `apply_gain(signal, gain)` + measure `signal_power` *after* gain and *before* padding | Supports arbitrary received amplitudes for AGC convergence and fixed-point overflow/underflow tests while keeping `apply_awgn` SNR accurate. |
| **Initial Carrier Phase** | (1) Fix initial phase $\phi_0 = 0$; (2) Optional `phase_rad=0.0` in `apply_cfo` | Realism (Medium), backward compatibility (High), complexity (Low) | Optional `phase_rad=0.0` default | Preserves zero-phase default for existing tests while allowing explicit validation of phase-insensitive sync and channel estimation. |
