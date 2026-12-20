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

*(To be populated continuously as we evaluate and justify alternatives for STF window $L$/threshold, CFO/NCO design, LTF timing metric, CP windowing, ZF vs. MMSE equalization, and fixed-point bit allocations.)*
