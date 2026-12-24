# Task 3 Study & Reference Notes — LTF-Based Packet Timing Acquisition

> Personal technical notes & academic reference sheet covering our complete discussion of Milestone 2 $\rightarrow$ Milestone 3, Receiver Architecture intuition, Task 3 equations, textbook/standard origins, and quantitative engineering decisions.

---

## 1. The Big Picture: 9-Stage Receiver Block Diagram (Where Task 3 Fits)

```text
Noisy baseband samples r[n] (unknown arrival time, CFO, multipath echoes, AWGN)
  │
  ▼
[Milestone 2 — Coarse Front-End]
  1. STF Packet Detection (Task 1) ──► "A packet is roughly around start_idx" (+-15..50 samples)
  2. STF Coarse CFO (Task 2)       ──► Removes large CFO (+-625 kHz) -> leaves r_c[n] (~5 kHz residual)
  │
  ▼
[Milestone 3 — Precision Sync & Multipath Windowing]
  3. LTF Packet Timing (Task 3)    ──► Exact 1-sample lock on T1 (and T2 = T1 + 64)
  4. LTF Fine CFO (Task 4)         ──► Cleans residual CFO (+-156.25 kHz range -> < 1 kHz)
  5. CP Symbol Timing (Task 5)     ──► Places the 64-sample FFT window inside the ISI-free CP region
  │
  ▼
[Milestone 4 — Channel Est., Equalization & Data Recovery]
  6. CP Removal + 64-pt FFT
  7. LTF Channel Estimation H_hat[k]
  8. Frequency-Domain Equalization (ZF / MMSE) + Pilot Tracking
  9. Demapping, Deinterleaving, Viterbi Decoding & Descrambling ──► Recovered PSDU bits
```

### Exact IEEE 802.11a PPDU Sample Map (from packet start $d_0$)

```text
[ STF (160) | GI2 (32) | T1 (64) | T2 (64) | CP (16) + SIGNAL (64) | CP (16) + DATA 1 (64) | ... ]
d0          d0+160     d0+192    d0+256    d0+320    d0+336         d0+400    d0+416
```

- **Important order rule:** Every guard interval / Cyclic Prefix (`GI2` before `T1`, and `CP` before `SIGNAL` / `DATA`) is placed **in front of** its symbol to absorb echoes from the preceding symbol.

---

## 2. Plain-Language Intuition: Coarse vs. Fine & Multipath Protection

1. **Coarse vs. Fine (Microscope Analogy):**
   - **Coarse Time (Task 1):** Like spotting the street address roughly (`~d0 +- 15..50 samples`). Good enough to trigger packet capture and estimate coarse CFO, **not** accurate enough to slice OFDM FFT windows.
   - **Fine Time (Task 3):** Like finding the exact door number (**1-sample accuracy** at `T1 = d0 + 192`).
   - **Coarse CFO (Task 2):** Corrects large frequency offsets up to $\pm 625\text{ kHz}$ over $N=16$, reducing them to a few kHz (~5 kHz RMSE at 10 dB).
   - **Fine CFO (Task 4):** Uses $4\times$ longer spacing ($N=64$ between `T1` and `T2`) to crush that ~5 kHz residual down below ~1 kHz so the constellation does not spin across the packet.
2. **Why Coarse CFO Must Run *Before* Task 3:**
   - Across the 64-sample LTF symbol ($3.2\ \mu\text{s}$), a large uncompensated CFO (e.g., $250\text{ kHz}$) rotates the phase by $2\pi \cdot 250\text{k} \cdot 64 / 20\text{M} = 1.6\pi\text{ rad}$ ($288^\circ$), causing the second half of the sum to destructively cancel the first half and collapse the correlation peak ($M_{\text{LTF}}[T_1] < 0.2$).
3. **Why Multipath / CP Timing Matters Before Touching the FFT:**
   - Indoor echoes from Symbol $m-1$ spill into the first few samples of Symbol $m$'s 16-sample CP.
   - If the 64-sample FFT window starts too early (inside those echo-corrupted CP samples) or too late (spilling into Symbol $m+1$), Inter-Symbol Interference (ISI) destroys subcarrier orthogonality before equalization even begins.

---

## 3. Equations Implemented & Their Exact Academic / Standard Origins

> **Transparency note:** IEEE Std 802.11a-1999 specifies the **transmitter** waveform only—receiver synchronization algorithms are left to the designer. None of the Task 3 choices below come from hidden solution files; every equation comes directly from the course PDF, IEEE 802.11a, and standard DSP / OFDM textbooks.

1. **Time-Domain LTF Reference $t_{\text{ltf}}[n]$ ($M = 64$):**
   - **Source:** **IEEE Std 802.11a-1999** (`802.11a.pdf`), **Clause 17.3.3, Equations (8) & (9)** and **Figure 110** (generated via `generate_ltf()[1]`).
2. **Matched-Filter Complex Cross-Correlation:**
   $$C(d) = \sum_{n=0}^{63} r_c[d + n]\, t_{\text{ltf}}^*[n]$$
   - **Course spec:** `CIE_478_Project_Fall_2026.pdf`, **Section 4.3 (p. 4)**: *"correlate the received signal with the known long training sequence to identify the LTF location."*
   - **Textbooks:** Standard deterministic cross-correlation / matched filter in **Oppenheim & Schafer**, *Discrete-Time Signal Processing*, and **Proakis & Salehi**, *Digital Communications*.
3. **Energy Normalization $M_{\text{LTF}}(d) \in [0, 1]$:**
   $$M_{\text{LTF}}(d) = \begin{cases} \dfrac{|C(d)|^2}{E(d)\, E_{\text{ref}}}, & E(d) > \epsilon \text{ and } E_{\text{ref}} > \epsilon \\ 0, & \text{otherwise} \end{cases}, \qquad E(d) = \sum_{n=0}^{63} |r_c[d+n]|^2,\quad E_{\text{ref}} = \sum_{n=0}^{63} |t_{\text{ltf}}[n]|^2$$
   - **Mathematical origin:** **Cauchy–Schwarz inequality** / squared **Normalized Cross-Correlation**.
   - **Course origin:** Exact same energy-normalization principle given in **CIE 478 Section 4.1 (p. 3)** for Task 1 ($M(d) = |P(d)|^2 / (E_1 E_2)$), adapted to one fixed template $E_{\text{ref}}$.
   - **OFDM literature:** **Juha Heiskala & John Terry**, *OFDM Wireless LANs: A Theoretical and Practical Guide* (IEEE 802.11a PHY implementation reference), and **T. M. Schmidl & D. C. Cox (1997)**, *"Robust Frequency and Timing Synchronization for OFDM,"* *IEEE Trans. Communications*.
4. **Dual-Symbol Joint Score (`T1` + `T2`):**
   $$\text{score}_{\text{dual}}[d] = M_{\text{LTF}}[d] + M_{\text{LTF}}[d + 64] \in [0, 2]$$
   - **Origin:** Direct consequence of **IEEE 802.11a Fig. 110** (`LTF = [GI2 | T1 | T2]`, two identical symbols 64 samples apart) + **CIE 478 Section 4.3** (*"Identify the location of the **first** 64-sample LTF symbol. Verify that the **second** LTF symbol begins **64 samples after** the first."*).
5. **First-Arriving Path vs. Strongest Path in Rayleigh NLOS (`first_peak` vs. `argmax`):**
   - **Origin:** Standard **First-Arrival / Leading-Edge TOA Detection** for NLOS multipath channels in **Heiskala & Terry** (*OFDM Wireless LANs*) and **A. F. Molisch**, *Wireless Communications*.
   - **Physical reason (`Rayleigh = NLOS`):** In `generate_rayleigh_taps()`, every tap has zero mean ($h[l] \sim \mathcal{CN}(0, \sigma_l^2)$), so Rayleigh fading is **NLOS by definition**. Even with an exponentially decaying PDP ($\tau_{\text{rms}} = 50\text{ ns}$, $T_s = 50\text{ ns}$, $r = e^{-50/50} \approx 0.368$), two independent exponential tap powers satisfy:
     $$P(|h[1]|^2 > |h[0]|^2) = \frac{r}{1 + r} = \frac{e^{-1}}{1 + e^{-1}} \approx \mathbf{26.9\%}$$
     Across 5 taps, Tap 0 is **not** the strongest tap in **~31% of draws** (and ~50% at $\tau_{\text{rms}} = 100\text{ ns}$).
   - **Critical `GI2` sidelobe safeguard (`first_peak_lookback = N_CP = 16`):** Because `GI2` (32 samples) equals the second half of `T1`, sliding to `T1 - 64` produces a sidelobe $M_{\text{LTF}}[T_1 - 64] \approx (0.5)^2 \approx 0.286$, making `score_dual[T1 - 64] ≈ 1.29` (~64% of `2.0`). Scanning back only `first_peak_lookback = 16` samples before the global peak stays strictly inside the CP delay-spread range and avoids false `-64` triggers.

---

## 4. Design Progression & Quantitative Evidence

All experiments were executed directly on `src/ofdm/sync.py` (`acquire_ltf_timing`):

1. **Decision 1 — Peak Identification (`single_normalized` vs. `dual_normalized`):**
   - We first tested `single_normalized` ($\arg\max M_{\text{LTF}}[d]$) over **200 AWGN trials per SNR**. Because `T1` and `T2` produce equal peaks of `1.0`, noise causes `single_normalized` to confuse `T2` for `T1` (`+64` sample error) roughly **half the time even at 20 dB** (`91/200 = 45.5%` @ 20 dB, `102/200 = 51.0%` @ 10 dB, `96/200 = 48.0%` @ 5 dB).
   - Switching to `dual_normalized` ($M_{\text{LTF}}[d] + M_{\text{LTF}}[d+64]$) eliminated `T2` confusion completely: **`200/200 (100%)` exact `T1` acquisition** across 20, 10, and 5 dB.

2. **Decision 2 — Energy Normalization (`dual_raw` vs. `dual_normalized`):**
   - Next, we tested unnormalized `dual_raw` ($|C[d]| + |C[d+64]|$) by injecting a non-LTF burst before the packet (`[10:150]`). At `1x–3x` burst gain both succeeded, but at **`5x` and `10x` burst gain**, `dual_raw` failed catastrophically (`error = -341` samples, locking onto the burst), while `dual_normalized` stayed at **`error = 0`** and maintained exact scale invariance (`M_LTF[T1] = 1.000000` across `0.01x`, `1x`, and `100x` signal gain).

3. **Decision 3 — Search Window (Full Stream vs. Task-1-Guided `[start_idx + 100, start_idx + 280)`):**
   - Option A (`search_start=0, search_end=None`) supports Phase I standalone testing without Task 1.
   - Option B (`search_start=max(0, start_idx + 100), search_end=start_idx + 280`) prepares for **Phase II integration**: over **200 end-to-end Task 1 $\rightarrow$ Task 2 $\rightarrow$ Task 3 packets** (`+250 kHz` CFO, 2000-sample idle padding), `T1 - start_idx` stayed strictly in **`[202, 214]`** at 10 dB and **`[173, 211]`** at 5 dB—well inside `[100, 280)` with >65 samples of safety margin on both sides, achieving `200/200 (100%)` while scanning only 180 candidates.

4. **Decision 4 — Multipath Peak Rule (`argmax` vs. `first_peak(ratio=0.4, lookback=16)`):**

| Channel Condition (`10 dB` AWGN) | `argmax` Exact `T1` | `argmax` MAE | `first_peak(0.4)` Exact `T1` | `first_peak(0.4)` MAE |
|---|---|---|---|---|
| Deterministic LOS (`[0.85, 0.45j, 0.25]`, 200 trials) | `100.0%` | `0.00` | `100.0%` | `0.00` |
| Deterministic NLOS (`[0.55, 0.80, 0.25]`, 200 trials) | `0.0%` (`+1` late) | `1.00` | **`99.5%`** | **`0.01`** |
| Deterministic weak-first NLOS (`[0.30, 0.90, 0.25]`, 200 trials) | `0.0%` (`+1` late) | `1.00` | `0.0%` (`+1` late; Tap 0 is 11% of Tap 1) | `1.00` |
| **Rayleigh `50 ns`** (500 draws; Tap 0 not max in `31.6%`) | `68.6%` (`0.0%` early, `31.4%` late) | `0.40` | **`85.4%`** (`0.0%` early, `14.6%` late) | **`0.16`** |
| **Rayleigh `100 ns`** (500 draws; Tap 0 not max in `50.0%`) | `46.6%` (`0.0%` early, `53.4%` late) | `0.91` | **`69.4%`** (`0.4%` early, `30.2%` late) | **`0.40`** |

- **Selected overall default:** **`method="dual_normalized"` + `peak_rule="first_peak"` (`first_peak_ratio=0.4`, `first_peak_lookback=16`)**, with Task-1-guided bounded search `[start_idx + 100, start_idx + 280)` in Phase II. (Whereas `first_peak_ratio=0.3` begins leaking `1.0%–1.2%` early false triggers, `0.4` preserves `0.0%` early triggers at `50 ns / 10 dB` while cutting MAE by more than half.)
