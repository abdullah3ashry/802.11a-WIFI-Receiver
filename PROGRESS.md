# CIE 478 — Synchronized OFDM Receiver Project Progress

> **Session Continuity File:** Read this file first at the start of any new session to resume seamlessly.
>
> **Working Rules Agreed with User:**
> 1. **Learning-first alternating workflow:** Never dump the whole project at once. Alternate small pieces: explain -> one side writes a small piece -> other side writes the next piece -> run unit tests together.
> 2. **Always maintain four documents as modules/milestones progress:**
>    - `PROGRESS.md` (this file — current state, completed work, active task, next steps).
>    - `README.md` (GitHub repository front page — project overview, file tree, milestone status table, and run instructions).
>    - `docs/learning_guide.md` (for the student — extreme detail in plain language + math + code intuition explaining *what*, *how*, and *why*).
>    - `docs/project_report.md` (for formal CIE 478 submission — academic/engineering documentation of architecture, module I/O, equations, test setup, expected vs. actual results, limitations, fixed-point analysis, and Engineering Decision Matrix).
> 3. **Generate a verification figure for every completed block/milestone:** Update `scripts/generate_figures.py` to render clear diagnostic/verification plots into `docs/figures/`, embed them in `docs/project_report.md`, and accompany every figure with an explicit explanation of what it proves about block performance.

---

## 1. Environment & How to Run Tests

- **OS / Shell:** Windows PowerShell
- **Virtual Environment:** `.venv` (Python 3.12.10 with `numpy`, `scipy`, `matplotlib`, `pytest`)
- **Run all unit tests:**
  ```powershell
  .\.venv\Scripts\pytest.exe -v
  ```
- **Run only STF tests:**
  ```powershell
  .\.venv\Scripts\pytest.exe -k test_stf -v
  ```
- **Run completed channel tests (`apply_timing_offset` & `apply_cfo`):**
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_channel.py -k "test_timing or test_cfo" -v
  ```
- **Run full channel test suite:**
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_channel.py -v
  ```
- **Run full transmitter (`tx.py`) test suite:**
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_tx.py -v
  ```
- **Run sync unit tests (`src/ofdm/sync.py`):**
  ```powershell
  .\.venv\Scripts\pytest.exe tests/test_sync.py -v
  ```
- **Regenerate all verification figures (`docs/figures/`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\generate_figures.py
  ```

---

## 2. Project File Map

| Path | Status | Purpose |
|---|---|---|
| `CIE_478_Project_Fall_2026.pdf` | Reference | Official CIE 478 project specification (20 marks + 2 bonus marks for AGC) |
| `802.11a.pdf` | Reference | IEEE Std 802.11a-1999 supplement (Clause 17 OFDM PHY + Annex G reference tables) |
| `.gitignore` | Done | Excludes `.venv/`, Python bytecode, pytest caches, and IDE/OS artifacts |
| `README.md` | Active | GitHub landing page (9-stage architecture diagram, 802.11a parameters, milestone status, setup) |
| `requirements.txt` | Done | Python package dependencies (`numpy`, `scipy`, `matplotlib`, `pytest`) |
| `pyproject.toml` | Done | Configures `pytest` (`pythonpath = ["src"]`, `testpaths = ["tests"]`) |
| `src/ofdm/__init__.py` | Done | Package marker |
| `src/ofdm/constants.py` | Done | 802.11a timing/FFT constants, STF/LTF sequences, `subcarriers_to_ifft_bins()` |
| `src/ofdm/preamble.py` | Done | `generate_stf()`, `generate_ltf()`, and `generate_preamble()` complete & verified |
| `src/ofdm/channel.py` | Done | `apply_timing_offset()`, `apply_gain()`, `apply_cfo(phase_rad=0.0)`, `apply_multipath()`, `apply_awgn()`, + Phase 2 helper `generate_rayleigh_taps()` complete & verified |
| `src/ofdm/coding.py` | Done | `build_signal_bits()`, `scramble()`, `prepare_data_bits()`, `convolutional_encode()`, `interleave()` complete & verified |
| `src/ofdm/tx.py` | Done | `map_bits_to_symbols()`, `modulate_ofdm_symbol()`, `generate_packet()` complete & verified |
| `src/ofdm/sync.py` | Active | Tasks 1 & 2 (`stf_autocorrelation`, `detect_packet`, `estimate_coarse_cfo`, `compensate_cfo`) complete & verified |
| `tests/test_preamble.py` | Done | Unit tests for STF and LTF (`3/3 passed` against Annex G Tables G.3 & G.6) |
| `tests/test_channel.py` | Done | Unit tests for timing offset, gain, CFO (+ phase), multipath FIR, AWGN, edge cases & Phase 2 Rayleigh PDP (`8/8 passed`) |
| `tests/test_coding.py` | Done | Unit tests vs. Annex G Tables G.7–G.9 & G.15–G.21 (`5/5 passed`) |
| `tests/test_tx.py` | Done | Unit tests vs. Tables 81–85 & Annex G Tables G.10–G.12, G.22–G.24 across all 8 rates (`4/4 passed`) |
| `tests/test_sync.py` | Active | Unit tests for STF detection & coarse CFO/NCO (`9/9 passed`) |
| `scripts/generate_figures.py` | Done | Generates PNG figures into `docs/figures/` for `docs/project_report.md` |
| `docs/figures/` | Active | Rendered verification figures (`fig1`–`fig3`, `fig4`–`fig4c`, `fig5`–`fig5a`) |
| `docs/learning_guide.md` | Active | Student-facing deep-dive explanations (updated through Milestone 2 Section 2.2 Coarse CFO + Channel enhancements & SNR conversions) |
| `docs/project_report.md` | Active | Submission-ready technical report draft (embedded Figs. 1–5a + Sections 4.1–4.2 & unified Section 7 Decision Matrix for Channel + M2) |
| `docs/channel_enhancements_diff.md` | Done | Conceptual comparison & additive summary of `feat/channel-enhancements` vs. `main` (`79e2320`) |
| `mohammed's notes.md` | Active | Personal engineering notes (`apply_gain` + `signal_power` ordering reminder) |

---

## 3. Milestone Roadmap & Current Status

- [x] **Milestone 1 — Setup & Verified 802.11a Packet Generator** *(COMPLETE — `20/20` passed)*
  - [x] Python `.venv` setup & project layout
  - [x] `constants.py` + `subcarriers_to_ifft_bins()`
  - [x] `generate_stf()` implemented & verified against Annex G Table G.3 (`2 passed`)
  - [x] `generate_ltf()` & `generate_preamble()` implemented & verified against Annex G Table G.6 (`3/3 passed`)
  - [x] **Channel & impairment simulator (`src/ofdm/channel.py`)** — *DONE*
    - [x] `apply_timing_offset()` & `apply_cfo()` implemented & verified (`2/2 passed`)
    - [x] `apply_multipath()` & `apply_awgn()` implemented & verified (`4/4 passed`)
    - [x] Enhancements: `apply_gain()`, optional `phase_rad`, stricter validation/zero-energy safety, and Phase 2 helper `generate_rayleigh_taps()` (`8/8 passed` in `tests/test_channel.py`)
  - [x] **`SIGNAL` & `DATA` symbol encoder** — *DONE*
    - [x] `RATE_PARAMS`, `PILOT_BASE`, `PILOT_POLARITY_SEQ` in `src/ofdm/constants.py`
    - [x] `build_signal_bits()`, `scramble()`, `prepare_data_bits()` in `src/ofdm/coding.py` verified vs. Annex G Tables G.7, G.15–G.17 (`3/3 passed`)
    - [x] `convolutional_encode()` & `interleave()` in `src/ofdm/coding.py` verified vs. Annex G Tables G.8, G.9, G.18, G.21 (`5/5 passed`)
    - [x] Constellation mapper, pilot insertion, IFFT & CP (`src/ofdm/tx.py`) verified against Annex G Tables G.10–G.12, G.22–G.24 (`4/4 passed`)
- [x] **Milestone 2 — Synchronization Front-End (Phase I Tasks 1 & 2)** *(COMPLETE — `9/9` sync tests passed; `29/29` full suite)*
  - [x] Task 1: STF-based packet detection (`stf_autocorrelation` + `detect_packet` with $L=32, \gamma=0.40, K=16$, $P_{FA}$ & $L/\gamma/K$ sweeps, `5/5` passed)
  - [x] Task 2: Coarse CFO estimation & compensation (`estimate_coarse_cfo` reusing $P(d)$ with `offset=32, avg_len=32` + `compensate_cfo` NCO, $\pm 625\text{ kHz}$ range, wrap-around, AWGN RMSE, `4/4` new tests passed)
  - *(Optional Bonus AGC deferred until after Milestone 7 — see Post-Project Bonus below)*
- [ ] **Milestone 3 — Precision Timing & Residual CFO (Phase I Tasks 3, 4 & 5)**
  - [ ] Task 3: LTF cross-correlation packet timing acquisition ($T_1, T_2$ peak detection)
  - [ ] Task 4: Fine CFO estimation & compensation ($\pm 156.25\text{ kHz}$ range, combined coarse+fine tests)
  - [ ] Task 5: CP-based OFDM symbol timing & multipath delay-spread / FFT window position study
- [ ] **Milestone 4 — Channel Estimation, Equalization & Data Recovery (Phase I Tasks 6 & 7)**
  - [ ] Task 6: LTF channel estimation ($\widehat{H}[k]$) and frequency-domain equalization (ZF vs. MMSE, pilot phase tracking)
  - [ ] Task 7: `SIGNAL` & `DATA` demapping, deinterleaving, Viterbi decoding, and descrambling
- [ ] **Milestone 5 — Full Receiver Integration & System-Level BER Evaluation (Phase II)**
  - [ ] End-to-end 9-stage chain integration & 7 required system-level impairment tests
  - [ ] BER vs. SNR curve with statistical upper confidence bounds when 0 bit errors occur
- [ ] **Milestone 6 — Fixed-Point Implementation & Evaluation (Phase III)**
  - [ ] Fixed-point (`Qm.n`) quantization of samples, correlators/accumulators, phase estimation, and NCO
  - [ ] Overflow/saturation/rounding analysis and fixed- vs. floating-point performance comparison
- [ ] **Milestone 7 — Engineering Decision Matrix & Final Report Polish**
  - [ ] Complete weighted Engineering Decision Matrix (25% of grade) & finalize `docs/project_report.md`
- [ ] **Post-Project Bonus (+2 marks) — Automatic Gain Control (AGC)** *(DEFERRED — REMIND USER AFTER FINISHING MILESTONE 7)*
  - [ ] Implement `src/ofdm/agc.py` (`update_agc_step` + `run_agc`: EMA power estimator + log-domain feedback gain loop, `target_power=0.0625`, optional `lock_idx`), unit/integration tests in `tests/test_agc.py`, Fig. 6 plots, and docs.

---

## 4. Immediate Next Action

> **Current State:** **Milestone 2 Tasks 1 & 2 (STF Detection + Coarse CFO Estimation & NCO Compensation) are COMPLETE!** `src/ofdm/sync.py` (`estimate_coarse_cfo` + `compensate_cfo`), `tests/test_sync.py` (`9/9`, full suite **`25/25` passed**), verification/sweep figures `fig5` & `fig5a`, and all four project documents (`PROGRESS.md`, `README.md`, `docs/learning_guide.md`, `docs/project_report.md`) are updated.

1. **Begin Milestone 3 — Phase I Task 3 (LTF-Based Packet Timing Acquisition):** Construct the IEEE 802.11a Clause 17.3.3 LTF 64-sample time-domain reference sequence (`T1`), implement LTF cross-correlation packet timing acquisition to locate `T1` and verify `T2 = T1 + 64`, test with known timing offsets and AWGN, and generate verification plots.
2. **Post-Project Reminder:** Once Milestones 3–7 are complete, remind the user to implement the **Optional Bonus (+2 marks) AGC** module (`src/ofdm/agc.py`).
