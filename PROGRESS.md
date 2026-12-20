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
| `tests/test_preamble.py` | Done | Unit tests for STF and LTF (`3/3 passed` against Annex G Tables G.3 & G.6) |
| `docs/learning_guide.md` | Active | Student-facing deep-dive explanations (updated through STF & LTF concepts) |
| `docs/project_report.md` | Active | Submission-ready technical report draft (updated as each module is verified) |

---

## 3. Milestone Roadmap & Current Status

- [ ] **Milestone 1 — Setup & Verified 802.11a Packet Generator** *(IN PROGRESS)*
  - [x] Python `.venv` setup & project layout
  - [x] `constants.py` + `subcarriers_to_ifft_bins()`
  - [x] `generate_stf()` implemented & verified against Annex G Table G.3 (`2 passed`)
  - [x] `generate_ltf()` & `generate_preamble()` implemented & verified against Annex G Table G.6 (`3/3 passed`)
  - [ ] **Channel & impairment simulator (`src/ofdm/channel.py`)** — *NEXT PIECE* (sample timing offset/idle padding, CFO $\Delta f$, multipath FIR channel, AWGN)
  - [ ] `SIGNAL` & `DATA` symbol encoder (scrambler, convolutional encoder, puncturing, interleaver, QAM/PSK mapper, pilot insertion, CP addition) verified against Annex G Table G.24
- [ ] **Milestone 2 — Synchronization Front-End (Phase I Tasks 1 & 2 + Optional AGC)**
  - [ ] Task 1: STF-based packet detection (autocorrelation plateau, window $L$, threshold, $P_{FA}$ & missed-detection tests)
  - [ ] Task 2: Coarse CFO estimation & compensation ($\pm 625\text{ kHz}$ range, wrap-around behavior outside range, AWGN tests)
  - [ ] *(Optional Bonus +2 marks)*: Automatic Gain Control (AGC) before packet detection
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

---

## 4. Immediate Next Action

1. Begin **`src/ofdm/channel.py`** (alternating small functions):
   - Agent implements & explains `apply_timing_offset` and `apply_cfo` ($r[n] = s[n] e^{j 2\pi \Delta f n / f_s}$).
   - User implements `apply_awgn` (adding complex Gaussian noise for a target SNR in dB) & `apply_multipath`.
2. Then build the `SIGNAL` & `DATA` transmitter chain to finish Milestone 1.
