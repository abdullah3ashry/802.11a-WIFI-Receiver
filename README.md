# CIE 478 — Synchronized IEEE 802.11a OFDM Receiver

Design, algorithm verification, system-level BER evaluation, and fixed-point (`Qm.n`) implementation of a synchronized **IEEE Std 802.11a-1999** OFDM complex baseband receiver in Python (**CIE 478 — Advanced Wireless Communication Systems**, Fall 2026).

---

## 1. Overview & Objectives

Practical wireless OFDM receivers do not observe frame-aligned, frequency-locked symbols—they receive a continuous stream of noisy, multipath-distorted baseband I/Q samples subject to unknown arrival time, Carrier Frequency Offset (CFO), and channel dispersion.

This project builds and evaluates a complete IEEE 802.11a baseband simulation and receiver chain across three phases:

1. **Phase I — Independent Algorithm Development & Unit Testing:** Modular design and controlled verification of packet detection, coarse/fine CFO estimation, packet & symbol timing synchronization, channel estimation/equalization, and Viterbi data recovery against known ground truth.
2. **Phase II — Full Receiver Integration & System-Level Evaluation:** End-to-end 9-stage receiver integration (including Stage 0 Optional Bonus AGC) evaluated under combined timing offsets, CFO, multipath fading, and AWGN (BER vs. SNR with statistical confidence bounds).
3. **Phase III — Fixed-Point Implementation & Hardware Trade-Off Analysis:** Quantization (`Qm.n`) of input samples, correlators/accumulators, phase estimators, and NCOs, analyzing word-length/saturation/rounding effects alongside an **Engineering Decision Matrix**.

---

## 2. Transceiver & 9-Stage Receiver Architecture

```mermaid
flowchart LR
    subgraph TX["802.11a Transmitter & Channel"]
        A["PLCP Frame Generator (STF + LTF + SIGNAL + DATA)"] --> B["Channel Impairments (Timing Offset, CFO, Multipath, AWGN)"]
    end

    subgraph RX["Synchronized 9-Stage OFDM Receiver"]
        C["0. Optional AGC"] --> D["1. STF Packet Detection"]
        D --> E["2. STF Coarse CFO Est. & Comp."]
        E --> F["3. LTF Packet Timing Acquisition"]
        F --> G["4. LTF Fine CFO Est. & Comp."]
        G --> H["5. CP Symbol Timing"]
        H --> I["6. CP Removal & 64-pt FFT"]
        I --> J["7. LTF Channel Est. H[k]"]
        J --> K["8. Freq-Domain Equalization & Pilot Tracking"]
        K --> L["9. Demapping, Deinterleaving, Viterbi & Descrambling"]
    end

    B --> C
```

### IEEE 802.11a PLCP Frame Structure ($f_s = 20\text{ MHz}$)

```text
|<-------- STF -------->|<---------- LTF ---------->|<-- SIGNAL -->|<--- DATA 1 --->| ...
|  10 x 16 = 160 samp   |  GI2 (32) + T1 (64) + T2  | CP(16)+64=80 | CP(16)+64=80   | ...
|        8.0 us         |      160 samp (8.0 us)    |    4.0 us    |     4.0 us     |
|<----------- PLCP Preamble (320 samp / 16.0 us) -->|
```

---

## 3. IEEE 802.11a Baseband System Parameters

| Parameter | Symbol | Value | Duration | IEEE 802.11a Reference |
|---|---|---|---|---|
| Baseband sampling rate | $f_s$ | $20\text{ MHz}$ | $T_s = 50\text{ ns}$ | Clause 17.3.2.5 |
| FFT / IFFT size | $N_{\text{FFT}}$ | $64\text{ samples}$ | $T_{\text{FFT}} = 3.2\ \mu\text{s}$ | Table 79 |
| Subcarrier spacing | $\Delta F$ | $312.5\text{ kHz}$ | $1 / T_{\text{FFT}}$ | Table 79 |
| Active subcarriers | $N_{\text{ST}}$ | $52$ ($48\text{ data} + 4\text{ pilot}$) | $k \in [-26, -1] \cup [1, 26]$ | Table 79 |
| Pilot subcarriers | — | $4$ | $k \in \{-21, -7, +7, +21\}$ | Clause 17.3.5.8 |
| Normal Cyclic Prefix | $N_{\text{CP}}$ | $16\text{ samples}$ | $T_{\text{GI}} = 0.8\ \mu\text{s}$ | Table 79 |
| OFDM symbol (SIGNAL / DATA) | $N_{\text{SYM}}$ | $80\text{ samples}$ | $T_{\text{SYM}} = 4.0\ \mu\text{s}$ | Table 79 |
| Short Training Field (STF) | $10 \times 16$ | $160\text{ samples}$ | $T_{\text{SHORT}} = 8.0\ \mu\text{s}$ | Clause 17.3.3 |
| Long Training Field (LTF) | $32 + 2 \times 64$ | $160\text{ samples}$ | $T_{\text{LONG}} = 8.0\ \mu\text{s}$ | Clause 17.3.3 |

---

## 4. Implementation Roadmap & Current Status

| Milestone | Scope | Verification Target | Status |
|---|---|---|---|
| **M1 — Packet Generator & Channel** | `constants.py`, `preamble.py`, `channel.py`, `coding.py`, `tx.py` | IEEE 802.11a Annex G Tables G.3 (STF), G.6 (LTF), G.7–G.24 (Frame) | **Complete** (`20/20` passing: `preamble` 3/3, `channel` 8/8, `coding` 5/5, `tx` 4/4) |
| **M2 — Sync Front-End** | STF packet detection, Coarse CFO ($\pm 625\text{ kHz}$), optional AGC | False-alarm / missed-detection tests, CFO wrap-around & AWGN accuracy | **Complete** (`9/9` sync tests; `29/29` suite passing; optional AGC deferred until post-project) |
| **M3 — Fine Sync & Timing** | LTF cross-correlation timing, Fine CFO ($\pm 156.25\text{ kHz}$), CP symbol timing | Sample-accurate boundary detection, Fine CFO accuracy & multipath FFT window analysis | **Complete** (`23/23` sync tests; `43/43` pre-M4 suite) |
| **M4 — Channel Est. & Decoding** | LTF $\widehat{H}[k]$, ZF/MMSE equalization, pilot tracking, Viterbi & descrambler | Multipath constellation recovery & error-free bit decoding across all 8 rates | **Complete** (`10/10` M4 tests; **`53/53` full suite passing**) |
| **M5 — System Integration (Phase II)** | End-to-end chain (`receiver.py`), 7 system-level impairment tests, BER vs. SNR & decision sweeps | 100% PSDU lock across Tests 1–7, `< 0.3 dB` sync loss, 7 extra decision sweeps (`fig10`, `fig11`, `fig13`) | **Complete** (`12/12` receiver + `7/7` sweep tests) |
| **M6 — Fixed-Point (`Qm.n`) (Phase III)** | Quantized datapath (`fixed_point.py`), MACs, phase est., NCO LUT & float-vs-fixed BER | Selected `W=10` (`Q2.8` / `Q10.8` MAC) achieves `~0.1 dB` 64-QAM loss, `0` overflows, §5.1 parity & `W=6..16` sweeps (`fig14`, `fig15`) | **Complete** (`6/6` fixed-point tests passing) |
| **M7 — Decision Matrix & Final Report** | Weighted Engineering Decision Matrix, complete Sections 3–8 & learning guide | Formal CIE 478 submission ready across all 4 project documents | **Complete** (**`83/83` full suite passing**) |
| **Bonus (+2) — Automatic Gain Control** | Stage 0 causal EMA + log-domain AGC (`agc.py`) with STF-confirmation freeze | `±0.05 dB` regulation across `100 dB`, `-120 dB` weak-signal rescue, `0` FA (`fig12`) | **Complete** (`5/5` AGC tests passing) |

---

## 5. Repository Structure & Documentation

```text
├── src/ofdm/
│   ├── __init__.py
│   ├── constants.py          # 802.11a timing/FFT/rate tables, STF/LTF/pilot sequences, IFFT bin mapper
│   ├── preamble.py           # generate_stf(), generate_ltf(), and generate_preamble()
│   ├── channel.py            # Baseband channel impairments (+ apply_gain, phase_rad, Phase 2 generate_rayleigh_taps)
│   ├── coding.py             # SIGNAL header, scrambler, DATA framing, K=7 conv. encoder & two-step interleaver
│   ├── tx.py                 # Constellation mapper, pilot insertion, IFFT/CP & full PPDU packet generator
│   ├── sync.py               # STF detection, coarse/fine CFO, LTF timing & CP symbol timing (Tasks 1-5)
│   ├── equalizer.py          # CP/FFT, LTF channel & noise est., ZF/MMSE equalizers & pilot tracking (Task 6)
│   ├── decoder.py            # Soft/hard demapping, deinterleaver, depuncturing, K=7 Viterbi & descrambler (Task 7)
│   ├── agc.py                # Bonus Task (§10): Causal EMA + log-domain Stage 0 Automatic Gain Control
│   ├── receiver.py           # Phase II integrated 9-stage blind receiver (receive_packet, ber_upper_bound)
│   └── fixed_point.py        # Phase III Qm.n fixed-point sync, NCO LUT, & receive_packet_fixed()
├── tests/
│   ├── test_preamble.py      # Unit tests verified against IEEE 802.11a-1999 Annex G (Tables G.3 & G.6)
│   ├── test_channel.py       # Unit tests for timing, gain, CFO (+ phase), multipath, AWGN, validation & Rayleigh PDP
│   ├── test_coding.py        # Unit tests vs. Annex G Tables G.7-G.9 & G.15-G.21
│   ├── test_tx.py            # Unit tests vs. Tables 81-85 & Annex G Tables G.10-G.12, G.22-G.24 (all 8 rates)
│   ├── test_sync.py          # Unit tests for STF detection, L/gamma/K sweeps, coarse/fine CFO, LTF & CP timing (23/23)
│   ├── test_equalizer.py     # Unit tests for CP/FFT, LTF channel est., ZF vs. MMSE & pilot phase tracking (5/5)
│   ├── test_decoder.py       # Unit tests for demapper, deinterleaver, Viterbi, SIGNAL parser & PSDU recovery (5/5)
│   ├── test_receiver.py      # Phase II integrated receiver tests: 7 system tests, boundary sweep & BER UCB (12/12)
│   ├── test_agc.py           # Bonus AGC regulation, step response, squelch & 120 dB receiver integration (5/5)
│   ├── test_decision_sweeps.py # Comprehensive parameter sweeps for remaining EDM variables (7/7)
│   └── test_fixed_point.py   # Phase III Qm.n SQNR, overflow, NCO LUT, §5.1 parity & float-vs-fixed BER (6/6)
├── scripts/
│   └── generate_figures.py   # Renders report verification plots into docs/figures/ (supports --only filter)
├── docs/
│   ├── figures/              # Rendered verification & parameter-sweep figures (fig1-fig15)
│   ├── CIE478_Project_Report.pdf  # Final exported IEEE 802.11a technical report (PDF)
│   ├── CIE478_Project_Report.docx # Final exported IEEE 802.11a technical report (Word)
│   ├── project_report.md     # Source Markdown technical report (Sections 1–9 + Appendix A)
│   ├── learning_guide.md     # Deep-dive plain-language + mathematical walkthrough of every block
│   └── task3_ltf_timing_notes.md  # Study notes, equation sources & quantitative evidence for Task 3
├── PROGRESS.md               # Granular session state, checklist, and next implementation steps
├── CIE_478_Project_Fall_2026.pdf
├── 802.11a.pdf
├── pyproject.toml            # Pytest configuration (pythonpath = ["src"])
└── requirements.txt          # numpy, scipy, matplotlib, pytest
```

- **[docs/CIE478_Project_Report.pdf](docs/CIE478_Project_Report.pdf)** / **[.docx](docs/CIE478_Project_Report.docx)** — Formatted final submission report (generated from [docs/project_report.md](docs/project_report.md) via `scripts/build_report.py` & `scripts/export_report.ps1`).
- **[docs/learning_guide.md](docs/learning_guide.md)** — Detailed conceptual and mathematical intuition behind every algorithm and design choice.
- **[PROGRESS.md](PROGRESS.md)** — Live development tracker and milestone breakdown.

---

## 6. Setup & Running Tests

### Prerequisites
- Python 3.10+ (tested with Python 3.12)

### Installation (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run Unit Tests

```powershell
# Run the full test suite
pytest -v

# Or invoke directly from the virtual environment without activating
.\.venv\Scripts\pytest.exe -v
```
