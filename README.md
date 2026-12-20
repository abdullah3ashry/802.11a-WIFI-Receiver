# CIE 478 — Synchronized IEEE 802.11a OFDM Receiver

Design, simulation, and fixed-point evaluation of a synchronized IEEE 802.11a-1999 OFDM baseband transceiver in Python (**CIE 478 — Advanced Wireless Communication**, Fall 2026).

## Project Structure

```text
├── src/ofdm/
│   ├── constants.py          # IEEE 802.11a timing/FFT parameters, STF/LTF subcarriers, IFFT bin mapping
│   └── preamble.py           # Short Training Field (STF), Long Training Field (LTF), and PLCP preamble generator
├── tests/
│   └── test_preamble.py      # Unit tests verified against IEEE Std 802.11a-1999 Annex G (Tables G.3 & G.6)
├── docs/
│   ├── learning_guide.md     # Detailed mathematical and intuitive walkthrough of each transceiver block
│   └── project_report.md     # Technical report documenting architecture, verification, and design decisions
├── PROGRESS.md               # Milestone roadmap and current implementation status
├── CIE_478_Project_Fall_2026.pdf
├── 802.11a.pdf
├── pyproject.toml
└── requirements.txt
```

## Setup & Running Tests

Create and activate a Python virtual environment, install dependencies, and run the `pytest` suite:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
```
