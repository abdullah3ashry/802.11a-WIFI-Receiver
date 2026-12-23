# Channel Module Enhancements — Conceptual Diff (`79e2320` vs. `feat/channel-enhancements`)

This document records the conceptual comparison between the baseline Milestone 1 channel implementation on `main` (`79e2320`) and the additive enhancements contributed on branch `feat/channel-enhancements` (PR #1).

---

## 1. Shared Physical Baseline (Unchanged Core Model)

Both implementations agree on the exact same physical modeling choices for the four core functions (`apply_timing_offset`, `apply_cfo`, `apply_multipath`, `apply_awgn`):

- **Timing offset (`apply_timing_offset`):** Integer-sample zero padding before and after the packet (rather than circular `np.roll`, which would wrap the packet tail into the idle region).
- **CFO (`apply_cfo`):** CIE 478 Section 4.2 complex baseband convention $r[n] = s[n]\, e^{j 2\pi \Delta f n / f_s}$ (positive $\Delta f$ rotates counterclockwise).
- **Multipath (`apply_multipath`):** Linear discrete-time FIR convolution (`mode="full"`), preserving the $L - 1$ sample echo tail.
- **AWGN (`apply_awgn`):** Circularly symmetric complex Gaussian noise parameterized by time-domain baseband SNR (`SNR_TD`), with optional `signal_power` override so zero-padded idle samples do not dilute signal power.

All existing parameter names (`signal`, `channel_taps`, `leading_zeros`, `trailing_zeros`, `cfo_hz`, `fs`, `snr_db`, `rng`, `signal_power`) and all 4 existing tests on `main` are preserved without breaking changes.

---

## 2. Conceptual Differences & Additive Enhancements

| Area | Baseline (`main` @ `79e2320`) | Addition (`feat/channel-enhancements`) | Conceptual Difference & Why It Matters |
|---|---|---|---|
| **Amplitude Scaling / Path Loss** | Not present (assumes fixed packet power). | `apply_gain(signal, gain)` | Models real path loss / attenuation between TX and RX. Enables the optional **AGC bonus (+2 marks)** and **Phase III** fixed-point overflow/saturation vs. underflow testing. |
| **Multipath Tap Generation** | Caller passes explicit `channel_taps` only. | `generate_rayleigh_taps(num_taps, rms_delay_ns, fs=FS, rng=None, normalize_energy=False)` *(marked `[PHASE 2 HELPER]`)* | Separates **deterministic FIR taps** (known $H[k]$ for Phase I unit tests) from **stochastic Rayleigh exponential-PDP taps** (indoor Wi-Fi statistics for Phase II Monte Carlo BER). Defaults to `normalize_energy=False` ($\mathbb{E}[\sum \|h\|^2]=1$) to preserve true Rayleigh envelope fading rather than stripping it away via per-packet normalization (`normalize_energy=True`). |
| **Initial Carrier Phase** | `apply_cfo` always starts at phase `0 rad`. | Optional `phase_rad=0.0` in `apply_cfo` | Real TX/RX oscillators have an arbitrary initial phase offset $\phi_0 \neq 0$. Exposing `phase_rad` lets us verify that channel estimation and fine sync handle non-zero starting phase properly. |
| **Validation & Edge-Case Safety** | Basic guards (`< 0` padding, empty taps). | 1D rank check (`_as_complex_1d`), non-boolean integer check (`_validate_non_negative_int`), finite checks, `fs > 0`, empty-signal safety in `apply_multipath`/`apply_awgn`, `signal_power >= 0`, zero-energy passthrough in `apply_awgn`, and integer `rng` seed support. | Prevents silent NumPy bugs (e.g., 2D inputs flattening, `bool` behaving as `int`, `np.convolve` crashing on empty arrays) and cleanly supports noise-only Task 1 false-alarm buffers (all-zeros array + explicit positive `signal_power`). |
| **SNR Definitions & Standard Link** | General `SNR` terminology only. | Explicit conversion formulas in `docs/learning_guide.md` & `docs/project_report.md`, linked to IEEE Std 802.11a-1999 Clause 17.3.10.1 (Table 91). | Disambiguates `SNR_TD` vs. active-subcarrier SNR ($\frac{64}{52}\,\text{SNR}_{\text{TD}}$, $+0.90\text{ dB}$) vs. information-bit $E_b/N_0$ ($\frac{80}{48 \cdot k_{\text{mod}} \cdot R}\,\text{SNR}_{\text{TD}}$) so Phase II BER curves compare accurately against textbook theory. |
| **Engineering Decision Matrix** | Placeholder in `docs/project_report.md` Section 7. | Channel modeling entries populated in `docs/project_report.md` Section 7 (6 decisions: multipath, timing offset, gain scaling, initial phase, AWGN SNR/RNG, cascade order). | Captures alternatives, criteria, weights, and justifications for the **25%-weighted Engineering Decision Matrix** deliverable as modules are completed. |

---

## 3. Critical Cascade Reminder (`apply_gain` + `apply_awgn`)

Recommended physical cascade order:

```text
TX -> apply_multipath -> apply_gain -> apply_timing_offset -> apply_cfo -> apply_awgn -> RX
```

When using `apply_gain` together with `apply_timing_offset` and `apply_awgn`, compute `signal_power` **after** `apply_gain` (and `apply_multipath`) and **before** `apply_timing_offset`, then pass it explicitly into `apply_awgn(..., signal_power=active_power)`:

```python
y = apply_multipath(packet, taps)
y = apply_gain(y, gain)
active_power = float(np.mean(np.abs(y) ** 2))  # MUST be measured after gain & before zero padding!
y = apply_timing_offset(y, leading_zeros=lead, trailing_zeros=trail)
y = apply_cfo(y, cfo_hz=df, phase_rad=phi0)
r = apply_awgn(y, snr_db=snr_db, rng=seed, signal_power=active_power)
```

*(See also `mohammed's notes.md` and `docs/project_report.md` Section 7.)*

---

## 4. Verification Summary

- `tests/test_channel.py`: **`8/8 passed`** (all 4 baseline tests preserved + 4 new tests covering `apply_gain`, `phase_rad`/validation, edge cases/noise-only/zero-energy, and `generate_rayleigh_taps` empirical exponential-PDP statistics over 5,000 draws).
- Full Milestone 1 suite (`.\.venv\Scripts\pytest.exe -v`): **`20 passed in 0.64s`** (`preamble`: 3/3, `channel`: 8/8, `coding`: 5/5, `tx`: 4/4).
