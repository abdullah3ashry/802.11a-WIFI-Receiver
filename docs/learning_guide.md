# CIE 478 Personal Learning Guide — Synchronized OFDM Receiver

This document is written **for you**—to explain every concept, equation, and line of code in complete, intuitive detail (**what** we are doing, **how** it works, and **why** engineers designed it that way). We expand it step by step as we build the project.

---

## Chapter 0: Core Foundations of an OFDM Receiver

### 0.1 What Is a Baseband Sample `r[n]`?
- In 802.11a Wi-Fi, the radio wave is centered around $5\text{ GHz}$ (5 billion cycles per second). Instead of sampling at billions of samples per second, the radio hardware shifts ("down-converts") the signal down to center frequency $0\text{ Hz}$ (called **complex baseband**) and measures it **$f_s = 20{,}000{,}000$ times per second** ($20\text{ MHz}$).
- The time between two adjacent samples is:
  $$T_s = \frac{1}{f_s} = \frac{1}{20 \times 10^6\text{ Hz}} = 50\text{ ns} = 0.05\ \mu\text{s}$$
- Each sample `r[n] = I[n] + j Q[n]` is a **complex number**. Geometrically, it is a 2D arrow:
  - **Magnitude (length)** $|r[n]| = \sqrt{I[n]^2 + Q[n]^2}$: instantaneous amplitude (power is $|r[n]|^2$).
  - **Phase (angle)** $\angle r[n] = \text{atan2}(Q[n], I[n])$: where the wave sits in its $360^\circ$ ($2\pi$ radian) cycle.

### 0.2 Why OFDM Splits One Fast Stream into 64 Slow Subcarriers
- **The problem with single-carrier high-speed wireless:** If you send 1 bit every $50\text{ ns}$, and an echo off a wall arrives $200\text{ ns}$ later (4 samples late), each echo crashes into 4 subsequent symbols (**Inter-Symbol Interference, ISI**). Untangling that in the time domain requires complex multi-tap equalizers.
- **The OFDM solution:** Pack data onto **64 parallel frequency subcarriers** spaced by:
  $$\Delta F = \frac{f_s}{N_{\text{FFT}}} = \frac{20\text{ MHz}}{64} = 312.5\text{ kHz}$$
  Instead of sending 1 tiny $50\text{ ns}$ symbol at a time, all 64 subcarriers play together for **$64 \times 50\text{ ns} = 3.2\ \mu\text{s}$** ($T_{\text{FFT}}$). Because $3.2\ \mu\text{s}$ is much longer than typical indoor echoes ($0.1\text{–}0.4\ \mu\text{s}$), adding a short $0.8\ \mu\text{s}$ buffer in front completely absorbs the echoes!
- **Why they don't interfere with each other ("Orthogonal"):** Over a $64$-sample ($3.2\ \mu\text{s}$) window, subcarrier $k$ completes **exactly $k$ integer cycles** ($e^{j 2\pi k n / 64}$). When the receiver takes a 64-point FFT, any two subcarriers with different integer cycle counts average out to zero against each other—*provided* the receiver has the **exact frequency** (no CFO) and **cuts the 64-sample window inside the echo-free region**.

### 0.3 What the Cyclic Prefix (CP) Does and Why It Must Be a *Cyclic* Copy
- Before transmitting a 64-sample OFDM symbol `x[0..63]`, the transmitter copies the **last 16 samples** `x[48..63]` and pastes them in front:
  $$\text{Transmitted 80-sample symbol} = \underbrace{x[48], \dots, x[63]}_{\text{16-sample CP } (0.8\ \mu\text{s})}, \underbrace{x[0], x[1], \dots, x[63]}_{\text{64-sample useful symbol } (3.2\ \mu\text{s})}$$
- **Two jobs at once:**
  1. **Guard buffer against echoes (ISI):** Echoes from the *previous* symbol spill into the first few samples of the 16-sample CP. When the receiver throws away the 16-sample CP, it throws away the ISI!
  2. **Turns linear echoes into simple per-subcarrier multiplication:** Why copy the *tail* of the symbol instead of sending 16 zeros? Because if an echo delays the current symbol by, say, 3 samples, then inside our 64-sample FFT window we see `x[61], x[62], x[63], x[0], ..., x[60]`—which is a **circular shift** of `x[0..63]`! A circular shift in time only multiplies each FFT subcarrier $k$ by a single complex number $H[k]$. That means we can undo an entire room full of echoes with **one simple division per subcarrier** ($\widehat{X}[k] = Y[k] / \widehat{H}[k]$)!

### 0.4 Autocorrelation (STF) vs. Matched Filter / Cross-Correlation (LTF)
- **Autocorrelation** compares the received signal `r` against **itself delayed by $N$ samples**:
  $$P(d) = \sum_{n=0}^{L-1} r[d + n + N] \, r^*[d + n]$$
  - *Why the complex conjugate (`*`)?* Multiplying an arrow at angle $\theta_2$ by the conjugate of an arrow at angle $\theta_1$ subtracts their angles: $(A e^{j\theta_2})(A e^{-j\theta_1}) = A^2 e^{j(\theta_2 - \theta_1)}$.
  - If the underlying signal repeats ($s[n+N] = s[n]$) and has a frequency offset $\Delta f$, every sample gets an extra rotation $e^{j 2\pi \Delta f n / f_s}$. Between $n$ and $n+N$, that extra rotation is **constant**: $\theta_2 - \theta_1 = 2\pi \Delta f N / f_s$. So all $L$ terms point in the **exact same direction** and add up constructively!
  - Result: works **even before we fix CFO**, doesn't care how the channel distorted the waveform shape (since both copies went through the same channel!), and produces a wide **plateau** while the repeating STF passes through.
- **Cross-correlation (Matched Filter)** compares the received signal `r` against a **clean stored reference template** `t_ltf[0..63]`:
  $$C(d) = \sum_{n=0}^{63} r[d + n] \, t_{\text{ltf}}^*[n]$$
  - Because `t_ltf` does *not* repeat inside 64 samples, `C(d)` is tiny everywhere except at the **exact sample $d$** where `r` lines up with `t_ltf`, producing a **razor-sharp 1-sample spike**!
  - *Catch:* If `r` is still spinning rapidly due to a large CFO, the first half of the 64-sample sum points one way and the second half points the opposite way, canceling out the spike! That is why **coarse CFO compensation must happen BEFORE LTF cross-correlation**.

### 0.5 Why Two Stages of CFO Correction? (Range vs. Precision Trade-Off)
Over a gap of $N$ samples, a frequency error $\Delta f$ rotates the signal by phase angle:
$$\phi = 2\pi \frac{\Delta f \cdot N}{f_s}$$
Because `arg(...)` can only distinguish angles in $[-\pi, +\pi]$ ($-180^\circ$ to $+180^\circ$), setting $|\phi| \le \pi$ gives the **unambiguous frequency range**:
$$|\Delta f|_{\max} = \frac{f_s}{2N}$$
- **Coarse CFO (STF, $N = 16$):** $|\Delta f|_{\max} = \frac{20\text{ MHz}}{32} = \pm 625\text{ kHz}$ (huge range, handles worst-case crystal mismatch, but noisier because a small frequency error creates only a tiny angle over 16 samples).
- **Fine CFO (LTF, $N = 64$):** $|\Delta f|_{\max} = \frac{20\text{ MHz}}{128} = \pm 156.25\text{ kHz}$ ($4\times$ narrower range, would wrap/alias on a $200\text{ kHz}$ offset on its own—but $4\times$ bigger angle per Hz and $64$-sample averaging make it dramatically more accurate on the small residual error left behind by coarse CFO!).

---

## Chapter 1: Milestone 1 — Building the 802.11a Reference Transmitter

Before testing a receiver, we need a trustworthy signal generator whose ground truth (exact start index, exact CFO, exact channel, exact bits) we control 100%, verified directly against **Annex G** of `802.11a.pdf`.

### 1.1 `src/ofdm/constants.py` — Subcarrier Layout & `subcarriers_to_ifft_bins()`
- **64 total IFFT subcarriers**, numbered logically by humans from $k = -32$ to $+31$:
  - $k = -32 \dots -27$ (6 subcarriers) and $k = +27 \dots +31$ (5 subcarriers): **Guard bands (`0`)** so the signal spectrum tapers off cleanly at the edges of the $20\text{ MHz}$ channel and doesn't interfere with adjacent Wi-Fi channels.
  - $k = 0$: **DC subcarrier (`0`)**. In real radio hardware, analog mixers leak a tiny constant voltage offset (DC offset) at $0\text{ Hz}$. Leaving $k=0$ empty prevents that hardware DC offset from corrupting data!
  - Remaining **52 active subcarriers** ($k \in [-26, -1] \cup [+1, +26]$):
    - In `SIGNAL` and `DATA` symbols: **48 carry data** (`DATA_SUBCARRIERS`) and **4 carry BPSK pilots** at $k \in \{-21, -7, +7, +21\}$ (`PILOT_SUBCARRIERS`).
- **How `subcarriers_to_ifft_bins(k_indices, values)` works:**
  - `np.fft.ifft` expects a 64-element array indexed `0..63` ordered as `[0, +1..+31, -32..-1]`.
  - Using modulo arithmetic `k_indices % 64`:
    - Positive indices $+1 \dots +26$ stay `1..26`.
    - Negative indices $-26 \dots -1$ wrap cleanly to `38..63` (e.g., `-26 % 64 == 38`, `-1 % 64 == 63`).
  - Every other slot (`0`, and `27..37`) stays `0.0 + 0.0j`.

### 1.2 `generate_stf()` in `src/ofdm/preamble.py` — Short Training Field
- **What we put into the 64 subcarriers:** Equation (6) of `802.11a.pdf` turns on **only 12 subcarriers**—those where $k$ is a non-zero multiple of 4 in $[-26, +26]$:
  $$k \in \{-24, -20, -16, -12, -8, -4, +4, +8, +12, +16, +20, +24\}$$
  Each of those 12 keys is given either $(+1+j)$ or $(-1-j)$, multiplied by $\sqrt{13/6}$.
- **Where does the mysterious $\sqrt{13/6}$ factor come from?**
  - Power normalization! During LTF and DATA, **52 subcarriers** are active, each with average power $1$, so total frequency-domain power is $52$.
  - During STF, only **12 subcarriers** are active, and each value $\pm 1 \pm j$ has magnitude squared $|\pm 1 \pm j|^2 = 1^2 + 1^2 = 2$, so unscaled total power would be $12 \times 2 = 24$.
  - To make the STF have the **exact same average power ($52$)** as the rest of the packet (crucial so Automatic Gain Control doesn't set the wrong gain!), we multiply power by $\frac{52}{24} = \frac{13}{6}$, which means multiplying **amplitude** by $\sqrt{13/6} \approx 1.47196$!
- **Why multiples of 4 create a 16-sample repeating pattern:**
  - The 64-point IFFT formula is $x[n] = \frac{1}{64}\sum_k X[k] e^{j 2\pi k n / 64}$.
  - Since every non-zero $k$ can be written as $k = 4m$ (an integer multiple of 4), let's check what happens 16 samples later ($n + 16$):
    $$e^{j 2\pi (4m)(n + 16)/64} = e^{j 2\pi (4m)n/64} \cdot \underbrace{e^{j 2\pi m}}_{= 1\text{ for any integer }m} = e^{j 2\pi k n / 64}$$
  - Every wave in the sum repeats identically every 16 samples! So `stf_64[:16]` is one period ($0.8\ \mu\text{s}$), and `np.tile(one_period, 10)` repeats it 10 times to produce all **160 samples** ($8.0\ \mu\text{s}$) of the STF.
- **Verification:** Checked in `tests/test_preamble.py` against IEEE Std 802.11a-1999 Annex G, Table G.3 (page 65)—matches to every printed decimal (`0.046+0.046j`, `-0.132+0.002j`, `-0.013-0.079j`, ...).

### 1.3 `generate_ltf()` in `src/ofdm/preamble.py` — Long Training Field *(Concept Guide)*
- **Why LTF turns on ALL 52 subcarriers ($k = -26 \dots +26$, with $0$ at $k=0$):**
  1. **For Task 6 (Channel Estimation):** In Task 6 we need to know how the room/channel distorted **every single one** of the 52 active subcarriers! If a subcarrier were left silent (`0`) during training, we couldn't measure the channel on that subcarrier. Putting $\pm 1$ on all 52 subcarriers (`LTF_VALS`, Equation 8) lets the receiver measure $\widehat{H}[k] = Y[k]/L_k$ on every active subcarrier directly.
  2. **For Task 3 (Exact Timing):** Because odd and non-multiple-of-4 subcarriers ($k = \pm 1, \pm 2, \pm 3, \dots$) are now active, the 64-sample IFFT output `t_ltf` does **not** repeat every 16 samples—it only repeats after a full **64 samples**. That makes `t_ltf` act like a unique 64-sample fingerprint, giving a sharp 1-sample correlation peak!
- **Why LTF has a 32-sample Guard Interval (`GI2`) followed by TWO copies (`T1`, `T2`):**
  - Layout: `[ GI2 (last 32 samples of t_ltf) | T1 (64 samples = t_ltf) | T2 (64 samples = t_ltf) ]` = `32 + 64 + 64 = 160 samples` ($8.0\ \mu\text{s}$).
  - **Why 32 samples for `GI2` (double the normal 16-sample CP)?** First, echoes from the end of the STF fall into the beginning of `GI2` and die out completely before `T1` starts. Second, even if our initial timing estimate is slightly early by up to 16–32 samples, `GI2` protects `T1` from grabbing STF samples!
  - **Why two identical copies `T1` and `T2`?**
    1. Comparing `T1` against `T2` (64 samples apart) gives us **Task 4 (Fine CFO estimation)**.
    2. Averaging `T1` and `T2` during **Task 6 (Channel estimation)** cuts random noise power in half (**3 dB SNR improvement** on our channel estimate!).
- **Line-by-line code walkthrough (`generate_ltf()`):**
  ```python
  X_ltf = subcarriers_to_ifft_bins(LTF_K, LTF_VALS)
  t_ltf_64 = np.fft.ifft(X_ltf)
  gi2 = t_ltf_64[-N_GI2:]
  ltf = np.concatenate([gi2, t_ltf_64, t_ltf_64])
  return (ltf, t_ltf_64)
  ```
  1. `X_ltf = subcarriers_to_ifft_bins(LTF_K, LTF_VALS)`: Places all 53 LTF frequency values (`-26..+26`, with `0` at DC) into a 64-element array (`0..63`), leaving the 11 outer guard subcarriers at `0`.
  2. `t_ltf_64 = np.fft.ifft(X_ltf)`: Mixes those 52 active waves into one 64-sample time-domain waveform ($3.2\ \mu\text{s}$).
  3. `gi2 = t_ltf_64[-N_GI2:]`: Copies the **last 32 samples** of `t_ltf_64` to serve as the double-length cyclic prefix (`GI2`, $1.6\ \mu\text{s}$).
  4. `ltf = np.concatenate([gi2, t_ltf_64, t_ltf_64])`: Glues `[32-sample GI2 | 64-sample T1 | 64-sample T2]` into the 160-sample LTF ($8.0\ \mu\text{s}$). *(Python/NumPy note: `np.concatenate` takes a **single list** `[...]` of arrays as its first argument; without `[...]`, NumPy mistakes the second array for the `axis` integer parameter!)*
  5. Returns both `ltf` (transmitted in the packet) and `t_ltf_64` (kept by the receiver as the 64-sample matched-filter "stencil" for Task 3).
- **Verification:** Checked in `tests/test_preamble.py` against IEEE Std 802.11a-1999 Annex G, Table G.6 (samples 32..35 = `[0.156+0.000j, -0.005-0.120j, 0.040-0.111j, 0.097+0.083j]`) — **PASSED**.

### 1.4 `src/ofdm/channel.py` — Simulating Real-World Wireless Channel Impairments
Before we build any receiver blocks, we need a controllable "virtual air" (`channel.py`) so we can inject exact, known impairments and test each receiver algorithm independently against ground truth.

- **Physical order of impairments from antenna to baseband ADC:**
  1. **Multipath propagation (`apply_multipath`):** Radio waves bounce off walls and arrive as delayed, attenuated echoes before reaching the receiver antenna.
  2. **Unknown arrival time (`apply_timing_offset`):** The receiver turns on before the packet arrives, so the stream starts with idle samples (which become pure noise once AWGN is added) before sample 0 of the STF appears.
  3. **Carrier Frequency Offset (`apply_cfo`):** Because the transmitter and receiver local oscillators never oscillate at *exactly* the same $5\text{ GHz}$ frequency, down-conversion leaves a small residual frequency difference $\Delta f$.
  4. **Thermal Noise (`apply_awgn`):** Receiver front-end electronics add complex white Gaussian noise across the **entire** continuous stream (both idle leading samples and active packet samples).
- **Why does order matter?**
  - Adding `apply_timing_offset` **before** `apply_awgn` ensures the leading idle samples contain realistic receiver noise rather than unnatural exact zeros (otherwise a naive energy detector could cheat by spotting any non-zero sample!).
  - Passing `signal_power` explicitly to `apply_awgn` prevents the idle zeros from diluting the measured packet power and artificially shrinking the noise floor.

#### `apply_timing_offset(signal, leading_zeros=0, trailing_zeros=0)` *(Implemented & Verified)*
- Prepends `leading_zeros` and appends `trailing_zeros` complex zeros (`0.0 + 0.0j`) around the packet, shifting the true packet start index from `0` to `leading_zeros`.
- Raises `ValueError` if either pad count is negative.

#### `apply_cfo(signal, cfo_hz, fs=FS)` *(Implemented & Verified)*
- **Where does CFO come from in hardware?** A typical crystal oscillator has a tolerance of $\pm 20\text{ ppm}$ (parts per million). At $5.2\text{ GHz}$, a $\pm 20\text{ ppm}$ mismatch between TX and RX crystals creates up to:
  $$|\Delta f| \approx 40 \times 10^{-6} \times 5.2\text{ GHz} = 208\text{ kHz}$$
  — which is a large fraction of the $312.5\text{ kHz}$ subcarrier spacing! Without CFO correction, subcarriers lose orthogonality and bleed into one another (**Inter-Carrier Interference, ICI**).
- **Exact baseband equation (CIE 478 Section 4.2 sign convention):**
  $$r[n] = s[n] \, e^{j 2\pi \Delta f n / f_s}, \quad n = 0, 1, \dots, N-1$$
  - Each sample $n$ is rotated in phase by $\theta[n] = 2\pi \Delta f \frac{n}{f_s}$ radians.
  - Because $|e^{j\theta[n]}| = 1$, CFO does **not** change sample amplitudes (`|r[n]| == |s[n]|`)—it spins the I/Q constellation continuously in time.
  - A positive `cfo_hz` ($\Delta f > 0$) spins counter-clockwise; applying `-cfo_hz` spins clockwise by the exact same rate, ideally canceling the offset.
- **Line-by-line code walkthrough:**
  ```python
  sig = np.asarray(signal, dtype=np.complex128)
  n = np.arange(len(sig), dtype=np.float64)
  phasor = np.exp(1j * 2.0 * np.pi * cfo_hz * n / fs)
  return sig * phasor
  ```
  - Checking with STF delayed autocorrelation ($N=16$): $r[n+16]r^*[n] = |s[n]|^2 e^{j 2\pi \Delta f \cdot 16 / f_s}$, so `np.angle(sum)` recovers the exact signed $\Delta f$!

#### `apply_multipath()` & `apply_awgn()` *(Implemented & Verified)*
1. **`apply_multipath(signal, channel_taps)`:**
   - Models the indoor radio channel as a discrete-time FIR filter $h = [h_0, h_1, \dots, h_{K-1}]$ where tap index $m$ represents an echo arriving $m \cdot T_s = m \cdot 50\text{ ns}$ later with complex gain $h_m$.
   - Use **linear convolution** (`np.convolve(sig, h, mode="full")`) so the output has length `len(sig) + len(h) - 1` and preserves the trailing delay-spread tail. Guard against empty `channel_taps` with `ValueError`.
2. **`apply_awgn(signal, snr_db, rng=None, signal_power=None)`:**
   - Given target $\text{SNR}_{\text{dB}}$, convert to linear ratio $\gamma = 10^{\text{SNR}_{\text{dB}}/10}$ and compute total complex noise variance $\sigma_w^2 = P_{\text{sig}} / \gamma$.
   - Because a complex noise sample $w[n] = w_I[n] + j w_Q[n]$ splits its power **equally** between the In-phase ($I$) and Quadrature ($Q$) branches ($\mathbb{E}[|w[n]|^2] = \mathbb{E}[w_I^2] + \mathbb{E}[w_Q^2] = \sigma_w^2$), each real Gaussian component must have standard deviation:
     $$\sigma = \sqrt{\frac{\sigma_w^2}{2}}$$
   - Always accept an optional `np.random.Generator` (`rng`) so tests and BER simulations are 100% reproducible, and use `signal_power` when the signal contains leading/trailing zero padding!
- **Verification:** All 4 channel unit tests in `tests/test_channel.py` (`apply_timing_offset`, `apply_cfo`, `apply_multipath`, `apply_awgn`) — **PASSED (`4/4`)**.

#### Additional Channel Utilities & SNR Conversions *(Additive Enhancements)*
- **`apply_gain(signal, gain)`:** Non-negative real amplitude scaling (path loss), useful for the optional **AGC bonus** and **Phase III** fixed-point overflow/underflow tests. *(Important: when chaining `apply_gain` before `apply_timing_offset` and `apply_awgn`, compute `signal_power` **after** `apply_gain` and **before** zero padding so `snr_db` stays accurate!)*
- **Optional `phase_rad=0.0` in `apply_cfo()`:** Models arbitrary initial carrier phase offset $\phi_0$ ($e^{j(2\pi \Delta f n / f_s + \phi_0)}$).
- **`generate_rayleigh_taps(num_taps, rms_delay_ns, fs=FS, rng=None, normalize_energy=False)` *(Phase 2 Helper)*:** Generates random complex Gaussian FIR taps with an exponential Power Delay Profile $E[|h[l]|^2] \propto e^{-l T_s / \tau_{\text{rms}}}$. Keeping `normalize_energy=False` preserves true Rayleigh fading statistics ($E[\sum |h|^2] = 1$); setting `True` normalizes each realization to exact unit energy (`sum |h|^2 = 1`).
- **Stricter input/edge-case validation:** 1D rank checks, rejecting `bool`/`float` padding counts, finite-value checks, empty-signal safety in `apply_multipath()`/`apply_awgn()`, integer seed support in `apply_awgn()`, and safe zero-energy passthrough when `signal_power=None`.
- **SNR Conversion Cheat Sheet (time-domain vs. subcarrier vs. $E_b/N_0$):**
  - Time-domain baseband SNR (`apply_awgn`): $\text{SNR}_{\text{TD}} = P_{\text{sig}} / P_{\text{noise}}$ over the $20\text{ MHz}$ sampled stream.
  - Active-subcarrier SNR (after CP removal & 64-pt FFT, discarding 12 null bins): $\text{SNR}_{\text{subcarrier}} = \frac{64}{52}\,\text{SNR}_{\text{TD}}$ ($+0.90\text{ dB}$).
  - Information-bit $E_b/N_0$ (accounting for 16-sample CP, 4 pilots, $k_{\text{mod}}$ bits/subcarrier, and code rate $R$): $\frac{E_b}{N_0} = \frac{80}{48 \cdot k_{\text{mod}} \cdot R}\,\text{SNR}_{\text{TD}}$.
- **Verification:** Extended `tests/test_channel.py` — **PASSED (`8/8`, `20/20` Milestone 1 / `29/29` full suite)**.

### 1.5 `src/ofdm/coding.py` — `SIGNAL` Header, Scrambler, Convolutional Coding & Interleaving

Think of an IEEE 802.11a packet on the air as four back-to-back sections:

```text
[  STF  |  LTF  |  SIGNAL (1 OFDM sym)  |  DATA (N_SYM OFDM syms)  ]
  sync    ch est     "shipping label"           actual payload
```

Before jumping into the functions, here is how those four sections differ:

| Frame Section | Scrambled? | Coded (FEC)? | Modulation |
|---|---|---|---|
| **STF** ($160$ samples, $8\ \mu\text{s}$) | No | No (fixed training waveform) | Fixed 12 subcarriers |
| **LTF** ($160$ samples, $8\ \mu\text{s}$) | No | No (fixed training waveform) | Fixed 52 subcarriers |
| **SIGNAL** ($80$ samples, $4\ \mu\text{s}$) | **No** | Yes ($R = 1/2$, unpunctured) | Always **BPSK** |
| **DATA** ($N_{\text{SYM}} \times 80$ samples) | **Yes** | Yes ($R = 1/2, 2/3,$ or $3/4$) | BPSK / QPSK / 16-QAM / 64-QAM |

#### How the Receiver Decodes Each Section on Its Own (and Why `SIGNAL` and `DATA` Can Use Different Modulations)
Each section unlocks the exact information needed for the next section, like unlocking doors in order:
1. **STF alone** (time domain only): detects packet arrival, sets AGC gain, and estimates/fixes **coarse CFO**.
2. **LTF alone** (time + frequency domain): finds the **exact 1-sample packet boundary**, estimates/fixes **fine residual CFO**, and measures the **channel estimate $\widehat{H}[k] = Y[k]/L_k$** on all 52 active subcarriers.
3. **SIGNAL alone** (1 OFDM symbol = 24 uncoded bits): removes CP $\rightarrow$ 64-pt FFT $\rightarrow$ equalizes with $\widehat{H}[k]$ $\rightarrow$ BPSK demaps $\rightarrow$ deinterleaves $\rightarrow$ **Viterbi-decodes just this 1 symbol**. Because `SIGNAL` ends with 6 zero tail bits, Viterbi terminates cleanly right there and hands you `RATE` and `LENGTH` immediately.
4. **DATA** ($N_{\text{SYM}}$ OFDM symbols): now knowing `RATE` and `LENGTH`, the receiver knows which constellation to demap, which depuncturing pattern to use, and how many symbols to collect before Viterbi-decoding and descrambling.

How can `SIGNAL` use BPSK $R=1/2$ while `DATA` uses, say, 16-QAM $R=3/4$ in the very same packet? Because **every OFDM symbol has the exact same 80-sample ($4.0\ \mu\text{s}$) time-domain shape** (48 data subcarriers + 4 pilots $\rightarrow$ 64-pt IFFT $\rightarrow$ 16-sample CP) and the **exact same average transmit power** (normalized by $K_{\text{MOD}}$). The transmitter simply builds the 80-sample `SIGNAL` symbol and the $N_{\text{SYM}} \times 80$-sample `DATA` symbols separately and concatenates them in time.

---

#### 1. `build_signal_bits(rate_mbps, length_bytes)` *(Implemented & Verified)*
When the receiver finishes `STF` + `LTF`, it has timing, CFO, and $\widehat{H}[k]$—but it still doesn't know what modulation/rate the payload uses or how many bytes long it is. `SIGNAL` is a universal 24-bit "shipping label" sent unscrambled at the most robust mode (BPSK $R=1/2 \rightarrow 48$ coded bits $\rightarrow$ 1 OFDM symbol):

| Bits | Field | Why It Exists |
|---|---|---|
| `0..3` | `RATE` (`R1..R4`) | 4-bit code identifying the payload's modulation and coding rate (IEEE Table 80). |
| `4` | `Reserved` | Fixed to `0` (reserved for future extensions). |
| `5..16` | `LENGTH` | 12-bit payload size in octets (`1..4095`), **LSB first** so serial hardware can shift bits directly into a counter. |
| `17` | `Parity` | **Even parity** over `bits[0:17]` (`sum(bits[:17]) % 2`). If decoded `SIGNAL` fails parity (or shows an invalid `RATE`), the receiver immediately rejects a corrupted header. |
| `18..23` | `SIGNAL TAIL` | **6 literal zeros.** Forces the $K=7$ convolutional encoder back to state `000000` at the end of `SIGNAL` so Viterbi can decode `SIGNAL` immediately before `DATA` arrives. |

---

#### 2. `scramble(bits, init_state=0b1011101)` *(Implemented & Verified)*
- **Why scramble `DATA`?** Raw payloads often contain long runs of identical `0`s or `1`s (empty buffers, padding, headers). Feeding identical bits across many OFDM subcarriers makes them line up in phase inside the IFFT, creating huge time-domain amplitude spikes (**high PAPR** — Peak-to-Average Power Ratio) that clip power amplifiers and cause spectral regrowth. Scrambling whitens the bit stream into balanced, pseudo-random `0`/`1` transitions.
- **What does the equation $S(x) = x^7 + x^4 + 1$ represent?**
  It is a polynomial over **$\text{GF}(2)$** (binary arithmetic where $+$ means XOR $\oplus$, and $+1 \equiv -1$). In digital hardware, **$x^k$ means "a delay of $k$ clock cycles"**—that is, flip-flop stage $X_k$ of a shift register:
  - $x^7 \rightarrow$ stage $X_7$ (`reg[0]`, 7 cycles old)
  - $x^4 \rightarrow$ stage $X_4$ (`reg[3]`, 4 cycles old)
  - $1 = x^0 \rightarrow$ the new feedback **keystream bit** `ks` computed right now

  Setting $x^7 + x^4 + 1 = 0 \pmod 2$ gives **`ks = X7 ^ X4`**, which is literally the hardware circuit diagram:
  ```text
        ┌──────────────────────────────────────────┐
        │                                          │
        ▼                                         (⊕) ──► ks ──► (⊕) ──► scrambled_bit
    ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┐            ▲
    │  X1  │  X2  │  X3  │  X4  │  X5  │  X6  │  X7  │         raw_bit
    └──────┴──────┴──────┴──────┴──────┴──────┴──────┘
                            │                    │
                            └────────────────────┘
                                 (taps at 4 & 7)
  ```
- **Why only $X_7$ and $X_4$, what is the 127 period, and what does `init_state` do?**
  - A 7-bit register has $2^7 = 128$ possible bit patterns. Pattern `0000000` is a **dead trap** ($0 \oplus 0 = 0$ forever), leaving **$2^7 - 1 = 127$** usable non-zero states.
  - Not all tap combinations visit all 127 states—arbitrary polynomials can split into tiny 7- or 21-bit loops. **$x^7 + x^4 + 1$ is a *primitive polynomial* of degree 7 over $\text{GF}(2)$**, mathematically guaranteed to walk through **every single one of the 127 non-zero states in one cycle** (a Maximum-Length Sequence / m-sequence) before repeating. IEEE chose this particular primitive polynomial because it is a **trinomial** requiring only two taps (a single 2-input XOR gate).
  - **`init_state`** (`1..127`) simply picks **where on that 127-step circular wheel** the transmitter starts for this packet. (Annex G fixes `init_state = 0b1011101 = 93` for deterministic test vectors.)
- **What are keystream bits, and why is `scramble()` self-inverse?**
  - The **keystream** $k[0], k[1], \dots$ is the raw sequence of `ks` bits produced by the LFSR before touching any data—a deterministic flip mask (`0` keeps `raw[i]`, `1` flips `raw[i]`).
  - Because the feedback `reg = reg[1:] + [ks]` depends **only** on `init_state` and **never** on the input `bit`, this is an **additive (frame-synchronous) scrambler**:
    $$c[i] = b[i] \oplus k[i] \implies c[i] \oplus k[i] = (b[i] \oplus k[i]) \oplus k[i] = b[i]$$
    Calling `scramble()` a second time with the same seed recovers the original bits with **zero error propagation** (one channel bit error flips only one descrambled bit).

---

#### 3. `prepare_data_bits(psdu_bytes, rate_mbps, scrambler_seed=0b1011101)` *(Implemented & Verified)*
`SERVICE`, `PSDU`, `TAIL`, and `PAD` are **all part of `DATA`** (not `SIGNAL`), packed in one continuous bit array:

```text
Index:  0        15 16                   16+8L-1   16+8L   16+8L+5  16+8L+6     N_DATA-1
       ┌───────────┬─────────────────────────────┬────────────────┬─────────────────────┐
       │  SERVICE  │            PSDU             │      TAIL      │         PAD         │
       │  (16 b)   │     (8*LENGTH bits)         │    (6 bits)    │     (N_PAD bits)    │
       └───────────┴─────────────────────────────┴────────────────┴─────────────────────┘
         scrambled            scrambled             forced to 0          scrambled
        (exposes seed)     (your real data!)       (flushes FEC)     (fills last symbol)
```

- **Why each field exists:**
  1. **`SERVICE` (16 zero bits):** The first 7 zeros get XORed with `k[0..6]`, giving $0 \oplus k[i] = k[i]$—which **directly exposes the first 7 keystream bits** so the receiver can reconstruct the transmitter's LFSR state and sync its descrambler! (Bits `7..15` are reserved zeros.)
  2. **`PSDU` ($8 \cdot \text{LENGTH}$ bits):** Your payload octets unpacked LSB-first per byte.
  3. **`TAIL` (6 zero bits):** Flushes the $K=7$ convolutional encoder's 6-bit shift register back to `000000` right after the payload.
  4. **`PAD` ($N_{\text{PAD}}$ zero bits before scrambling):** Fills out the remaining slots so the transmission uses an exact integer number of OFDM symbols.
- **What every symbol in the framing equations means:**
  - $N_{\text{CBPS}} = 48 \cdot N_{\text{BPSC}}$: coded bits per OFDM symbol ($48$ data subcarriers $\times$ bits/subcarrier $N_{\text{BPSC}} \in \{1, 2, 4, 6\}$).
  - $N_{\text{DBPS}} = N_{\text{CBPS}} \cdot R$: uncoded **Data Bits Per Symbol** after accounting for coding rate $R \in \{1/2, 2/3, 3/4\}$.
  - $N_{\text{SYM}} = \left\lceil \frac{16 + 8 \cdot \text{LENGTH} + 6}{N_{\text{DBPS}}} \right\rceil$: rounds the mandatory bits (`16` SERVICE + `8*LENGTH` PSDU + `6` TAIL) **up** to whole OFDM symbols (since you cannot transmit a fraction of an OFDM symbol).
  - $N_{\text{DATA}} = N_{\text{SYM}} \cdot N_{\text{DBPS}}$ and $N_{\text{PAD}} = N_{\text{DATA}} - (16 + 8\cdot\text{LENGTH} + 6)$: appends $N_{\text{PAD}}$ zeros **before** scrambling so the leftover filler slots become random-looking `0`/`1` bits (keeping normal power and low PAPR on the last symbol).
- **One continuous scramble, zero lost data, and how the receiver splits the fields:**
  - We run `scramble()` **once** continuously across `[SERVICE | PSDU | TAIL | PAD]` (never resetting the LFSR between fields) so the receiver's descrambler can lock onto `SERVICE[0..6]` and tick straight into `PSDU`.
  - Scrambling is strictly 1-to-1 (`scrambled[i] = raw[i] ^ k[i]`)—bits never shift or mix across indices. So overwriting **only** `scrambled[16+8*LENGTH : 16+8*LENGTH+6] = 0` after scrambling touches **zero** payload bits (it only resets the 6 dummy `TAIL` flush bits right *after* `PSDU` per Clause 17.3.5.2).
  - At the receiver, `SIGNAL` already gave `LENGTH` and `RATE`, so the receiver splits the Viterbi-decoded `rx_bits` purely by **exact index counting**: `rx_bits[0:16]` is `SERVICE`, `rx_bits[16 : 16+8*LENGTH]` is `PSDU`, `rx_bits[16+8*LENGTH : +6]` is `TAIL` (discarded), and the rest is `PAD` (discarded).

##### Worked Example (Annex G: $36\text{ Mbit/s}$, $100$-byte PSDU)
1. **Rate parameters (Table 78):** $36\text{ Mbit/s}$ uses **16-QAM** ($N_{\text{BPSC}} = 4$) and $R = 3/4$:
   $$N_{\text{CBPS}} = 48 \times 4 = 192\text{ coded bits/sym}, \qquad N_{\text{DBPS}} = 192 \times \frac{3}{4} = 144\text{ data bits/sym}$$
   *(Check: $144\text{ bits} / 4\ \mu\text{s} = 36\text{ Mbit/s}$.)*
2. **Mandatory bits:** $16\text{ (SERVICE)} + 8 \times 100\text{ (PSDU)} + 6\text{ (TAIL)} = 822$ bits.
3. **OFDM symbols (`Eq. 11`):** $N_{\text{SYM}} = \lceil 822 / 144 \rceil = \lceil 5.7083\dots \rceil = \mathbf{6}$ symbols (5 symbols hold only $720 < 822$ bits).
4. **Total bits & padding (`Eqs. 12–13`):** $N_{\text{DATA}} = 6 \times 144 = \mathbf{864}$ bits $\implies N_{\text{PAD}} = 864 - 822 = \mathbf{42}$ pad bits.
5. **Buffer layout:** `raw[0:16]` = `0` (`SERVICE`), `raw[16:816]` = 100 PSDU bytes LSB-first, `raw[816:822]` = `0` (`TAIL`), `raw[822:864]` = `0` (`PAD`). Scramble all 864 bits in one pass, then set `scrambled[816:822] = 0`. Downstream, `convolutional_encode(..., "3/4")` maps $864 \xrightarrow{\times 4/3} 1152 = 6 \times 192$ coded bits—an exact multiple of $N_{\text{CBPS}}$.

---

#### 4. `convolutional_encode(bits, coding_rate="1/2")` *(Implemented & Verified)*
- **Why we use it:** Noise and multipath fades flip received bits. Convolutional coding adds structured memory across consecutive bits so the receiver's **Viterbi decoder** can trace the most likely path and correct isolated errors.
- **How the $K=7$, $R=1/2$ mother encoder works (Clause 17.3.5.5, Fig. 114):**
  - Constraint length $K = 7$ means each output pair $(A, B)$ depends on the current input bit `b` **plus the 6 previous input bits** stored in `reg = [0, 0, 0, 0, 0, 0]` (that's why `TAIL` is 6 zeros!).
  - Generator polynomials (in octal):
    - $g_0 = 133_8 = [1, 0, 1, 1, 0, 1, 1] \rightarrow$ output bit $A$
    - $g_1 = 171_8 = [1, 1, 1, 1, 0, 0, 1] \rightarrow$ output bit $B$
  - For each bit `b`: `window = [b] + reg`, compute `a = sum(window * g0) % 2` and `b_out = sum(window * g1) % 2`, emit `[a, b_out]`, then shift `reg = [b] + reg[:-1]`.
  - *Quick hand trace for `[1, 0, 1]`:* raw $R=1/2$ emits `[1, 1, 0, 1, 0, 0]` ($3\text{ in} \rightarrow 6\text{ out}$); at $R=3/4$, dropping `B1` and `A2` leaves `[1, 1, 0, 0]` ($3\text{ in} \rightarrow 4\text{ out}$).
- **Puncturing (Figure 115):** Instead of building three separate encoders/decoders, 802.11a always runs the $R=1/2$ encoder and drops ("punctures") specific bits:
  - `"1/2"`: keep all `[A, B]` ($2$ out per $1$ in).
  - `"2/3"`: per 4 mother bits `[A0, B0, A1, B1]`, keep `[A0, B0, A1]` and omit `B1` ($3$ out per $2$ in; e.g., $12\text{ in} \rightarrow 24\text{ mother} \rightarrow \mathbf{18}$ punctured bits).
  - `"3/4"`: per 6 mother bits `[A0, B0, A1, B1, A2, B2]`, keep indices `(idx % 6) in (0, 1, 2, 5)` (`[A0, B0, A1, B2]`) and omit `B1, A2` ($4$ out per $3$ in). Applying `(idx % 6) in (0, 1, 2, 5)` handles any length cleanly without risking an off-by-one trailing fallback.

---

#### 5. `interleave(bits, n_bpsc, n_cbps)` *(Implemented & Verified)*
- **Why interleave?** Viterbi fixes isolated errors easily, but fails on **burst errors** when a narrowband multipath notch fades 1–2 adjacent subcarriers. Interleaving shuffles each `n_cbps`-bit OFDM symbol independently in two steps:
  1. **First permutation (Eq. 15 — frequency spreading):**
     $$i = \left\lfloor \frac{N_{\text{CBPS}}}{16} \right\rfloor (k \bmod 16) + \left\lfloor \frac{k}{16} \right\rfloor, \qquad \text{after1}[i] = \text{block}[k]$$
     Spreads adjacent coded bits `k` across 16 widely separated subcarriers.
  2. **Second permutation (Eqs. 16–17 — MSB/LSB alternation):**
     $$s = \max\!\left(\left\lfloor \frac{N_{\text{BPSC}}}{2} \right\rfloor, 1\right), \qquad j = s \left\lfloor \frac{i}{s} \right\rfloor + \left(i + N_{\text{CBPS}} - \left\lfloor \frac{16 \cdot i}{N_{\text{CBPS}}} \right\rfloor\right) \bmod s, \qquad \text{after2}[j] = \text{after1}[i]$$
     In 16-QAM ($s=2$) and 64-QAM ($s=3$), swaps bits inside each $s$-bit group on alternating subcarriers so coded bits alternate between high-reliability MSBs and low-reliability LSBs. (For BPSK/QPSK, $s=1$, so step 2 is a no-op.)
- **Two implementation lessons verified during unit testing:**
  1. **Source-to-destination direction:** `k` is the source index and `i` is the destination (`after1[i] = block[k]`, then `after2[j] = after1[i]`); swapping them implements the *deinterleaver* instead.
  2. **Never mutate `np.asarray` in place:** When `bits` is already a `uint8` NumPy array, `np.asarray(bits, dtype=np.uint8)` returns a **view** of the caller's memory—not a copy! Writing back into `in_bits` silently corrupted the caller's buffer on subsequent calls. Always allocate a fresh `out = np.empty_like(in_bits)` and return `out`.
- **Verification (`tests/test_coding.py`):** All **5/5** tests (`SIGNAL` Table G.7, scrambler Table G.15, `DATA` framing Tables G.16–G.17, convolutional encoder Tables G.8 & G.18 + $R=2/3$ length check, and interleaver Tables G.9 & G.21) — **PASSED (`12/12` full suite)**.

---

### 1.6 `src/ofdm/tx.py` — Constellation Mapping, Pilot Insertion, IFFT/CP & Full Packet Assembly

Now that `coding.py` outputs coded, interleaved bit blocks, `tx.py` converts those bits into complex frequency-domain points, adds pilot tracking subcarriers, transforms each OFDM symbol to the time domain via 64-point IFFT + Cyclic Prefix, and glues the complete PPDU packet together.

#### 1. `map_bits_to_symbols(bits, modulation)` — Gray Coding & Power Normalization
- **Why Gray coding?** Adjacent points on the constellation grid differ by **only 1 bit** (e.g., along each 16-QAM axis: `00 -> -3`, `01 -> -1`, `11 -> +1`, `10 -> +3`). If channel noise pushes a received point just over a decision boundary into a neighbor, only **1 bit** flips instead of 2 or 3.
- **Why QPSK doesn't need its own table:** QPSK is literally two independent BPSK axes (`b0` on $I$, `b1` on $Q$), so `tx.py` reuses `_BPSK_MAP = {(0,): -1.0, (1,): +1.0}` for both $I$ and $Q$.
- **Why $K_{\text{MOD}}$?** Without scaling, 16-QAM points on $\{\pm 1, \pm 3\}$ have average power $10$, and 64-QAM points on $\{\pm 1, \pm 3, \pm 5, \pm 7\}$ have average power $42$. Multiplying by $K_{\text{MOD}} \in \{1, 1/\sqrt{2}, 1/\sqrt{10}, 1/\sqrt{42}\}$ scales **every modulation to exact unit average power $\mathbb{E}[|d|^2] = 1.0$**, so switching from BPSK (`SIGNAL`) to 16-QAM/64-QAM (`DATA`) never changes the transmitter's output power level.

#### 2. `modulate_ofdm_symbol(data_syms, symbol_index)` — Pilots, 64-pt IFFT & CP
- **Why 4 BPSK pilots at $k \in \{-21, -7, +7, +21\}$?** Even after coarse + fine CFO correction, a tiny residual frequency error or oscillator phase drift slowly spins the constellation from symbol to symbol. Placing 4 known BPSK pilots (`PILOT_BASE = [1, 1, 1, -1]`) in every symbol lets the receiver track and cancel that phase rotation on every symbol.
- **Why multiply by `PILOT_POLARITY_SEQ` ($p_n$)?** If pilots stayed fixed forever, they would create steady periodic spectral lines and increase PAPR. Multiplying by the 127-element pseudo-binary sequence $p_n$ (`symbol_index = 0` for `SIGNAL`, `1..N_SYM` for `DATA`; notice $p_4 = -1$ flips `DATA 4`'s pilots) breaks up those spectral lines while keeping every pilot 100% known to the receiver.
- **Pipeline:** `subcarriers_to_ifft_bins()` places the 48 data symbols + 4 pilots into bins `0..63` (leaving DC `k=0` and outer guards `0`), `np.fft.ifft()` transforms to 64 time samples, and `np.concatenate([time_64[-16:], time_64])` prepends the 16-sample Cyclic Prefix $\rightarrow$ **80 samples ($4.0\ \mu\text{s}$)**.

#### 3. `generate_packet(psdu_bytes, rate_mbps, scrambler_seed=0b1011101)` — Full PPDU Assembly
Chains the full Milestone 1 transmitter in two parallel bit-to-symbol paths and concatenates them in time:
1. `preamble = generate_preamble()` $\rightarrow$ `320` samples (`STF` + `LTF`).
2. `SIGNAL` (`symbol_index=0`, always BPSK $R=1/2$, unscrambled) $\rightarrow$ `80` samples.
3. `DATA` (`symbol_index = 1..N_SYM`, using `RATE_PARAMS[rate_mbps]`) $\rightarrow$ `N_SYM * 80` samples:
   ```python
   data_ofdm_syms = [
       modulate_ofdm_symbol(data_syms[m * 48 : (m + 1) * 48], symbol_index=m + 1)
       for m in range(len(data_syms) // 48)
   ]
   frame = np.concatenate([preamble, signal_sym] + data_ofdm_syms)
   ```
   - The list comprehension slices `data_syms` into `48`-subcarrier chunks (`0:48`, `48:96`, ...) and assigns `symbol_index = m + 1` (because `symbol_index = 0` was already used by `SIGNAL`).
   - `[preamble, signal_sym] + data_ofdm_syms` uses Python **list concatenation (`+`)** to flatten `[preamble, signal_sym]` and `[data_0, data_1, ...]` into **one flat list of 1D arrays** for `np.concatenate(...)` (without `+`, putting `data_ofdm_syms` inside `[...]` would create a nested list of arrays!).

#### 4. IEEE Std 802.11a-1999 Annex G Erratum Note
During verification against `802.11a.pdf`, we caught a famous erratum in the 1999 standard: **Tables G.15–G.22** use `scrambler_seed = 0b1011101` (`93`), whereas **Table G.24** ("The entire packet") was published using `scrambler_seed = 0b1111111` (`127`). Moreover, Annex G applies an informative $w_T(k)=0.5$ edge taper at sample indices `0` and `80` (`1`-sample overlap), whereas our normative rectangular pulse window (`Clause 17.3.2.4`) uses $1.0$ everywhere—so interior samples (`1..79` of every symbol) match Table G.12 and Table G.24 to all 3 published decimal digits!
- **Verification (`tests/test_tx.py`):** All **4/4** tests (`BPSK/QPSK/16-QAM/64-QAM` exhaustive constellations & unit power, Annex G Tables G.10–G.12 & G.22–G.24, plus all 8 rates `6..54 Mbps`) — **PASSED (`16/16` Milestone 1 complete)**.

---

## 2. Milestone 2 — Synchronization Front-End (`src/ofdm/sync.py`)

### 2.1 STF-Based Packet Detection (`stf_autocorrelation` & `detect_packet`)

#### Why Can't We Just Measure Received Energy?
In a noisy wireless channel, simply checking $|r[n]|^2 > \text{threshold}$ fails for two reasons:
1. Signal power varies hugely with distance/path loss (before AGC settles).
2. A burst of loud interference has high energy even though it isn't an 802.11a packet.

Instead, we exploit the **hidden signature** of the STF: its 10 identical $N = 16$-sample repetitions. Comparing the received stream to a 16-sample-delayed copy of itself cancels amplitude scaling and stays immune to CFO!

#### Step 1 (`stf_autocorrelation`): Delayed Autocorrelation & Safe Normalization
- **Pairwise conjugate product (`prod = r[lag:] * np.conj(r[:-lag])`):** Multiplies $r[d + n + 16] \cdot r^*[d + n]$. Under a carrier frequency offset $\Delta f$, $r[k] = s[k] e^{j 2\pi \Delta f k / f_s}$, so:
  $$r[d + n + 16]\,r^*[d + n] = |s[d + n]|^2 \, e^{+j 2\pi \Delta f \cdot 16 / f_s}$$
  Every term inside the window rotates by the **exact same constant phase**, so $|P(d)|$ does not shrink under CFO—and $\arg(P(d))$ directly gives us the coarse CFO in Task 2!
- **Why `np.convolve(..., np.ones(L), mode="valid")` instead of `cumsum`?** Subtracting two running `cumsum` values after a large packet followed by zeros can leave tiny floating-point dust (`~1e-16`), whereas `np.convolve` sums only the $L$ samples inside the window directly.
- **Zero/low-energy guard (`valid = (e1 > energy_eps) & (e2 > energy_eps)`):** Without this check, leading zeros give $0 / 0 = \text{NaN}$, or tiny float residuals blow up $M(d)$. Checking **both** $E_1(d)$ and $E_2(d)$ keeps idle silence strictly at $M(d) = 0.0$, and `np.clip(metric, 0.0, 1.0)` prevents `1.0000000000000002` rounding artifacts.

#### Step 2 (`detect_packet`): Plateau Geometry, Null Distribution & Parameter Choice
- **Plateau width ($145 - L$):** Because the STF is 160 samples long and each window comparison spans $L + N$ samples, both windows sit entirely inside the STF for $160 - N - L + 1 = 145 - L$ samples ($113$ samples for $L = 32$).
- **Pure-noise distribution ($\text{Beta}(1, L - 1)$):** Under pure complex AWGN, $M(d)$ has mean $1/L$ ($0.03125$ for $L=32$) and exact single-sample tail $P(M(d) \ge \gamma \mid H_0) = (1 - \gamma)^{L-1}$.
- **Noisy signal height:** On the STF plateau, $\mathbb{E}[M(d) \mid H_1] \approx \left(\frac{\text{SNR}}{\text{SNR} + 1}\right)^2$ ($\approx 0.83$ at $10\text{ dB}$, $\approx 0.58$ at $5\text{ dB}$, $\approx 0.25$ at $0\text{ dB}$).
- **Why we chose `(L = 32, gamma = 0.40, min_plateau = 16)`:**
  - **$L = 32$:** Cuts single-sample $P_{FA}$ by $>3500\times$ vs. $L = 16$ while keeping a 113-sample plateau and strong $2\text{ dB}$ sensitivity ($84.5\%$ vs. $64.5\%$ for $L=64$).
  - **$\gamma = 0.40$:** Much better low-SNR detection than $\gamma = 0.50$ ($84.5\%$ vs. $21.5\%$ at $2\text{ dB}$ SNR) while still giving $0$ observed false alarms across $2,000$ noise-only frames.
  - **`min_plateau = 16`:** Confirms a real plateau (rejecting short interference spikes), crushes false alarms even under stress thresholds, and completes ~47 samples into the STF—leaving **~113 STF samples** before LTF begins for coarse CFO estimation.
- **Verification (`tests/test_sync.py`):** All **5/5** tests (zero/low-energy guard, CFO invariance, short-burst rejection, AWGN SNR progression, 200-frame noise-only $P_{FA} = 0$, and $L/\gamma/K$ parameter sweeps) — **PASSED (`21/21` full suite)**.

---

### 2.2 Coarse CFO Estimation & NCO Compensation (`estimate_coarse_cfo` & `compensate_cfo`)

#### Why Reusing `P(d)` from Task 1 Works for Free
In `stf_autocorrelation()`, we already computed:
$$P(d) = \sum_{n=0}^{L-1} r[d + n + 16]\,r^*[d + n]$$
On the clean STF plateau, $s[d + n + 16] = s[d + n]$, so every term in the sum shares the **exact same phase rotation**:
$$P(d) = e^{+j 2\pi \Delta f \cdot 16 / f_s} \sum_{n=0}^{L-1} |s[d + n]|^2$$
Because $\sum |s|^2$ is strictly real and positive, the signal waveform disappears from the angle—**only the CFO remains**:
$$\widehat{\Delta f}_{\text{coarse}} = \frac{f_s}{2\pi \cdot 16} \arg(P_{\text{acc}})$$
Reusing `p` from Task 1 means **zero extra conjugate multipliers**—just reading `p`, summing a short slice, and calling `np.angle()`.

#### Why `offset = 32` and `avg_len = 32` (and What Happens at `avg_len >= 64`)
1. **`offset = 32` skips the rising edge:** `detect_packet()` triggers on the rising edge into the STF (typically ~15 samples *before* $d_0$ at $10\text{ dB}$ SNR). Jumping ahead by `32` samples moves the evaluation slice squarely onto the clean STF plateau.
2. **`avg_len = 32` averages out noise without extra multipliers:** Summing `p[start_idx + 32 : start_idx + 64]` coherently averages 32 overlapping 32-sample windows using only additions. At $10\text{ dB}$ SNR, this drops estimation RMSE from **$8.03\text{ kHz}$** (`avg_len=1`) down to **$5.40\text{ kHz}$** (`avg_len=32`).
3. **Why not `avg_len = 64` or `96`?** At low SNR ($0\text{–}2\text{ dB}$), `detect_packet()` occasionally triggers *late* inside the STF. If `avg_len` is too large, `start_idx + offset + avg_len` runs past sample $d_0 + 160$ into **LTF $\text{GI}_2$** (which does *not* repeat every 16 samples!), making `2 dB` RMSE jump from $25.30\text{ kHz}$ (`avg_len=32`) up to $59.10\text{ kHz}$ (`avg_len=96`). `avg_len = 32` keeps a **49-sample late-trigger safety margin** while comfortably beating Task 4's $\pm 156.25\text{ kHz}$ fine-CFO handoff limit.

#### What Happens Outside $\pm 625\text{ kHz}$ (Phase Wrap-Around)
Because `np.angle()` only reports angles in $(-\pi, \pi]$:
$$|\Delta f| \le \frac{f_s}{2 \cdot 16} = \frac{20\text{ MHz}}{32} = 625\text{ kHz}$$
If the true CFO is **$+700\text{ kHz}$**, the 16-sample phase advance is $+2\pi (700/1250) = +1.12\pi$, which wraps around $-\pi$ to **$-0.88\pi \rightarrow -550\text{ kHz}$**!
- After compensating with $-550\text{ kHz}$, the residual CFO is $700 - (-550) = +1,250\text{ kHz}$.
- Because $1,250\text{ kHz} = 4 \times 312.5\text{ kHz}$ (exact 4-subcarrier shift!), a 16-sample STF repetition sees a full $2\pi$ rotation and thinks the residual is $0\text{ Hz}$—but the actual complex waveform spins at $+1,250\text{ kHz}$ ($+40\pi$ radians across the 320-sample preamble), which destroys LTF correlation and OFDM orthogonality! That is why staying within $\pm 625\text{ kHz}$ ($\approx \pm 108\text{ ppm}$ at $5.8\text{ GHz}$, far wider than IEEE 802.11a's $\pm 20\text{ ppm}$ crystal spec) is essential.

#### How `compensate_cfo()` Unwinds the Spin
Every received sample $r[n]$ was spun forward by $e^{+j 2\pi \Delta f n / f_s}$, so `compensate_cfo()` multiplies by the exact conjugate phasor $e^{-j(2\pi \widehat{\Delta f} n / f_s + \phi_0)}$ across the entire stream—flattening the phase drift back to $0$ before LTF timing (Task 3) and LTF fine CFO (Task 4) run.
- **Verification (`tests/test_sync.py`):** All **9/9** sync tests (`test_coarse_cfo_noiseless_sign_magnitude_and_near_boundary`, `test_coarse_cfo_wrap_around_outside_unambiguous_range`, `test_compensate_cfo_reduces_residual_and_validates_inputs`, and `test_coarse_cfo_awgn_accuracy_and_averaging_gain`) — **PASSED (`25/25` full suite)**.

---

## Chapter 3: Milestone 3 — Precision Timing & Residual CFO

Milestone 2 gave us a **coarse** time trigger (`start_idx`, $\pm 15\text{–}50$ samples jitter) and a **coarse** frequency correction ($\sim 5\text{ kHz}$ residual CFO). Milestone 3 turns those into **1-sample timing precision**, **sub-kHz frequency lock**, and **ISI-free FFT window placement**.

### 3.1 `ltf_cross_correlation` & `acquire_ltf_timing` (Task 3)
- **Why Coarse CFO Must Run First:** Over 64 samples, a $250\text{ kHz}$ offset rotates phase by $2\pi \cdot 250\text{k} \cdot 64 / 20\text{M} = 1.6\pi\text{ rad}$, causing destructive cancellation across the matched-filter sum ($M_{\text{LTF}}[T_1] < 0.2$).
- **Normalized Matched Filter (`ltf_cross_correlation`):** Slides the clean 64-sample reference `t_ltf_64` (`generate_ltf()[1]`, Clause 17.3.3 Eqs. 8–9) across `r_c`:
  $$C(d) = \sum_{n=0}^{63} r_c[d + n]\, t_{\text{ltf}}^*[n], \qquad M_{\text{LTF}}(d) = \frac{|C(d)|^2}{E(d)\,E_{\text{ref}}} \in [0, 1]$$
  Dividing by $E(d)\,E_{\text{ref}}$ keeps the metric bounded in `[0, 1]` and immune to amplitude scaling or high-energy bursts (where unnormalized `dual_raw` fails at `-341` samples).
- **Why Dual-Peak `[d] + [d+64]` (`dual_normalized`):** Because `LTF = [GI2 | T1 | T2]` has two identical symbols 64 samples apart, looking at a single peak confuses `T2` for `T1` (`+64` error) ~47–51% of the time under AWGN. Summing $M_{\text{LTF}}[d] + M_{\text{LTF}}[d + 64]$ locks onto `T1` 100% of the time and verifies `T2 = T1 + 64`.
- **Why `first_peak(ratio=0.4, lookback=16)` Beats `argmax` in Rayleigh NLOS:**
  - `generate_rayleigh_taps()` is **NLOS** (zero-mean Gaussian taps), so Tap 1 beats Tap 0 in ~31% of $50\text{ ns}$ draws, pulling `argmax` late by `+1..+4` samples.
  - Looking back at most `N_CP = 16` samples before the peak (strictly inside the CP so we never hit the `-64` `GI2` sidelobe of `~0.286`!), picking the first index $\ge 0.4 \times \text{peak}$ boosts exact $T_1$ rate on $50\text{ ns}$ Rayleigh from `67.0%` to `83.8%` (`MAE` `0.43 -> 0.18`) with `0.0%` early triggers.
- **Verification (`tests/test_sync.py`):** **5/5** new Task 3 tests (`14/14` sync tests; **`34/34`** full suite) — **PASSED**. *(See also [docs/task3_ltf_timing_notes.md](task3_ltf_timing_notes.md) for full equations, references, and experimental tables.)*

---

### 3.2 `estimate_fine_cfo` (Task 4)

#### Why Two Stages of CFO Correction (Coarse STF + Fine LTF)?
You might ask: *if `T1` and `T2` are longer and more accurate than the STF, why bother with Task 2's coarse CFO at all?*
The answer is the **unambiguous phase-wrap limit** ($\pm f_s / (2 \cdot \text{lag})$):
- **STF (`lag = 16`):** Fast period $\rightarrow$ huge capture range ($\pm 625\text{ kHz}$), moderate accuracy (`~5.10 kHz` RMSE at $10\text{ dB}$). Over a 15-symbol packet, $5.1\text{ kHz}$ rotates every constellation point by **`143 degrees`**!
- **LTF (`lag = 64`):** $4\times$ longer repetition $\rightarrow$ $4\times$ narrower range (**$\pm 156.25\text{ kHz}$**, wrapping modulo $312.5\text{ kHz}$), but **$2.5\text{–}3.2\times$ tighter frequency lock** (`2.06 kHz` at $10\text{ dB}$, `0.64 kHz` at $20\text{ dB}$)!

```text
Task 2 (STF, lag=16):  Pulls ±625 kHz error down to ~5 kHz residual
                            ↓  (safely inside ±156.25 kHz!)
Task 4 (LTF, lag=64):  Pulls ~5 kHz residual down to ~0.6–2.0 kHz -> ready for pilot tracking!
```

#### Why Must `estimate_fine_cfo` Start at `T1`, NOT Inside `GI2`?
Remember the LTF layout: `[ GI2 (32 samples) | T1 (64 samples) | T2 (64 samples) ]`. Notice that `T1` and `T2` are $64$-sample cyclic copies of the exact same waveform—AND `GI2` is the last $32$ samples of `T1`!
Wait: in a clean noiseless channel, `r[GI2 + 64] = r[T2_first_half]` too! So why not include `GI2`?!
In a **multipath** channel, the last echoes of the **STF** spill into the beginning of **`GI2`**, destroying the periodic match between `GI2` and the middle of `T1`/`T2` (`1.39 kHz` permanent bias floor even with zero noise!). Skipping `GI2` and starting at `t1_idx` ensures `T1` and `T2` are completely protected from STF echoes (unless delay spread exceeds $32$ samples = $1.6\,\mu\text{s}$), preserving **`4.55e-13 Hz`** noiseless accuracy!
- **Verification (`tests/test_sync.py`):** **5/5** new Task 4 tests (noiseless & $\pm 200\text{ kHz}$ wrap-around, multipath `T1` vs. `GI2`, AWGN accuracy, full end-to-end Task 1 $\rightarrow$ 2 $\rightarrow$ 3 $\rightarrow$ 4 chain at $+250\text{ kHz}$ / $-480\text{ kHz}$, and validation) — **PASSED**.

---

### 3.3 `cp_correlation` & `estimate_cp_symbol_timing` (Task 5)

#### What Is Cyclic Prefix Correlation Doing?
Every OFDM symbol (`SIGNAL` and each `DATA` symbol) has length $80 = N_{\text{CP}}(16) + N_{\text{FFT}}(64)$, where the first $16$ samples repeat the last $16$ samples:
$$P_{\text{CP}}(d) = \sum_{n=0}^{15} r[d + n + 64]\, r^*[d + n], \qquad M_{\text{CP}}(d) = \frac{|P_{\text{CP}}(d)|^2}{E_1(d)\,E_2(d)}$$
Because a single CP is only **16 unknown data samples**, two things matter enormously:
1. **Use LTF `T1`/`T2` for initial acquisition, and CP for downstream symbol tracking:** Search inside `[t1_hat + 64, ...]` after `T2`. Why? Because `STF` is $16$-periodic and `16` divides `64`, so `STF` also produces high `M_CP` peaks if you scan blindly over the preamble!
2. **Average across multiple OFDM symbols (`num_symbols >= 6`):** Summing $M_{\text{CP}}(d + 80m)$ across $M = 6$ symbols cuts $5\text{ dB}$ timing RMSE from **`0.75`** samples down to **`0.07`** samples, and energy normalization (`M_CP`) stops a $25\times$ burst (`-64` error with raw `|P_CP|`) from triggering falsely.

#### Where Should the 64-Point FFT Window Sit Inside an 80-Sample Symbol?
In a multipath channel whose longest echo delay is $D = L_{\text{ch}} - 1$ samples:
- Samples `0 .. D-1` of the CP contain **echoes spilling over from the previous symbol (ISI!)**.
- Samples `D .. N_CP` of the 80-sample symbol contain **zero ISI** from either the previous or next symbol!
- If you start your 64-sample FFT at offset `off` $\in [D, N_{\text{CP}}]$:
  - You get **100% pure circular convolution** (`EVM <= 0.0001%` noiseless!).
  - Any integer offset shift $b = N_{\text{CP}} - \text{off}$ ahead of sample `16` turns into a known **linear phase rotation** $e^{-j 2\pi k b / 64}$ across subcarriers $k$, which LTF channel estimation (Task 6) cancels out automatically!
  - If you step even $2$ samples too late (`off = 18 > 16`), the FFT window bites into the **next** OFDM symbol (`31.04%` EVM!).
  - And if $D > 16$ (echoes longer than the $0.8\,\mu\text{s}$ guard interval), **no ISI-free window exists** (`min EVM = 27.50%`).
- **Verification (`tests/test_sync.py`):** **4/4** new Task 5 tests (`cp_correlation`, known 80-sample boundaries, multi-symbol averaging gain, delay-spread FFT window $[D, N_{\text{CP}}]$ vs. $D > N_{\text{CP}}$ ISI proof, and validation) — **PASSED (`23/23` sync tests, Milestone 3 Complete!)**.

---

## Chapter 4: Milestone 4 — Channel Estimation, Equalization & Data Recovery

### 4.1 Task 6: Channel Estimation, Equalization & Pilot Phase Tracking (`src/ofdm/equalizer.py`)

#### Why Multipath Turns Into One Complex Number Per Subcarrier (`remove_cp_and_fft`)
When a wireless signal bounces off walls, it arrives as a short FIR echo filter $h[0], h[1], \dots, h[L_h - 1]$. Because each 80-sample OFDM symbol starts with a 16-sample Cyclic Prefix (copied from the last 16 samples of the 64-sample body), as long as the echoes settle within the CP ($L_h - 1 \le N_{\text{CP}}$):
1. All echoes from the **previous** symbol land inside the discarded CP (zero Inter-Symbol Interference).
2. Inside the 64-sample FFT window `[cp_offset : cp_offset + 64]`, linear convolution with $h[n]$ behaves identically to **circular convolution**, which in the frequency domain is simple element-wise multiplication:
   $$Y[k] = H[k] X[k] + W[k]$$
3. **Why `cp_offset` is configurable (`0..16`):** If our symbol timing lands slightly early inside the CP (`cp_offset = 12`, i.e., `shift = 4` samples early), every subcarrier picks up a linear phase slope $e^{-j 2\pi k \cdot 4 / 64}$. As long as **both** the LTF (`T1`, `T2`) and the `SIGNAL`/`DATA` symbols use the **same** early shift inside their guard intervals ($\text{GI}_2$ and $\text{CP}$), `estimate_channel_ltf()` automatically absorbs that phase ramp into $\widehat{H}[k]$, and the equalizer cancels it for free!

#### Two-for-One LTF Estimation (`estimate_channel_ltf`)
In IEEE 802.11a, the Long Training Field sends **two identical** 64-sample symbols $T_1$ and $T_2$ back-to-back after $\text{GI}_2$, whose frequency-domain constellation $L[k] \in \{-1, +1\}$ on the 52 active subcarriers ($k \in [-26, -1] \cup [1, 26]$, excluding DC $k = 0$) is known to every receiver:
1. **Average for 3 dB cleaner $\widehat{H}[k]$:**
   $$\widehat{H}[k] = \frac{\frac{1}{2}\big(Y_1[k] + Y_2[k]\big)}{L[k]} = H[k] + \frac{W_1[k] + W_2[k]}{2 L[k]}$$
   Because independent noise $W_1, W_2$ adds in variance while the signal adds coherently, averaging halves the channel-estimation noise variance (**3 dB gain**).
2. **Subtract for a free noise-variance estimate $\widehat{\sigma}_n^2$:**
   $$Y_1[k] - Y_2[k] = \big(H[k] L[k] + W_1[k]\big) - \big(H[k] L[k] + W_2[k]\big) = W_1[k] - W_2[k]$$
   The unknown channel $H[k]$ cancels out completely! Since $\text{Var}(W_1 - W_2) = 2\sigma_W^2$, we get $\widehat{\sigma}_n^2 = \frac{1}{2 \cdot 52} \sum_{k \in \mathcal{A}} |Y_1[k] - Y_2[k]|^2$ directly for MMSE equalization.

#### Zero-Forcing vs. MMSE Equalization (`equalize_zf` & `equalize_mmse`)
- **Zero-Forcing (`equalize_zf`):** $\widehat{X}_{\text{ZF}}[k] = Y[k] / \widehat{H}[k]$.
  - Completely inverts channel amplitude & phase (exact in zero noise!).
  - *Danger at spectral nulls:* If two echoes nearly cancel at subcarrier $k$ (e.g., $h = [1, -0.95]$ makes $|H[0]| = 0.05$), dividing by $0.05$ amplifies the noise $W[k]$ by **$20\times$ in amplitude ($400\times$ in power!)**.
- **MMSE (`equalize_mmse`):**
  $$\widehat{X}_{\text{MMSE}}[k] = \frac{\widehat{H}^*[k]}{|\widehat{H}[k]|^2 + \widehat{\sigma}_n^2 / \sigma_s^2} \, Y[k]$$
  - Adding the regularization floor $\widehat{\sigma}_n^2 / \sigma_s^2$ caps the gain when $|\widehat{H}[k]|$ is small—trading a tiny amplitude bias on faded bins for dramatic noise suppression (and reducing cleanly to ZF when $\widehat{\sigma}_n^2 = 0$).

#### Common Phase Error (CPE) Tracking (`track_pilot_phase`)
Even a tiny $1\text{ kHz}$ residual CFO rotates every subcarrier in symbol $m$ by a growing common angle $\phi_m = 2\pi \Delta f_{\text{res}} m T_{\text{SYM}}$. Because `SIGNAL` (`m = 0`) and every `DATA` symbol (`m = 1, 2, ...`) carry 4 known BPSK pilots at $k \in \{-21, -7, +7, +21\}$ (`PILOT_POLARITY_SEQ[m % 127] * [1, 1, 1, -1]`):
- Correlating $\sum_{i=0}^{3} w_i \, \widehat{X}_{\text{pilot}}[i]\, P_m^*[i]$ cancels the $\pm 1$ pilot signs and coherently sums all 4 pilots (+6 dB SNR).
- Passing MRC weights $w_i = |\widehat{H}[k_{p,i}]|^2$ ensures a deeply faded pilot cannot inject amplified ZF noise into the phase estimate, and multiplying all 48 data symbols by $e^{-j\widehat{\phi}_m}$ locks the constellation upright across long packets.

---

### 4.2 Task 7: Data Recovery (`src/ofdm/decoder.py`)

#### Soft Max-Log Demapping & CSI Weighting (`demap_symbols_soft` & `demap_symbols_hard`)
- Hard demapping throws away confidence: a noisy BPSK point at `+0.01` looks just as "sure" as `+1.00`.
- Because IEEE 802.11a Gray-codes QAM independently on the real (I) and imaginary (Q) axes (`tx.py` Tables 82–85), `demap_symbols_soft()` unscales by $K_{\text{MOD}}$ and computes the 1D max-log LLR per bit:
  $$\Lambda_b = \frac{1}{4}\left(\min_{s \in S_0}(v - s)^2 - \min_{s \in S_1}(v - s)^2\right)$$
  where **positive** favors bit `1` and **negative** favors bit `0`.
- Scaling each symbol's metrics by `csi_weights` $= |\widehat{H}[k]|^2$ turns ZF Euclidean distance into the exact Maximum-Likelihood channel metric: $|\widehat{H}[k]|^2 |\widehat{X}_{\text{ZF}}[k] - s|^2 = |Y[k] - \widehat{H}[k] s|^2$ — automatically telling Viterbi *"trust strong subcarriers, treat spectral-null subcarriers like near-erasures!"*

#### Two-Step Block Deinterleaver (`deinterleave`)
Reverses `interleave()` (`src/ofdm/coding.py`) in exact reverse order ($P_2^{-1}$ then $P_1^{-1}$ per $N_{\text{CBPS}}$ symbol) using Equations (18)–(19) of Clause 17.3.5.6. Because it copies elements without modifying values (`np.empty_like`), it preserves both `uint8` hard bits and `float64` soft LLRs.

#### Depuncturing & $K=7$ Viterbi Decoder (`depuncture` & `viterbi_decode`)
- **Depuncturing (`depuncture`):** Re-inserts neutral `0.0` erasures at the exact positions omitted by TX puncturing (`B1` for rate $2/3$; `B1, A2` for rate $3/4$). In hard mode (`soft=False`), binary `{0, 1}` is converted to bipolar `{-1.0, +1.0}` so `0.0` remains strictly equidistant between `0` and `1`.
- **Vectorized 64-State ACS (`viterbi_decode`):** Precomputes the $K=7$ (`g0 = 133_8`, `g1 = 171_8`) trellis once (`_PREV_STATE` `(64, 2)` and `_BRANCH_OUT` `(64, 2, 2)`), maximizes correlation $r_a c_a + r_b c_b$ (where `0.0` erasures add `0.0`), and traces back `state >> 5` using `terminated=True` for `SIGNAL` (ends on 6 zero tail bits $\rightarrow$ state 0) and `terminated=False` for `DATA` (scrambled `PAD` bits follow the tail bits).

#### `SIGNAL` Validation & Blind Scrambler Seed Recovery (`parse_signal_bits` & `recover_psdu`)
- **`parse_signal_bits()`** extracts `rate_mbps`, `length_bytes`, and an `is_valid` flag verifying valid `RATE` code, reserved bit `0`, `1 <= length <= 4095`, even parity (bit 17), and 6 zero `SIGNAL TAIL` bits.
- **`recover_psdu()`** exploits the 16 all-zero `SERVICE` bits: the first 7 scrambled bits equal the LFSR state after 7 shifts, so rewinding $S(x) = x^7 + x^4 + 1$ backward 7 steps (`reg = [reg[6] ^ reg[2]] + reg[:6]`) recovers the exact 7-bit `scrambler_seed` (`1..127`) automatically without hardcoding, calls `scramble()` to descramble, and repacks the `length_bytes` PSDU octets LSB-first.

---

## Chapter 5: Milestone 5 — Full Receiver Integration & System-Level Evaluation (Phase II)

In Phase I, every module was tested in isolation with clean ground-truth inputs. In **Phase II (`src/ofdm/receiver.py`)**, we remove all training wheels: `receive_packet(signal)` receives only raw noisy I/Q samples and must discover packet arrival time, coarse & fine CFO, channel frequency response, data rate, payload length, and scrambler seed completely blindly.

### 5.1 How the 8 Stages Hand Off Exact Sample Indices

```text
raw rx ─► [1. STF detect_packet] ─► stf_start_idx (~19-20 samp early on delayed pkts)
       ─► [2. Coarse CFO + NCO]  ─► rx_coarse (residual CFO ~1-3 kHz)
       ─► [3. Bounded LTF timing in [stf_start+100, stf_start+280)] ─► exact t1_idx, t2_idx = t1_idx + 64
       ─► [4. Fine CFO on T1/T2 + NCO] ─► rx_fine (residual CFO < 1.2 kHz)
       ─► [5. LTF Channel Est. at t1_idx - early_shift] ─► H_hat[k], noise_var
       ─► [6. SIGNAL decode at sig_start = t1_idx + 128] ─► rate_mbps, length_bytes, signal_valid
       ─► [7. CP timing check post-T2] ─► cp_sym_start_idx (confirms 80-sample grid)
       ─► [8. DATA loop (m = 1..n_data_syms) -> Viterbi -> blind descramble] ─► exact PSDU bytes!
```

Three subtle wiring details make the whole chain click cleanly:
1. **Why Stage 1 Triggers ~20 Samples Early (`stf_start - d0 ≈ -20`), Yet Stage 3 Hits `0` Error:** When leading idle zeros sit before the packet, the sliding 32-sample STF window crosses $\gamma = 0.40$ on the rising edge *before* it reaches sample `d0`. Because Stage 3 searches `[stf_start + 100, stf_start + 280)`, the true `T1 = d0 + 192` lands comfortably right in the middle of that search box and snaps cleanly to `0`-sample error!
2. **Matched Early Backoff (`early_shift = 16 - cp_offset`):** If you shift the OFDM FFT window earlier inside the CP (`cp_offset < 16`), every subcarrier rotates by $e^{-j 2\pi k \cdot \text{early\_shift} / 64}$. Applying the exact same `early_shift` to `T1` and `T2` inside $\text{GI}_2$ causes `estimate_channel_ltf()` to absorb that phase ramp automatically!
3. **`SIGNAL` vs. `DATA` Viterbi Termination:** `SIGNAL` is always 24 bits ending in 6 zero tail bits (`terminated=True`, forces traceback from state `0`). `DATA` appends scrambled `PAD` bits *after* the 6 zero tail bits, so the encoder does not end at state `0` (`terminated=False`, traces back from `argmax(path_metrics)`).

### 5.2 What the 7 System-Level Tests (§5.1) & Boundary Sweep Prove

- **Tests 1–6b (`fig10_phase2_system_tests.png`):** Across ideal, AWGN (`15 dB`), timing-only (`d0 = 250`), CFO-only (`+250 kHz`), timing+CFO (`-280 kHz`), combined AWGN+timing+CFO, and 4-tap multipath (`18 dB`), every single test hits **`0`-sample `T1` error**, **`0`-sample CP error**, **`~2.5–2.8x` CFO RMS reduction** from Stage 4 Fine CFO, and **`100.0%` exact PSDU recovery** across `30/30` trials.
- **Test 7 (`±590 kHz` & Boundary Sweep):** Proves `100.0%` recovery all the way up to **`+620 kHz`** (`99.2%` of the theoretical $\pm f_s/(2\cdot 16) = \pm 625\text{ kHz}$ ceiling), `56.7%` right on `+625 kHz` (noise tips half the angles past $\pm\pi$), and `0.0%` above `+635 kHz` (where `+660 kHz` aliases to `-590 kHz`).

### 5.3 BER vs. SNR & Why Zero Errors Never Means "BER = 0" (`ber_upper_bound`)

Suppose you transmit $N = 50{,}000$ bits at high SNR and observe **zero** bit errors. Can you claim `BER = 0`? **No!** Maybe the true BER is $p = 10^{-5}$ and you simply got lucky.

To compute a rigorous **95% upper confidence bound**, ask: *what is the largest true BER $p$ that still has at least a $5\%$ chance of producing $0$ errors in $N$ independent bits?*
$$P(0\text{ errors} \mid \text{BER} = p) = (1 - p)^N = 0.05 \implies p_{\text{upper},95\%} = 1 - 0.05^{1/N} \approx \frac{\ln(20)}{N} \approx \frac{3}{N}$$
- For $N = 50{,}000$ bits: `ber_upper_bound(50_000, 0.95) = 5.99e-5` (we can say with 95% confidence that `BER < 5.99e-5`).
- For $N = 80{,}000$ bits (Rayleigh curve): `ber_upper_bound(80_000, 0.95) = 3.74e-5`.
- On `fig11_phase2_ber_vs_snr.png`, we plot these points as open downward triangles (`▼`) so the reader sees both the exact bound and the direction ("true BER lies below this marker").
- At very low SNR (`0–2 dB`), whenever STF misses a packet or `SIGNAL` fails validation, we count `50%` random bit errors (`500 / 1,000`) instead of hiding dropped packets—ensuring our end-to-end effective BER curves stay completely honest. And comparing `24 Mbps` Full Blind RX against an Ideal-Sync reference proves our entire synchronization front-end costs **`< 0.3 dB`** SNR loss!

---

## Chapter 6: Optional Bonus — Automatic Gain Control (`src/ofdm/agc.py`)

In real wireless hardware, two packets arriving from across a room versus across a parking lot can differ by **$60\text{–}100\text{ dB}$ in voltage** ($1{,}000\times$ to $100{,}000\times$)! Without an AGC front-end:
- **Too weak ($-120\text{ dB}$):** Sample energy falls below the correlator's `energy_eps = 1e-12` noise guard (or below an ADC's smallest step size $\Delta = 2^{-n}$), so packet detection misses completely.
- **Too strong ($+20\text{ dB}$):** Samples smash past the fixed-point ADC ceiling (`±2.0`), causing severe clipping or two's-complement wrap-around!

### 6.1 Why `target_power = 0.0625` (`-12 dBFS`)?
An OFDM signal sums 52 independent subcarriers, so by the Central Limit Theorem its waveform looks Gaussian with a **Peak-to-Average Power Ratio (PAPR) of ~10–12 dB** (occasional spikes reach $3.5\text{–}4\times$ the RMS amplitude). Setting `target_power = 0.0625` means $\text{RMS} = \sqrt{0.0625} = 0.25$, leaving **$4\times$ ($12\text{ dB}$) linear headroom** before clipping at $\pm 1.0$ (or $8\times$ before `Q2.14` `±2.0`).

### 6.2 Causal Power Estimation, Squelch, and the Log-Domain Gain Loop
1. **Squelch (`min_power = 1e-16`):** During digital silence (`r[n] == 0`), multiplying by any finite gain gives `0`. Without a squelch floor, the AGC would keep cranking `gain` up toward $+\infty$ during idle gaps, causing a catastrophic explosion on sample 0 of the packet! Freezing when $|r[n]|^2 < 10^{-16}$ and bootstrapping `p_in = |r[n]|^2` on wake-up keeps idle gain rock-solid.
2. **Causal Input-Power EMA + Gain Compensation:** Instead of waiting for slow output-power feedback to forget stale gains, we smooth the **raw input power** ($P_{\text{in}}[n] = (1 - \alpha)P_{\text{in}}[n-1] + \alpha |r[n]|^2$, $\alpha = 0.125$) and multiply by $g[n]^2$ to predict $\widehat{P}_{\text{out}}[n] = g[n]^2 P_{\text{in}}[n]$ instantaneously!
3. **Why Log-Domain Updates Beat Linear Loops:** A linear rule $g[n+1] = g[n] + \mu(P_{\text{target}} - \widehat{P}_{\text{out}}[n])$ changes gain by tiny steps on weak signals (stalling at $-40\text{ dB}$) and gigantic negative steps on strong signals (slamming into `min_gain` at $+30\text{ dB}$). Updating in **log space** ($\ln g[n+1] = \ln g[n] + \frac{\mu}{2}\ln(P_{\text{target}}/\widehat{P}_{\text{out}}[n])$) makes the step size strictly proportional in **dB**, so $-60\text{ dB}$, $0\text{ dB}$, and $+40\text{ dB}$ signals all settle in the **exact same `< 20` samples** with zero overshoot!
4. **Why Positive Real Gain Preserves CFO Phase & Why We Freeze on STF Confirmation:** Multiplying $r[n]$ by a real positive number $g[n] > 0$ does not change sample angles, so `arg(P(d))` stays unbiased. However, letting gain keep wobbling during `DATA` symbols modulates `16-QAM` / `64-QAM` ring amplitudes relative to `LTF` $\widehat{H}[k]$. Freezing $g[n]$ permanently at `confirm_idx` locks one constant gain across `LTF`, `SIGNAL`, and every `DATA` symbol (`fig12_agc_verification.png`).

---

## Chapter 7: Decision-Variable Sweeps (`tests/test_decision_sweeps.py`, `fig13`)

For the engineering discussion, [`tests/test_decision_sweeps.py`](../tests/test_decision_sweeps.py) sweeps every remaining tunable parameter not already covered in Phase I:
- **Coarse CFO `offset = 32`:** `offset = 0` starts inside pre-packet noise (`10.32 kHz` RMSE @ 6 dB), while `offset = 112` spills out the end of STF into LTF $\text{GI}_2$ (`18.43 kHz` @ 6 dB). `offset = 32` sits safely inside the flat plateau (`5.47 kHz` @ 10 dB).
- **LTF `first_peak_ratio = 0.40` & `lookback = 16`:** Over 250 random $50\text{ ns}$ Rayleigh NLOS draws, `0.15` triggers `6.0%` false early locks, `1.0` (`argmax`) drops to `69.2%` exact $T_1$, while `0.40` hits `86.4%` exact $T_1$ with `0.0%` early triggers. Increasing `lookback` to `64` fails catastrophically (`-62` samples) by grabbing the $\text{GI}_2$ overlap sidelobe!
- **Matched `cp_offset` Backoff in Late-Locked NLOS:** When weak Tap 0 pulls LTF `+4` samples late on an `8`-sample channel, `cp_offset = 0` hits previous-symbol echoes (`BER = 0.0502`), `cp_offset = 16` spills 4 samples into the next symbol (`BER = 0.3595`), and matched `cp_offset` in `[4, 12]` stays error-free (`<= 1e-4`).

---

## Chapter 8: Phase III — Fixed-Point (`Qm.n`) Receiver (`src/ofdm/fixed_point.py`)

In Phase III, we replace floating-point registers with signed two's-complement `Qm.n` numbers (`m` integer bits including sign, `n` fractional bits, `W = m + n` total bits, step $\Delta = 2^{-n}$) while keeping the 64-point FFT floating-point per CIE 478 §6:
- **Register Sizing Rules We Discovered (Selected `W = 10` Hardware Profile vs. `W = 16` Reference):**
  1. **Input samples (`Q2.8`, $W=10$ selected):** Range `[-2, +2)` gives `18.1 dB` headroom above `-12 dBFS` AGC RMS (`0.25`) and `52.75 dB` SQNR (`+6.02 dB` per fractional bit; `W=16` `Q2.14` gives `88.84 dB`).
  2. **MAC accumulators (`Q10.8`, $W=18$ selected):** Summing 64 complex products grows magnitudes up to $64\times$ ($\log_2 64 = 6$ extra integer bits) — giving `Q10.8` 8 guard bits above `Q2` products for **zero overflows**.
  3. **Metrics & Phase (`Q3.7`, $W=10$ selected):** Dual LTF score reaches `2.0` and `arg()` reaches $\pm \pi \approx \pm 3.1416\text{ rad}$ — both overflow `Q2.n` (`[-2, +2)`), so `m = 3` (`[-4, +4)`) is mandatory!
  4. **NCO (`20-bit FCW + 10-bit LUT + Q2.8`):** Integer modulo-$2^{20}$ phase accumulator gives $19.07\text{ Hz}$ frequency steps, and a 1024-entry `Q2.8` (exact $\pm 1.0$) trig LUT hits `-52 dB` RMS error (`-67.6 dB` at `W=16`).
  5. **Soft Demapper LLRs (`Q8.2`, $W=10$ selected):** Because AGC makes $|\widehat{H}[k]|^2 \approx 4.92$, outer 64-QAM PAM-8 soft metrics reach `~80–110`, overflowing `Q6.n` (`[-32, +32)`) — making `Q8.2` (`[-128, +128)`) essential so `wrap` never flips bit signs!
- **Rounding vs. Truncation & Saturation vs. Wrap:** Rounding (`np.rint`) beats floor truncation by `~6 dB` SQNR (`0.2–0.3 dB` BER gain on 10-bit 64-QAM), saturation prevents catastrophic sign inversion on overflow, and **pre-ADC AGC** rescues 10-bit `wrap` receivers across `-40 dB` to `+25 dB` (`fig14`, `fig15`).
- **Float vs. Fixed BER Verdict (`W = 10` Pareto Knee):** **`W = 10` (`round` + `saturate`)** matches `Float64` within `< 0.05 dB` at `12 Mbps` QPSK and `~0.1 dB` at `54 Mbps` 64-QAM with `0`-sample `T1`/CP timing parity across all 7 §5.1 tests and `0` register overflows—cutting bus width `37.5%` and multiplier area `~61%` vs. `W = 16`, whereas `W = 8` loses `~1.0–1.5 dB` on 64-QAM and `W = 6` fails completely.
