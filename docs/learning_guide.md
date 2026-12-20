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
