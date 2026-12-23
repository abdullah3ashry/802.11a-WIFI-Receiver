# Mohammed's Notes

## Channel Modeling (`src/ofdm/channel.py`)

### Attenuation / Gain Scaling & AWGN SNR Calculation
- **تذكر:** لو ضربت في `gain` قبل `apply_awgn`، لازم `snr_db` تتحسب بالنسبة للـ power **بعد** الـ `gain` (أو تديها كـ `signal_power`).
- **Context:**
  - Block order: `Multipath -> Gain -> Timing Offset -> CFO -> AWGN`.
  - Because `apply_timing_offset` adds idle zeros, pass the active-packet power **after** applying `gain` as `signal_power` into `apply_awgn` so the target `snr_db` stays accurate.
