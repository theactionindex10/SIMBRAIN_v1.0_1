# Circuit-level picture: multi-device P-trace storage with 8-bit ADCs

_Written 2026-12-04 by Claude, as presentation material. Companion to `circuit_level_picture.md`, which describes the
earlier **single-device** mapping (one memristor per trace, ~20-bit ADC) and is left unchanged. Line references are to
the files as of 2026-12-04 (engine commit `cfb68c6`, SIMBRAIN commit `8078341`). Measured results are from
`progress_log.md` (cheddar, RTX 3080 Ti) and `claude_written_code.md` (entries 35-45)._

Scope: BCPNN P traces (Pi, Pj, Pji) of the pyMNIST network (784x2 -> 30x100 -> 1x10), each trace cell stored on
**three memristors read through 8-bit ADCs**, device `'ideal'` (VTEAM, P = 1, no non-idealities unless switched on).

**Path abbreviations**

| Tag | File |
|---|---|
| H | `~/PhD_Work/BCPNNSim2.1_memristor/libsrc_cu/include/memmlm.h` (the multi-device update) |
| CU | `.../libsrc_cu/src/Prj_cu.cu` (kernels) |
| CPP | `.../libsrc_cu/src/Prj.cpp` (setup) |
| E | `examples/BCPNN/Model_to_BCPNN_mlm.py` (run script, fixed configuration) |
| SP | `examples/BCPNN/notes/mlm-scratchpad.py` (Python prototype, blocks 1-5) |

---

## 1. Summary

- **Problem (single-device mapping):** one memristor per trace needed a ~20-bit ADC to match the golden network
  (16 bits: 87.70 +- 1.54 % test vs golden 89.38 +- 0.29 %). The loss came from small P values (mainly Pji near zero,
  and Pj early in training) read through log P in the bias and weights. A 16-20-bit ADC is impractical: in the
  thermal-noise regime, power grows ~4x per bit, and reading a ~1 nA cell current to 16 bits needs ~0.7 s of
  integration (shot noise).
- **Idea:** store each trace value as **three base-256 digits on three memristors**, each read through its own
  **8-bit ADC**. Combined resolution 24 bits (S / 2^24, S = the trace's full scale). This is bit-slicing, the standard
  way in-memory computing gets high precision from low-precision cells.
- **Write:** the controller computes the new trace value digitally (the BCPNN rule), splits it into digits and drives
  each device to its digit with **repeated gap pulses** (program-and-verify, |v| <= 1.5 V).
- **Result:** over 4 seeds, test 90.03 +- 0.29 %, train 99.65 +- 0.17 % (golden 89.38 +- 0.29 / 99.62 +- 0.21), with
  **8-bit ADCs only**, ~60 s per run (single device: ~56 s). Swap counts within ~1 % of golden.
- **Key requirement:** Pj needs 24-bit resolution (3 devices); Pi would manage with 16 (2 devices); Pji needs 24.

---

## 2. Data representation

Per trace cell (one P value), with B = 2^8 = 256 and S = full scale (Pi 1.0, Pj and Pji 0.2; E:41):

    P = S * (d_A / B + d_B / B^2 + d_C / B^3),   d_A, d_B, d_C in {0, ..., 255}

- **Device state per digit:** x = (d + 0.5) / B, the **middle** of the digit's slot (SP block 2; engine target H:180). A device
  may be off by up to half a slot (1/512 of its range) and still read back its digit.
- **Fine level:** S / 2^24 = 1.2e-8 (Pj, Pji) and 6e-8 (Pi).
- **Integer view (engine):** the three digits form one 24-bit integer, code = d_A * 65536 + d_B * 256 + d_C (H:146-153);
  splitting P = rounding P to the nearest fine level, and the digits are the base-256 places of that code (H:169-173).
  Carries (e.g. d_C rounding up to 256) are therefore automatic.
- **Storage layout:** device k of cell c at `mx[k * ncells + c]`; with c2c on, its effective (read) state at
  `mx[(3 + k) * ncells + c]` (H header, CPP:797).

---

## 3. Signal chain for one trace cell, per gated step (H:156-218, called from CU:490, 511, 536)

Gated steps are as in the single-device case: one per pattern in the unsupervised phase (last of 3 inner loops);
none in the supervised phase or in inference (hidden-layer traces frozen there).

| # | Stage | What happens | Class |
|---|---|---|---|
| 1 | Drive | Pj: Zj; Pi: Zi; Pji: Zi * Zj (CU:536-537, digital multiply) | digital |
| 2 | Read | each of the 3 devices read through a **baseline-subtracted 8-bit ADC**: digit = floor(x * 256), clipped to 0..255 (H:79-84); combined into P_hat (H:166) | converter |
| 3 | BCPNN rule | P_new = P_hat + (drive - P_hat) * taupdt, taupdt = 0.001, in double precision (H:167) | digital |
| 4 | Split | P_new rounded to the nearest fine level -> 24-bit code -> three digits (H:169-173) | digital |
| 5 | Write loop, per device | read digit; stop if it equals the target digit; else gap = target slot middle - middle of the read slot; inverted-VTEAM voltage for that gap, clamped to +-1.5 V (H:87-104); one pulse (H:107-118); repeat (H:182-207) | digital + analog |
| 6 | Pulse cap | at most 2500 pulses per device write (E:44); a capped write is counted (`get_mlm_capped`), none occurred in any run | digital |
| 7 | Shortcut | while the requested pulse is clamped to 1.5 V, n identical pulses are applied at once: x_n = 1 - (1-x)(1-c)^n (up) or x(1-c)^n (down), c = dtdr * k * 0.5^alpha = 0.003125 (H:121-144) | simulation only |
| 8 | Read back | the three digits again -> trace value handed to the engine (H:217); engine uses max(value, eps) (CU:492-493) | converter + digital |

Pulse law (ideal VTEAM, unchanged from SIMBRAIN): above v_off = 1 V, dx = dtdr * k_off * (v/v_off - 1)^5 * (1 - x);
below v_on = -1 V, dx = dtdr * k_on * (v/v_on - 1)^5 * x; dtdr = 1e-3, k = +-100.

---

## 4. Block diagram (one per trace array; three device arrays per trace)

```
   +------------------------------- digital controller -------------------------------+
   |  read d_A d_B d_C -> P_hat = S (d_A/256 + d_B/256^2 + d_C/256^3)                   |
   |  P_new = P_hat + (drive - P_hat) * 0.001        (BCPNN rule, the only "learning")  |
   |  split P_new -> d_A' d_B' d_C'                                                     |
   |  per device: gap = slot middle(d') - slot middle(read) -> VTEAM inverse -> v       |
   +----------+---------------------------+---------------------------+----------------+
              | v (<= 1.5 V)               | v                          | v
              v                            v                            v
       [ device A ]                 [ device B ]                 [ device C ]     VTEAM, ideal
        coarse digit                 middle digit                 fine digit
              |                            |                            |
       [ 8-bit ADC ]                [ 8-bit ADC ]                [ 8-bit ADC ]    baseline-subtracted
              |                            |                            |
              +-------------> back to the controller (verify, then next step) <---+
```

Device counts: Pi 47,040 cells x 3 = 141,120; Pj 3,000 x 3 = 9,000; Pji 4,704,000 x 3 = 14,112,000 devices
(total ~14.26 M, vs ~4.75 M single-device).

---

## 5. Cost of the write (ideal device, 1.5 V cap)

- One clamped 1.5 V pulse moves a device by at most ~0.4 slot (0.003125 * (1 - x) or * x).
- Per step, device C (fine digit) typically moves ~72 slots (Pj) and changes almost every step; B moves a few slots
  (more at rollovers); A rarely moves. A full end-to-end swing takes at most ~1994 pulses (physical bound).
- Measured pulses per device write (recorded Pji cells, 200 steps): C median 71, 99 % < 1287, max 1772; B median 0,
  90 % < 11; A ~0. Mean over all writes ~113 (Pj) and ~68 (Pji).
- Simulation time on the GPU was dominated by double-precision arithmetic on the GeForce card (FP64 at 1/64 rate) and
  by long rollovers; integer digit arithmetic, single-precision maths and the shortcut bring a full run to ~60 s.
- Hardware implication (not yet quantified): ~3x devices and ~100 pulses per device write instead of one pulse per
  step -> write time/energy and write bandwidth (row-serial writes) are the price of the 8-bit ADCs.

---

## 6. Results (cheddar, 1000/1000 patterns, 5 + 5 epochs, 4 seeds, mean +- sample sd)

| configuration | ADC | resolution Pi / Pj / Pji | train % | test % | final swaps |
|---|---|---|---|---|---|
| golden (digital) | - | float32 | 99.62 +- 0.21 | 89.38 +- 0.29 | 5914 +- 47 |
| 1 device | 16 bits | 16 / 16 / 16 | 99.43 +- 0.43 | 87.70 +- 1.54 | |
| 1 device | 20 bits | 20 / 20 / 20 | 99.62 +- 0.13 | 89.62 +- 0.64 | |
| 1 device | 32 bits | 32 / 32 / 32 | 99.65 +- 0.13 | 89.82 +- 0.68 | |
| **3/3/3 devices** | **8 bits** | 24 / 24 / 24 | **99.65 +- 0.17** | **90.03 +- 0.29** | 5852 +- 59 |
| 2/2/3 devices | 8 bits | 16 / 16 / 24 | 97.60 +- 0.18 | 87.65 +- 0.77 | 5821 +- 38 |
| 2/3/3 devices | 8 bits | 16 / 24 / 24 | 99.47 +- 0.13 | 89.77 +- 0.74 | 5902 +- 43 |
| 3/2/3 devices | 8 bits | 24 / 16 / 24 | 97.80 +- 0.29 | 86.92 +- 0.43 | 5806 +- 27 |

(single-device rows at ADC range 0.275, multi-device rows at 0.2.)

- 3/3/3 with 8-bit ADCs matches golden; its 0.65-point lead over golden is ~3 standard errors with 4 seeds and is not
  claimed as an improvement.
- The 2/2/3 loss comes entirely from Pj (3/2/3); Pi at 16 bits is fine (2/3/3). Pj's damage is early in training:
  Pj starts at ~1e-5, only ~3 levels at 16 bits, and enters the bias b_j = log Pj directly. The end-of-training
  snapshot (Pj far above one level) does not show this.
- 2/3/3 saves only 0.3 % of the devices (Pji dominates), so 3/3/3 is the configuration (E:42).

Trace-level checks (200-step golden recording): Pj max error 1.71e-7 (3 devices, 8 bits) vs 3.08e-6 (1 device,
16 bits); recorded Pji 9.9e-7 vs 3.1e-6, log-P error for cells between 1.2e-8 and 3e-6 median 0.11 vs 1.15. The device
layer adds no error beyond the 24-bit grid: identical to the rule rounded to S/2^24 each step.

---

## 7. Non-idealities

| non-ideality (SIMBRAIN) | status | finding |
|---|---|---|
| cycle-to-cycle (c2c), paper Eq. (9): x + x N(0, sigma_re) + N(0, sigma_ab) per write | implemented (H:52-77, 162-206; flags E:58-60) | under SIMBRAIN's definition (noise sets the conductance at each write and freezes it until the next; reads noiseless) write-and-verify absorbs it completely: trace values unchanged up to MF-like noise (9.5 slots), 0 capped writes (host check; network run pending) |
| device-to-device (G_on/G_off, P_on/P_off) | not yet | shifts each device's slot boundaries |
| stuck-at faults | not yet | a stuck device loses its digit permanently |
| retention loss | not yet | a verified digit can drift between writes |
| aging | not yet | G_on/G_off drift with cycles |
| read noise | not in SIMBRAIN | fresh noise at every read; the likely real test of exact digit reads |

Measured devices' c2c in 8-bit slots (1/256 of the range): ferro 1.5 (sigma_rel 10.3 %), CMS 5.7, MF 9.5.

---

## 8. Modelled vs not modelled

Modelled: VTEAM switching with thresholds and windows; 8-bit floor quantisation per device; the 1.5 V pulse cap;
program-and-verify writes with a pulse cap; c2c variation (SIMBRAIN Eq. 9) when switched on.

Not modelled (yet): wire resistance in the multi-device reads (the single-device reads include it); the reference
cell / differential read that the baseline-subtracted ADC assumes; DAC quantisation of the write voltage (continuous,
E:45); write disturb, sneak paths, row-serial write timing; ADC/DAC energy and area (SIMBRAIN's periphery models are
not run); d2d, SAF, retention, aging, read noise.

---

## 9. Talking points

1. A single memristor per BCPNN trace needs a ~20-bit ADC; that is not buildable at these currents.
2. Three memristors per trace, each read at 8 bits, give 24-bit traces and golden accuracy (4 seeds).
3. The BCPNN rule stays digital and unchanged, so the comparison with the golden engine is exact; only the storage
   format changes.
4. The price moves from the ADC to the write: ~3x devices and ~100 verify pulses per device write.
5. Pj (the postsynaptic trace, i.e. the bias) is the precision-critical trace early in training.
6. SIMBRAIN's c2c variation is absorbed by write-and-verify; read noise, retention and d2d are the open tests.
