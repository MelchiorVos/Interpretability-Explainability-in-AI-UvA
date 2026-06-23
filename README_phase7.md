# Phase 7 — The Full Spanish/English Battery, Ported to All 6 Accents

> Standalone Phase-7 readme. Phases 1–6 are **untouched**; all Phase-7 code is new and only *imports*
> the earlier modules read-only.

## Why
Phases 1–3 ran a rich battery on the SAA Spanish/English minimal pair (15 figures); Phases 4–6 ported only
*part* of it to the 6 L1 accents. Phase 7 closes the gap so **every** Spanish analysis has a six-accent
counterpart (L2-ARCTIC vs CMU native), for presentation parity and completeness.

## Method
Native CMU donors + each L1's L2-ARCTIC speakers, ~30 utts/speaker, shared prompts (reuses Phase 4's
`shared_utt_ids`). Frames are extracted **once per group** and shared across the frame-based experiments.
All analyses reuse Phase 1–6 code read-only (`run_phase1._envelopes/_loso_folds`, `stella_lib` probe/
envelope/phoneme helpers, `phase2_causal.ablate_hook/forward_wer`, `phase3_extensions.cka`). For H7 CKA,
native CMU has no word tier, so embeddings are **per-utterance means matched by shared prompt**.

## Results — native baseline L12 WER 0.056 / CER 0.055 (sanity ✓)

| Accent | L12 WER | L12 CER | accent-probe peak | envelope R² (L0) | ablate MLP@L8: gap → / overall WER |
|---|---|---|---|---|---|
| Vietnamese | 0.283 | 0.132 | 0.95 | 0.82 | 0.317→0.313 / 0.433 |
| Mandarin | 0.264 | 0.119 | 0.96 | 0.82 | 0.260→0.375 / 0.464 |
| Spanish | 0.222 | 0.096 | 0.96 | 0.89 | 0.341→0.363 / 0.458 |
| Arabic | 0.202 | 0.076 | 0.97 | 0.88 | 0.130→0.321 / 0.437 |
| Hindi | 0.157 | 0.061 | 0.97 | 0.88 | 0.119→0.176 / 0.364 |
| Korean | 0.141 | 0.052 | 0.93 | 0.83 | 0.070→0.327 / 0.440 |

Across all six accents, the original Spanish story replicates:
- **H1 (WER+CER):** the orthographic error gap is late; difficulty orders Vietnamese > Mandarin > Spanish
  > Arabic > Hindi > Korean (same as Phase 4).
- **H4a (accent probe):** native-vs-accent is highly decodable (peak 0.93–0.97), rising into the **late
  layers (L6–L7)** — accent information concentrates late.
- **H3 (envelope control):** envelope R² is high and ~equal native vs accent (0.82–0.89 vs native 0.83) —
  the acoustic front-end is **accent-blind**, so the gaps are linguistic, not gain artifacts.
- **H2 (phoneme by category):** modest native→accent gaps, feature-dependent (see figure).
- **H7 (CKA geometry):** between-group CKA sits below the within-native ceiling at every layer and
  **diverges most at the late layers**.
- **H4d (ablation):** zero-ablating the MLP carrier (L8) does **not** cleanly shrink the gap and **wrecks
  overall transcription** (WER → 0.36–0.46 for every accent) — the carrier is load-bearing, not a
  removable "accent unit" (Phase 2's honest negative, now universal).
- **H5 (steering):** the principled direction tracks the random control and never beats baseline — the
  steering null replicates per accent (see figure).

## Figures (`assets/phase7_*`)
`phase7_wer_cer.png` (H1), `phase7_accent_probe.png` (H4a), `phase7_envelope_r2.png` (H3),
`phase7_phoneme_by_category.png` (H2), `phase7_cka.png` (H7), `phase7_ablation.png` (H4d),
`phase7_steering.png` (H5), `phase7_per_speaker.png` (per-speaker spread), `phase7_combined.png`
(orthographic / accent / acoustic panel).

## Takeaway
The six-accent study now has **full parity** with the original Spanish/English battery, and the picture is
uniform across L1s: the accent penalty is late and orthographic, accent is increasingly decodable toward
the late layers, the acoustic front-end is accent-blind, the geometry diverges late, and the late-MLP
carrier is load-bearing and not steerable. Every Spanish figure has a six-accent twin.

**Honest caveats.** Bounded run (≤4 native / 3 accent speakers, ~30 utts/speaker). H7 CKA uses
per-utterance (not per-phone) embeddings since CMU native lacks a word tier. Ablation/steering use a small
prepped subset per group. The accent probe being so high partly reflects cross-corpus differences (CMU
studio vs L2-ARCTIC), not accent alone.

## Files (all new; Phases 1–6 untouched)
- `phase7_crossaccent_battery.py` — the 9-experiment battery (`python phase7_crossaccent_battery.py all|Spanish`).
- `build_phase7_notebook.py` → `phase7_crossaccent_battery.ipynb` (presentation notebook, 0 error cells).
- `assets/phase7_*.png` (9 figures) + `phase7_results.json`.

## Run
```bash
.venv/Scripts/python.exe -u phase7_crossaccent_battery.py Spanish   # pilot (validates vs Phase 1-3)
.venv/Scripts/python.exe -u phase7_crossaccent_battery.py all       # all 6 accents (~35 min on a 4070)
.venv/Scripts/python.exe build_phase7_notebook.py                   # rebuild the notebook
```
*(use `-u` for live progress; the battery prints per-waveform extraction lines that Python otherwise buffers.)*
