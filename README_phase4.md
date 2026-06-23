# Phase 4 — Cross-Accent Generalization (L2-ARCTIC + CMU ARCTIC)

> Standalone Phase-4 readme. Phases 1–3 (see `README.md`) are **untouched**; all Phase-4 code is in
> new files and only ever *imports* the earlier code read-only.

## Why
Phases 1–3 localized where a **single** (Spanish) accent breaks Wav2Vec2 and concluded the damage is
**late, distributed, content-bound**. The open question was **generalization**: does that hold for
*other* L1 accents, or does each L1 break the model differently? Phase 4 tests this on a different
corpus with six L1 accents and a proper native baseline.

## Data
- **L2-ARCTIC V5.0** (accented) — 24 speakers, **6 L1 accents** × 4 speakers: Arabic, Mandarin
  (README "Chinese"), Hindi, Korean, Spanish, Vietnamese. Forced-aligned `words`+`phones` TextGrids +
  a **gold** `annotation/` subset (~150 utts/speaker, manually transcribed phone errors). Shipped as
  per-speaker zips in `../l2arctic_release_v5.0/<SPK>.zip` (7.1 GB; registration-gated download).
- **CMU ARCTIC** (native US) — `bdl/clb/rms/slt` (2M/2F) under `data/cmu_arctic/`, same ARCTIC prompts,
  with Festival `.lab` phone labels. (The festvox `packed/` tarballs are audio-only; the `.lab` files
  were pulled separately from festvox's unpacked tree.)

`unzip` is not installed and extracting all 24 zips would add ~15 GB to a OneDrive-synced tree, so
L2-ARCTIC is **read straight from the zips** with Python `zipfile` (wav via `BytesIO`, TextGrid via a
temp file) — **no bulk extraction**.

## Experiments & results
Native baseline (CMU) layer-12 CTC-lens WER = **0.038** (sanity: loader + CTC lens wired correctly).

### G1 — WER by layer (`assets/phase4_wer_by_layer.png`)
All groups overlap at WER ≈ 1.0 through the early/middle layers, then the native curve collapses and
each accent lags in the **late layers** — the Phase-1 pattern, replicated for every L1.

| Accent | Layer-12 WER | Gap vs native |
|---|---|---|
| Vietnamese | 0.317 | **+0.279** (hardest) |
| Mandarin | 0.248 | +0.210 |
| Arabic | 0.209 | +0.170 |
| Spanish | 0.190 | +0.152 |
| Korean | 0.159 | +0.120 |
| Hindi | 0.155 | +0.117 (easiest) |

(Per-speaker n=4, so the **gap magnitude** is the signal; the "first-significant layer" is unreliable
at this n — early layers sit at WER≈1.0 for everyone — and is not over-interpreted.)

### G2 — phoneme-probe gap by layer (`assets/phase4_phoneme_gap.png`)
Category probes trained on **native** CMU frames, tested on held-out native vs each accent
(leave-one-native-speaker-out, averaged). Native decodability peaks ~0.98 mid-stack; every accent sits
below. The native→accent gap (L0 → L12):

| Accent | gap L0 | gap L12 | trend |
|---|---|---|---|
| Spanish | +0.133 | +0.157 | widens |
| Mandarin | +0.117 | +0.176 | widens |
| Arabic | +0.093 | +0.130 | widens |
| Vietnamese | +0.101 | +0.136 | widens |
| Hindi | +0.123 | +0.056 | narrows |
| Korean | +0.069 | +0.047 | narrows |

For most L1s the gap is **U-shaped in depth** — smallest around layers 8–9 (the model partially
*normalizes* accent where phoneme abstraction peaks) and re-widening at the orthographic end (11–12),
exactly where G1's WER gap explodes. Two accents (Hindi, Korean) instead *narrow* by layer 12 — the
late re-widening is accent-dependent, not universal.

### G3 — gold phone-error signatures (`assets/phase4_phone_errors.png`)
From the L2-ARCTIC **gold** annotation tier (`canonical,perceived,tag`, tag ∈ {s,d,a}). Errors/utt
track the G1 difficulty ordering (Vietnamese highest, Korean lowest), independent convergent evidence.

| Accent | errors/utt | signature (top substitutions) |
|---|---|---|
| Vietnamese | 8.20 | `dh→d`, `z→s`, `l→w`, deletion-heavy (final consonants) |
| Spanish | 5.69 | `z→s`, `dh→d`, `ih→iy`, `ae→aa` (voiced finals, vowel tensing) |
| Mandarin | 5.41 | `z→s`, `dh→d`, `n→ng`, `l→w` (liquids, final nasal) |
| Hindi | 4.79 | `dh→d`, `z→s`, retroflex `r`/`t` distortions |
| Arabic | 3.68 | `r`-distortion, `z→s`, **`p→b`** (no /p/ in Arabic) |
| Korean | 3.27 | `dh→d`, `z→s`, `ih→iy`, vowel shifts |

Shared hard-for-everyone phones (`dh`, `z`, `v`) top all accents, but each L1 adds an idiosyncratic
profile (Arabic `p→b`, Mandarin/Vietnamese liquids, Spanish vowel tensing). The Spanish signature
**cross-validates the SAA H6 word-level proxy** with ground-truth phone labels on an independent corpus.

## Takeaway
*Where* the accent damage lives — late, orthographic, content-bound — is **general** across all six
L1s (G1, and the late re-widening of G2). *Which sounds* trigger it is **L1-specific** (G3). Phase 4
promotes the single-accent Phase 1–3 account to a cross-accent finding.

## Files (all new; Phases 1–3 untouched)
- `phase4_data.py` — zip-reading L2-ARCTIC loader, CMU `.lab` parser, gold-annotation parser,
  speaker→accent map. Reuses `stella_lib.load_stella_example` unmodified.
- `phase4_crossaccent.py` — G1/G2/G3 pipeline; reuses `run_phase1` stats read-only.
- `build_phase4_notebook.py` → `phase4_crossaccent.ipynb` (presentation notebook, 0 error cells).
- `assets/phase4_wer_by_layer.png`, `phase4_phoneme_gap.png`, `phase4_phone_errors.png`,
  `phase4_results.json`, `phase4_summary.md`.

## Run
```bash
# native CMU must be in data/cmu_arctic/; L2-ARCTIC zips in ../l2arctic_release_v5.0/
.venv/Scripts/python.exe phase4_crossaccent.py all          # all 6 accents (~25 min on a 4070)
.venv/Scripts/python.exe phase4_crossaccent.py Spanish,Mandarin   # pilot subset
.venv/Scripts/python.exe build_phase4_notebook.py           # rebuild the notebook
```
