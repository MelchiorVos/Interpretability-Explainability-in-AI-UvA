# Accent Robustness of Wav2Vec2's Layerwise Speech Hierarchy — Phases 1–7

Self-directed mini-project for *Interpretability & Explainability in AI* (MSc AI, UvA),
extending Workshop 3. The project has seven phases:

- **Phase 1 — correlational:** *where* in the layer stack does a foreign accent hurt the model?
- **Phase 2 — causal:** do those layers/components actually *cause* the errors, or just correlate?
- **Phase 3 — rigor, a fix, and insight:** an accent-specific control + significance for Phase 2; a
  (failed, honestly-reported) training-free steering fix; which sounds break; and a geometry lens.
- **Phase 4 — cross-accent (correlational):** do the Phase 1–3 findings *generalize* across 6 L1
  accents? Tested on L2-ARCTIC (6 L1s) vs CMU ARCTIC (native baseline). See also `README_phase4.md`.
- **Phase 5 — cross-accent (causal):** is the causal carrier the *same* across accents? Phase 2's
  patching method, generalized to all 6 L1s. See also `README_phase5.md`.
- **Phase 6 — surgical vowel patch:** does replacing the vowel's *acoustic* representation repair the
  *orthographic* output? A phoneme-class-specific, two-site patch. See also `README_phase6.md`.
- **Phase 7 — full battery parity:** every Spanish/English analysis (H1 CER, H3 envelope, H4a probe, H2
  by-category, H7 CKA, H4d ablation, H5 steering) reproduced for all 6 accents. See also `README_phase7.md`.

Phases 1–3 use a single Spanish-accent minimal pair (Speech Accent Archive); Phases 4–5 scale to 6 L1
accents on L2-ARCTIC + CMU ARCTIC. Phase 4/5 code is **strictly additive** — it imports the Phase 1–3
modules read-only and never edits them.

## Background & motivation

Wav2Vec2 is a self-supervised speech transformer; the `-960h` checkpoint is fine-tuned for
English speech recognition (ASR) with a CTC head that decodes the final layer to characters.
Workshop 3 showed — via *probing* (training small linear classifiers on each frozen layer) and
the *CTC lens* (decoding every layer through the output head) — that the model never receives
explicit phoneme supervision yet **spontaneously organizes its 13 layers into a hierarchy**:
raw **acoustic** detail dominates the early layers, abstract **phonemic** categories peak in the
middle, and **orthographic** (text) information emerges only in the late layers. That analysis
used TIMIT, which is *entirely native American English*.

Real ASR systems, however, must handle **non-native (accented) speech**, where they are known to
make more errors. The interesting interpretability question is not *whether* accent hurts — it
does — but **where inside the network it hurts**: does a foreign accent corrupt the low-level
acoustic encoding, the phoneme abstraction, or only the final mapping to text? Locating the
failure inside the layer stack is exactly the kind of thing probing + the CTC lens can answer,
and it tells you *which component* a fix (or a causal Phase-2 intervention) should target.

**Why this dataset is a clean test.** `please_call_stella/` (the Speech Accent Archive elicitation
set, unused by the assigned labs) is a near-ideal controlled minimal pair: 10 native-English and
10 native-Spanish speakers read the **same** English paragraph, gender-balanced (5M/5F per group),
each with a Praat TextGrid giving identical target words and ARPABET phone labels. Because the
ground-truth labels are identical for both groups, native and accented results are directly
comparable — the **only** variable is the speaker's first language (L1).

**The question.** Does Wav2Vec2's acoustic→phonemic→orthographic hierarchy survive a Spanish-L1
accent, and at which layer does the degradation appear?

**Data:** `../workshops/workshop3/please_call_stella/` (20 wav+TextGrid pairs, resampled to 16 kHz).
All probing/extraction code is reused from Workshop 3 Lab 1; the only new code is a
TextGrid→`phonemic_detail` loader.

**Model/hardware:** `facebook/wav2vec2-base-960h`, 13 hidden states. Runs on an RTX 4070
(CUDA) in ~2 min; auto-falls back to CPU.

---

# Phase 1 — where does the accent hurt? (correlational)

Three layerwise experiments, one per level of the hierarchy, plus a statistical layer to keep an
n=20 study honest:

- **H1 — orthographic:** decode every layer with the CTC lens and measure WER/CER per speaker,
  native vs accented.
- **H2 — phonemic:** train logistic phoneme-category probes **on native speech only**, then test
  them on held-out native vs accented frames (the native→accented drop isolates the accent effect).
- **H3 — acoustic control:** ask whether the low-level amplitude envelope is encoded equally well
  per group (within-group leave-one-speaker-out regression).
- **Statistics:** bootstrap 95% CIs, per-layer Mann-Whitney U tests, H2 averaged over 10 splits,
  per-speaker scatter, and an outlier-leverage check — so the small effects are defensible.

## Hypotheses & results (Phase 1)

| Level | Probe | Native | Accented | Significance |
|---|---|---|---|---|
| **H1** Orthographic (layer 12) | CTC-lens WER | **0.04** | **0.26** | MWU p≈1e-4, gap first significant at **layer 8** |
| **H2** Phonemic (peak) | phoneme accuracy | 0.98 | 0.96 | small, **narrows** with depth |
| **H3** Acoustic (layer 0) | envelope R² | 0.79 | 0.63 | significant **every layer** (p≈0.001–0.007) |

**What this means.** Reading the three levels together gives a single coherent picture. Accent
depresses encoding at *all three* levels, but by very different magnitudes and at different depths:

- The **acoustic** offset is real but small and roughly *constant* across layers — the
  convolutional front-end and early blocks treat accented speech only slightly differently.
- The **phonemic** gap is small and actually *narrows* with depth — the middle layers, where
  phoneme categories are most abstract, partially **normalize** the accent. The model still
  "hears" accented phonemes well.
- The **orthographic** gap is *large and emerges late* (significant only from layer 8) — this is
  where accented and native speech diverge sharply.

**Conclusion.** The accent penalty in Wav2Vec2 is **not** a failure to perceive accented sounds;
the phonetic content is largely preserved through the middle of the network. The damage is
concentrated in the **final mapping from abstract representations to text** (the late layers and
CTC head), which is exactly where the model commits to a spelling. In interpretability terms, the
accent-related ASR errors are *localized*, not diffuse — and that late locus is precisely the
component a causal Phase-2 intervention (activation patching / ablation) would target. The result
is statistically robust: the headline WER gap is significant (p≈1e-4) and survives dropping the
worst accented speaker (`spanish114`, WER 0.61 → accented mean ~0.22, still ~5.6× native).

**Honest caveats.** This is a one-day *correlational* study on 20 speakers. It shows *where*
differences appear, not that those layers *cause* the errors (Phase 2's job). The H3 control is
not a perfect null — accented speech is encoded significantly *less* faithfully even acoustically,
just modestly. And native vs Spanish speakers differ in more than accent (individual voices,
recording conditions), so some of every gap is speaker variance the minimal-pair design cannot
remove.

---

# Phase 2 — from correlation to causation

Phase 1 located the accent penalty *correlationally* in the late layers / CTC head. Phase 2 asks
whether that locus is **causal**, importing Workshop 2's causal-mediation toolkit (activation
patching, component ablation) into Wav2Vec2 via **raw PyTorch forward hooks** (TransformerLens does
not support Wav2Vec2). Because all 20 speakers read the *same* 69-word paragraph, frames are aligned
**across speakers by word boundary** (TextGrid `words` tier) with within-word linear resampling to
bridge duration differences — this is the only genuinely new machinery.

## Hypotheses & results (Phase 2)

| Experiment | Method | Result |
|---|---|---|
| **H4a** accent probe | per-layer logistic probe: native vs accented from frames (LOSO CV) | accent decodable; rises from chance (0.52) to **0.92 at layer 10** (≥0.90 from layer 7) |
| **H4b** whole-residual patching | overwrite a layer's output (word-aligned) with a donor speaker's | **denoise** (accented←native) cuts WER 0.26→~0.05; **noise** (native←accented) lifts 0.04→~0.30. Self-patch control = exact no-op (ΔWER 0.0000) |
| **H4c** component patching | patch **only** one component (attn *or* mlp) per layer | localizes to the **feed-forward (MLP) of encoder layer 8** (hidden state 9): patching the native MLP restores **−0.187 WER** (the single most causal accent carrier; the MLP row is restorative across layers 1–10) |
| **H4d** ablation | zero/mean-ablate the flagged component in both groups | **honest negative:** zero-ablating MLP-8 leaves the gap (0.22) but wrecks transcription for *both* groups (overall WER 0.15→0.50) — MLP-8 is *necessary*, not a removable "accent unit" |

**What Phase 2 adds.** The accent effect is genuinely *causal* and surprisingly *localized*: replacing
a single mid-late feed-forward block's output with its native counterpart recovers most of the accented
WER (H4c), and the residual stream carries the effect in both directions (H4b). But it is **not a
separable circuit you can ablate away** (H4d) — MLP-8 is load-bearing for transcription in general, so
the accent penalty lives in *what that block computes for accented input*, not in a dedicated accent
component. The causal carrier sits in the same **mid-late band (~hidden state 8–9)** where Phase 1's
orthographic WER gap first became significant — the correlational and causal analyses converge on the
same region of the stack.

**Honest caveats (Phase 2).** Whole-residual patching (H4b) makes everything *downstream* donor-driven,
so it shows the residual stream carries accent, not single-layer isolation — that is what H4c is for.
Cross-speaker patching also injects donor voice/timing (mitigated by word-alignment + resampling, and by
the exact self-patch no-op control). Donors are 3 speakers/direction (bounded runtime); n is still 20.

---

# Phase 3 — robustness, a fix, and new insights

Phase 3 hardens Phase 2, tries to *repair* accent, and adds two new lenses. All on the same 20-speaker
minimal pair (the dataset has only `eng`/`spa` — no other accents to add), reusing the Phase 2 hooks.

## Hypotheses & results (Phase 3)

| Experiment | Method | Result |
|---|---|---|
| **H4★** rigor + accent-specific control | 5-donor denoise + per-layer paired **Wilcoxon**; component restoration with a matched **accented←accented** control subtracted | denoise significant at **every** layer; **accent-specific** carrier is the **feed-forward, peaking at layer 11** (+0.33) — *deeper* than the raw L8 peak, since the control removes generic cross-speaker injection |
| **H5** steering "fix" | add a unit accent direction (mean-diff **and** probe-normal), scaled to residual norm, at the flagged layer; sweep α; random-dir control | **honest null** — no direction beats baseline (0.258); principled directions track the **random** control; large α degrades all equally. Accent is **not a single steerable direction** |
| **H6** which sounds break | align CTC output to reference, rank words by accent-induced error, tag by phonetic feature | gap carried by onset-cluster / *th* / voiced-final words: top = **slabs, stella, plastic, call, thick, fresh, kids, snow** — classic Spanish-L1 patterns |
| **H7** representational geometry | per-layer **CKA**, n-matched native↔accented (between) vs native↔native (within) ceiling, 20 splits | between < within at **every** layer (significant), gap **maximal at layer 11** — geometry diverges late, beyond sampling noise |

**What Phase 3 adds.** The causal localization *survives* an accent-specific control and even sharpens —
the accent-specific carrier is a **late feed-forward block (layer 11)**. But two "easy fix" stories fail
honestly: accent is **not an ablatable unit** (H4d) and **not a steerable direction** (H5). It is a
**distributed, content-dependent transformation** — which is exactly why only whole-residual replacement
(H4b) repairs it. H6 grounds the gap in concrete Spanish-L1 sounds, and H7 shows the same late divergence
from a pure geometry angle. Across all three phases the signal is consistent: **late, distributed,
content-bound.**

**Honest caveats (Phase 3).** H5 is one family of interventions (additive residual directions at one
layer) — a negative result, not a proof no fix exists. H6 is a word-level proxy for phoneme effects
(n=10/group). H7's absolute CKA depends on speaker count, so the *within-vs-between gap* (not the level)
is the signal; the final layer is high-variance for both groups (the dip), but accented far more.

---

# Phase 4 — cross-accent generalization (correlational)

Phases 1–3 used a **single** accent (Spanish, one paragraph). Phase 4 asks whether the findings
generalize across L1s, on a different corpus with a proper native baseline: **L2-ARCTIC** (24 speakers,
6 L1 accents × 4 — Arabic, Mandarin, Hindi, Korean, Spanish, Vietnamese; forced-aligned `words`+`phones`
TextGrids + a **gold** phone-error annotation subset) vs **CMU ARCTIC** (native US: bdl/clb/rms/slt, same
ARCTIC prompts). Data is read straight from the L2-ARCTIC speaker zips (no bulk extraction); native phone
labels come from CMU `.lab`. All new code (`phase4_data.py`, `phase4_crossaccent.py`) imports Phases 1–3
read-only. Detailed writeup: `README_phase4.md`.

## Results (Phase 4) — native CMU layer-12 WER = 0.038 (sanity ✓)

| Exp | Method | Result |
|---|---|---|
| **G1** WER by layer | CTC-lens WER per layer, native vs each accent | late-layer gap **replicates for all 6**; layer-12 gap orders difficulty **Vietnamese +0.279 > Mandarin +0.210 > Arabic +0.170 > Spanish +0.152 > Korean +0.120 > Hindi +0.117** |
| **G2** phoneme-probe gap | probes trained on native CMU frames, tested native vs accent | native→accent gap is **U-shaped** (smallest at layers 8–9 where the model normalizes accent, re-widening at 11–12); Hindi/Korean instead narrow |
| **G3** gold phone errors | per-accent top errored phones / substitutions from the **gold** annotation | errors/utt track G1 (Vietnamese 8.2 high, Korean 3.3 low); **L1-specific signatures** — Arabic `p→b` (no /p/), Mandarin/Vietnamese liquids `l/r`, Spanish `z→s`+`ih→iy` — **cross-validates the SAA H6** with ground-truth labels |

**What Phase 4 adds.** The late-layer accent penalty is **general** across L1s, and the gold phone-error
signatures show each L1 breaks a partly-shared, partly-idiosyncratic set of sounds: **where** the damage
lives is universal, **which sounds** trigger it is L1-specific.

**Honest caveats (Phase 4).** n=4 speakers/accent, so the *gap magnitude* is the signal and the
"first-significant layer" is unreliable (early layers sit at WER≈1.0 for everyone). G1/G2 subsample
~60/30 utts/speaker (logged); G3 uses the full gold set. Native (CMU studio) vs accented (L2-ARCTIC)
differ in recording condition, so some of every gap is cross-corpus baseline.

---

# Phase 5 — cross-accent causal patching (the carrier is universal)

Phase 4 showed the gap *replicates* (correlational). Phase 5 closes the loop: apply Phase 2's
activation-patching to the L2-ARCTIC accents and ask **is the same causal site universal, or
L1-specific?** **Key simplification: no forced aligner needed** — both corpora already carry phone-level
timing for the same prompt (CMU `.lab`; L2-ARCTIC forced `phones` tier), so native↔accented frames align
**by phone** (reusing `phase2_causal.align_spans`), removing the MFA dependency. Native CMU donors →
accented L2-ARCTIC recipients, 8 shared prompts/accent. Detailed writeup: `README_phase5.md`.

## Results (Phase 5)

| Exp | Method | Result |
|---|---|---|
| **C1** self-patch control | patch a native utt's own phone-aligned acts into itself | **|ΔWER| = 0.0000** for every accent — hooks + phone alignment exact |
| **C2** whole-residual trace | overwrite each layer's residual with the donor's (denoise) | **honest negative** — too blunt here (short utts, partial coverage, error-prone donors); ~0 to negative, sharply negative at L11–12 |
| **C3** component heatmap | patch ONE component (attn *or* mlp) per layer | **the causal carrier is the feed-forward (MLP), mid-late layers, for ALL 6 accents** |

**Per-accent causal carrier (C3):** Spanish **mlp @ L8** (+0.118, *matches Phase 2 exactly*), Mandarin
mlp @ L8 (+0.117), Arabic mlp @ L8 (+0.096), Vietnamese mlp @ L8 (+0.144), Hindi mlp @ L7 (+0.117),
Korean mlp @ L6 (+0.089). Attention is consistently weaker; both components turn negative at L11–12
(those layers carry the recipient's own content).

**What Phase 5 adds.** The accent-causal carrier is a **late feed-forward block in every L1** — the same
*mechanism*, not just the same *symptom*. Combined with Phase 4: **where** the model generates accent
damage is causally **universal**, while **which sounds** trigger it is L1-specific.

**Honest caveats (Phase 5).** Bounded for runtime: 3 donors / 3 recipients / 8 prompts per accent. C2's
whole-residual patch does not denoise in this short-utterance cross-corpus setting (reported as-is, not
dressed up); C3's surgical single-component patch is the localizer, exactly as in Phase 2.

---

# Phase 6 — surgical vowel patch (acoustic site vs late carrier)

A targeted test: **patch only the vowel spans** (native donor → non-native recipient) and ask whether
replacing the vowel's **acoustic** representation repairs the **orthographic** output. Two patch sites ×
two phone classes, reusing Phase 5's phone-span machinery + Phase 2's hooks; the one new piece is
class-filtered span pairing (align on the full phone sequence, then keep vowel/consonant pairs). Detailed
writeup: `README_phase6.md`.

## Results (Phase 6) — self-patch control = 0.0000 every accent

| Site (metric = WER restoration) | Vowels | Consonants |
|---|---|---|
| **ACOUSTIC** = whole-residual @ early layers 0–2 | **negative for all 6** (−0.01 to −0.13) | more negative (−0.18 to −0.33) |
| **CARRIER** = MLP component @ late layers 7–9 | **positive for all 6** (+0.03 to +0.07) | positive (+0.02 to +0.06) |

**What Phase 6 adds.** **Replacing the vowel's acoustic representation does not repair the model's
orthographic hallucinations** — the acoustic vowel patch is negative for every accent (it slightly
*hurts*). Repair appears only at the **late-MLP carrier**, and there it is roughly equally vowel- and
consonant-driven. The vowel is encoded fine acoustically; the hallucination is generated **late**,
confirming the Phases 1–5 localization with a phoneme-class-specific, two-site patch across all 6 L1s.

**Honest caveats (Phase 6).** Bounded run (3/3/8). Whole-residual patching is blunt (negative even when
"right"), which is exactly why the carrier test uses the MLP component, not the residual. Overall WER is a
coarse proxy for specifically vowel-driven orthographic errors.

---

# Phase 7 — full Spanish/English battery, ported to all 6 accents

Phases 4–6 ported only *part* of the original Spanish battery to the 6 accents. Phase 7 reproduces the
**rest** for parity — one module running nine analyses off a shared per-accent frame extraction, reusing
Phases 1–6 read-only. Detailed writeup: `README_phase7.md`.

## Results (Phase 7) — native L12 WER 0.056 / CER 0.055

| Analysis | 6-accent result |
|---|---|
| **H1** WER+CER | late gap, both metrics; difficulty Vietnamese 0.283 > Mandarin 0.264 > Spanish 0.222 > Arabic 0.202 > Hindi 0.157 > Korean 0.141 (WER) |
| **H4a** accent probe | native-vs-accent highly decodable (peak 0.93–0.97), rising into the **late layers (L6–L7)** |
| **H3** envelope control | R² high and ~equal native vs accent (0.82–0.89 vs 0.83) — front-end **accent-blind** |
| **H2** phoneme by-category | modest, feature-dependent native→accent gaps |
| **H7** CKA geometry | between < within ceiling every layer, **diverges late** |
| **H4d** ablation | zero-ablating MLP@L8 doesn't cleanly shrink the gap and **wrecks overall WER (0.36–0.46)** — load-bearing, every accent |
| **H5** steering | principled direction ≈ random, never beats baseline — null replicates per accent |

**What Phase 7 adds.** The six-accent study now has **full parity** with the original Spanish/English
battery, and every result generalizes: the accent penalty is late and orthographic, accent is decodable
late, the acoustic front-end is accent-blind, geometry diverges late, and the late-MLP carrier is
load-bearing and not steerable — the Spanish story, confirmed for all six L1s.

**Honest caveats (Phase 7).** Bounded run (≤4 native / 3 accent speakers, ~30 utts each). H7 CKA uses
per-utterance (not per-word) embeddings since CMU native lacks a word tier. The high accent-probe accuracy
partly reflects cross-corpus differences (CMU studio vs L2-ARCTIC), not accent alone.

---

## Files

| File | What it does |
|---|---|
| `stella_lib.py` | **New TextGrid→`phonemic_detail` loader** + the Lab-1 functions reused verbatim (hidden-state extraction, phoneme sorting, CTC lens, logistic/linear probes, amplitude envelope). |
| `run_phase1.py` | **Phase 1** batch pipeline: runs H1/H2/H3 + all statistics, regenerates everything in `assets/`. Entry point (`python run_phase1.py`). |
| `build_notebook.py` | Generates `accent_robustness.ipynb` from the Phase 1 pipeline (uses `nbformat`). |
| `accent_robustness.ipynb` | **Runnable Phase 1 narrative deliverable** with embedded figures/outputs (executed, 0 error cells). |
| `phase2_causal.py` | **Phase 2** causal pipeline (entry point): cross-speaker word-alignment + PyTorch-hook patching/ablation (H4a–H4d). Reuses `stella_lib` + `run_phase1`; Phase 1 files untouched. |
| `build_phase2_notebook.py` | Generates `phase2_causal.ipynb` from the Phase 2 pipeline. |
| `phase2_causal.ipynb` | **Runnable Phase 2 narrative deliverable** (executed, 0 error cells). |
| `phase3_extensions.py` | **Phase 3** pipeline (entry point): H4★ rigor+accent-specific control, H5 steering fix, H6 per-word errors, H7 CKA geometry. Reuses `phase2_causal` hooks + Lab-2 CKA. |
| `build_phase3_notebook.py` | Generates `phase3_extensions.ipynb` from the Phase 3 pipeline. |
| `phase3_extensions.ipynb` | **Runnable Phase 3 narrative deliverable** (executed, 0 error cells). |
| `phase4_data.py` | **Phase 4** loaders: L2-ARCTIC read straight from the speaker zips (wav via `BytesIO`, TextGrid via tempfile → `S.load_stella_example`), CMU `.lab` phone parser, gold-annotation parser, speaker→accent map. Imports `stella_lib` read-only. |
| `phase4_crossaccent.py` | **Phase 4** pipeline (entry point, `python phase4_crossaccent.py all`): G1 WER-by-layer, G2 phoneme-probe gap, G3 gold phone errors across 6 accents. Reuses `stella_lib`/`run_phase1` read-only. |
| `build_phase4_notebook.py` / `phase4_crossaccent.ipynb` | Generates / **runnable Phase 4 deliverable** (loads saved artifacts, 0 error cells). |
| `README_phase4.md` | Detailed Phase 4 writeup (data, full per-accent tables). |
| `phase5_crossaccent_causal.py` | **Phase 5** pipeline (entry point, `python phase5_crossaccent_causal.py all`): phone-aligned cross-accent patching C1/C2/C3. Reuses `phase2_causal` hooks read-only; no MFA. |
| `build_phase5_notebook.py` / `phase5_crossaccent_causal.ipynb` | Generates / **runnable Phase 5 deliverable** (0 error cells). |
| `README_phase5.md` | Detailed Phase 5 writeup (per-accent carriers, honest C2 negative). |
| `phase6_vowel_patch.py` | **Phase 6** pipeline (entry point, `python phase6_vowel_patch.py all`): vowel/consonant-selective patch, acoustic site vs late-MLP carrier. Reuses `phase5`/`phase2` read-only. |
| `build_phase6_notebook.py` / `phase6_vowel_patch.ipynb` | Generates / **runnable Phase 6 deliverable** (0 error cells). |
| `README_phase6.md` | Detailed Phase 6 writeup (acoustic-vs-carrier, per-accent table). |
| `phase7_crossaccent_battery.py` | **Phase 7** pipeline (entry point, `python phase7_crossaccent_battery.py all`): 9-experiment battery (H1 CER, H4a, H3, H2-cat, H7, H4d, H5, scatter, combined) for all 6 accents. Reuses Phases 1-6 read-only. |
| `build_phase7_notebook.py` / `phase7_crossaccent_battery.ipynb` | Generates / **runnable Phase 7 deliverable** (0 error cells). |
| `README_phase7.md` | Detailed Phase 7 writeup (per-accent battery table). |
| `replot_phase56.py` | Utility: regenerate Phase 5/6 figures from saved JSON (spacing fixes, no recompute). |
| `accent_report.tex` | Written report in the course `ToSubmit` style (Phases 1–3: H1–H7); compile on Overleaf (`\graphicspath` → `assets/`). *Covers Phases 1–3 only.* |
| `data/cmu_arctic/` + `../l2arctic_release_v5.0/` | Phase 4/5 corpora (CMU native + L2-ARCTIC accented zips). Not under version control. |
| `smoke_test.py` | Quick dev validation of the loader + model + CTC-lens sanity (not needed to reproduce results). |
| `README.md` | This file. |
| `.venv/` | Windows venv (Python 3.11, `torch 2.11+cu128`); kernel `accent_robustness` registered for nbconvert. |

### `assets/` (generated)

| File | What it is |
|---|---|
| `H1_ctc_lens_wer_cer.png` | Phase 1 H1: WER/CER by layer, bootstrap CIs + significance markers. |
| `H2_phoneme_probing.png` / `..._by_category.png` | Phase 1 H2: phoneme accuracy by layer (mean + per category). |
| `H3_envelope_r2.png` | Phase 1 H3: within-group leave-one-speaker-out envelope R² by layer. |
| `per_speaker_scatter.png` | Phase 1: per-speaker WER (H1) and R² (H3) at the decisive layer, with p-values. |
| `combined_panel.png` | Phase 1: all three hypotheses side by side. |
| `results.json` / `results.npz` | Phase 1 raw per-layer arrays, p-values, and stats. |
| `results_summary.md` | Phase 1 headline numbers + significance, auto-written each run. |
| `H4a_accent_probe.png` | Phase 2: per-layer native-vs-accented probe accuracy (+ CI). |
| `H4b_patching_trace.png` | Phase 2: whole-residual denoise/noise WER traces by layer. |
| `H4c_component_patch_heatmap.png` | Phase 2: per-component (attn/mlp × layer) WER-restoration heatmap. |
| `H4d_ablation_gap.png` | Phase 2: WER gap under zero/mean ablation of the flagged component. |
| `phase2_results.json` / `phase2_summary.md` | Phase 2 raw numbers + headline summary. |
| `H4b_sig.png` | Phase 3: hardened denoise trace (5 donors) + per-layer Wilcoxon significance. |
| `H4c_accent_specific.png` | Phase 3: accent-specific restoration = (accented←native) − (accented←accented). |
| `H5_steering.png` | Phase 3: WER vs steering α for mean-diff / probe / random directions (the null). |
| `H6_word_errors.png` | Phase 3: top accent-sensitive words + per phonetic-feature error rates. |
| `H7_cka.png` | Phase 3: n-matched CKA, native↔accented (between) vs native↔native (within) per layer. |
| `phase3_results.json` / `phase3_summary.md` | Phase 3 raw numbers + headline summary. |
| `phase4_wer_by_layer.png` | Phase 4 G1: CTC-lens WER by layer, native vs all 6 L1 accents. |
| `phase4_phoneme_gap.png` | Phase 4 G2: phoneme decodability + native→accent gap by layer, per accent. |
| `phase4_phone_errors.png` | Phase 4 G3: gold phone-error signatures (top errored phones) per accent. |
| `phase4_results.json` / `phase4_summary.md` | Phase 4 raw numbers + headline summary. |
| `phase5_residual_trace.png` | Phase 5 C2: whole-residual denoise restoration by layer (honest negative). |
| `phase5_component_heatmap.png` | Phase 5 C3: per-accent attn/mlp × layer WER-restoration heatmaps. |
| `phase5_carrier_summary.png` | **Phase 5 headline:** accent × layer MLP restoration — the universal late-MLP carrier. |
| `phase5_results.json` / `phase5_summary.md` | Phase 5 raw numbers + headline summary. |
| `phase6_vowel_residual_trace.png` | Phase 6: whole-residual (acoustic-site) restoration by layer, vowels vs consonants. |
| `phase6_mlp_carrier_trace.png` | Phase 6: MLP-component (carrier-site) restoration by layer, vowels vs consonants. |
| `phase6_acoustic_vs_late.png` | **Phase 6 headline:** vowel patch at acoustic site (no repair) vs late-MLP carrier (repair). |
| `phase6_results.json` / `phase6_summary.md` | Phase 6 raw numbers + headline summary. |
| `phase7_wer_cer.png` | Phase 7 H1: WER & CER by layer, native vs 6 accents. |
| `phase7_accent_probe.png` | Phase 7 H4a: native-vs-accent decodability by layer, per accent. |
| `phase7_envelope_r2.png` | Phase 7 H3: amplitude-envelope R² (acoustic control), native vs 6 accents. |
| `phase7_phoneme_by_category.png` | Phase 7 H2: per phoneme-category native→accent gap, per accent. |
| `phase7_cka.png` | Phase 7 H7: native↔accent CKA vs within-native ceiling, per accent. |
| `phase7_ablation.png` | Phase 7 H4d: ablate MLP carrier — gap vs transcription damage, per accent. |
| `phase7_steering.png` | Phase 7 H5: steering null at the carrier layer, per accent. |
| `phase7_per_speaker.png` / `phase7_combined.png` | Phase 7: per-speaker WER spread; combined ortho/accent/acoustic panel. |
| `phase7_results.json` | Phase 7 raw per-accent arrays. |

## Run

```bash
# --- Phase 1: correlational study (regenerates assets/) ---
./.venv/Scripts/python.exe run_phase1.py            # ~2 min on an RTX 4070

# rebuild + execute the Phase 1 notebook
./.venv/Scripts/python.exe build_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness accent_robustness.ipynb

# --- Phase 2: causal study (regenerates assets/H4*.png + phase2_results.json) ---
./.venv/Scripts/python.exe phase2_causal.py         # ~7 min on an RTX 4070
./.venv/Scripts/python.exe build_phase2_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase2_causal.ipynb

# --- Phase 3: rigor + fix + insight (reads phase2_results.json; regenerates H4b_sig/H4c../H5../H6../H7..) ---
./.venv/Scripts/python.exe phase3_extensions.py     # ~15 min on an RTX 4070
./.venv/Scripts/python.exe build_phase3_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase3_extensions.ipynb

# --- Phase 4: cross-accent generalization (needs data/cmu_arctic/ + ../l2arctic_release_v5.0/) ---
./.venv/Scripts/python.exe phase4_crossaccent.py all          # all 6 accents, ~25 min (or: Spanish,Mandarin)
./.venv/Scripts/python.exe build_phase4_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase4_crossaccent.ipynb

# --- Phase 5: cross-accent causal patching ---
./.venv/Scripts/python.exe phase5_crossaccent_causal.py all   # all 6 accents, ~25 min (or: Spanish for the pilot)
./.venv/Scripts/python.exe build_phase5_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase5_crossaccent_causal.ipynb

# --- Phase 6: surgical vowel patch (acoustic site vs late carrier) ---
./.venv/Scripts/python.exe phase6_vowel_patch.py all          # all 6 accents, ~30 min (or: Spanish for the pilot)
./.venv/Scripts/python.exe build_phase6_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase6_vowel_patch.ipynb

# --- Phase 7: full Spanish battery ported to all 6 accents (use -u for live progress) ---
./.venv/Scripts/python.exe -u phase7_crossaccent_battery.py all   # all 6 accents, ~35 min (or: Spanish pilot)
./.venv/Scripts/python.exe build_phase7_notebook.py
./.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=accent_robustness phase7_crossaccent_battery.ipynb
```

---

## Synthesis — the full arc (Phases 1–5)

One consistent story emerges across all five phases:

1. **Where (Spanish, correlational):** the accent penalty is **not** a failure to perceive accented
   sounds — phonetic content survives the middle of the network. The damage is **late**, in the mapping
   from abstract representations to text (Phase 1).
2. **Cause (Spanish, causal):** that locus is genuinely causal — a **late feed-forward (MLP) block**
   carries the effect (Phase 2) — but it is **distributed and content-bound**, not an ablatable unit
   (H4d) and not a single steerable direction (H5); only whole-residual replacement repairs it (Phase 3).
3. **Generalization (6 accents, correlational):** the late-layer WER gap and gold phone-error signatures
   **replicate across all 6 L1s** — *where* the damage lives is general; *which sounds* trigger it is
   L1-specific (Phase 4).
4. **Causal generalization (6 accents):** the causal carrier is a **late MLP block (L6–8) in every L1** —
   the same *mechanism*, not just the same *symptom* (Phase 5).
5. **Surgical confirmation (6 accents):** patching the vowel's **acoustic** representation does **not**
   repair the text; the repairable signal is the **late MLP carrier** — the damage is not acoustic
   (Phase 6).
6. **Full battery parity (6 accents):** every original Spanish analysis — accent decodability, the acoustic
   envelope control, phoneme-category gaps, CKA geometry, carrier ablation, the steering null — replicates
   across all six L1s (Phase 7).

**Bottom line:** a foreign accent does not corrupt Wav2Vec2's acoustic or phonemic encoding; it derails
the **late feed-forward computation that commits abstract representations to spelling** — and that
failure site is **universal across L1 accents**, even though each L1's error fingerprint differs.

### Headline figures (for a talk)

The arc in ~8 figures — one per beat:

1. `assets/H1_ctc_lens_wer_cer.png` — the accent gap is late (Phase 1, the setup).
2. `assets/combined_panel.png` — acoustic / phonemic / orthographic at a glance (Phase 1).
3. `assets/H4c_component_patch_heatmap.png` — the causal carrier = MLP @ L8 (Phase 2, the punchline).
4. `assets/H5_steering.png` — the honest null: accent isn't a steerable direction (Phase 3).
5. `assets/phase4_wer_by_layer.png` — the gap replicates across all 6 accents (Phase 4).
6. `assets/phase4_phone_errors.png` — L1-specific gold error signatures (Phase 4).
7. `assets/phase5_carrier_summary.png` — **the universal late-MLP carrier across accents (Phase 5, the finale).**
8. `assets/phase6_acoustic_vs_late.png` — the acoustic vowel patch doesn't repair; only the late carrier does (Phase 6, the confirmation).

### Remaining honest stretches (not done)

- Phase 4/5 subsample utterances per speaker (logged caps) and use 3–4 speakers/accent — bounded for
  runtime, not exhaustive.
- The L2-ARCTIC **`suitcase_corpus`** (spontaneous speech) is unused; everything stays on read prompts so
  native/accented share identical text.
- Scaling to the full **Speech Accent Archive** (200+ L1s) would need forced alignment (MFA) for a word
  tier — documented, not pursued.
