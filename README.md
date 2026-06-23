# Accent Robustness of Wav2Vec2's Layerwise Speech Hierarchy — Phases 1–3

Self-directed mini-project for *Interpretability & Explainability in AI* (MSc AI, UvA),
extending Workshop 3. The project has three phases:

- **Phase 1 — correlational:** *where* in the layer stack does a foreign accent hurt the model?
- **Phase 2 — causal:** do those layers/components actually *cause* the errors, or just correlate?
- **Phase 3 — rigor, a fix, and insight:** an accent-specific control + significance for Phase 2; a
  (failed, honestly-reported) training-free steering fix; which sounds break; and a geometry lens.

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
| `accent_report.tex` | Written report in the course `ToSubmit` style (Phases 1–3: H1–H7); compile on Overleaf (`\graphicspath` → `assets/`). |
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
```

---

## Possible extension — cross-accent generalization (Phase 4, not yet built)

Everything above uses a **single** accent (Spanish, n=20, one paragraph). The natural next question is
**generalization**: do the findings — late-layer WER localization, the late feed-forward carrier, the
cluster / voiced-final error pattern — hold for *other* L1 accents, or does each first language break
the hierarchy differently? Two public corpora make this a clean next step, both compatible with the
existing loader:

- **[L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/)** — 24 non-native speakers across **6 L1
  accents** (Arabic, Mandarin, Hindi, Korean, Spanish, Vietnamese; 4 each). Ships forced-aligned Praat
  `words`+`phones` TextGrids that `stella_lib`'s loader reads **as-is**, plus **manual phone-error
  annotations** (substitution / deletion / addition) that would upgrade H6 from a word-level proxy to
  ground truth. CC BY-NC, free registration.
- **[CMU ARCTIC](http://festvox.org/cmu_arctic/)** — native US-English speakers reading the **same
  prompts**, giving a parallel native baseline (free).

A "Phase 4" would re-run **WER-by-layer** and the **phoneme-probe gap** for all six accents vs native,
and add **per-accent phone-error signatures** from the gold annotations — with Spanish appearing in
*both* corpora as a built-in cross-dataset check. Cross-accent *causal* patching is a further stretch
(it needs native word alignment, i.e. running Montreal Forced Aligner on CMU ARCTIC). The data must be
downloaded into `accent_robustness/data/` first; the rest reuses the existing pipeline.
