# Phase 5 — Cross-Accent CAUSAL Patching

> Standalone Phase-5 readme. Phases 1–4 are **untouched**; all Phase-5 code is new and only *imports*
> the earlier modules read-only.

## Why
Phase 4 showed **correlationally** that the late-layer accent gap replicates across all 6 L1 accents.
Phase 2 showed **causally** — but for Spanish only, on the SAA "Stella" set — that the carrier is a
**late feed-forward block** (`mlp @ encoder layer 8`). Phase 5 closes the loop: apply Phase 2's
activation-patching method to the L2-ARCTIC accents and ask **is the same causal site universal, or
L1-specific?**

## Key idea — no forced aligner (MFA) needed
Patching needs matched (donor, recipient) frame spans. Both corpora already carry **phone-level timing
for the same ARCTIC prompt** — CMU native via the `.lab`, L2-ARCTIC accented via the forced `phones`
tier — both already in `ex["phonemic_detail"]`. Same sentence ⇒ align **by phone**
(`phase2_causal.align_spans`, index-for-index by label). This is finer and more robust than word
alignment and removes the MFA dependency entirely.

## Method (mirrors Phase 2, reuses its hooks verbatim)
Native CMU **donors** (`bdl, clb, rms`) → accented L2-ARCTIC **recipients** (3 speakers/accent), over 8
shared prompts. Reused read-only from `phase2_causal`: `patch_hook`, `align_spans`, `resample_frames`,
`forward_wer`, `whole_residual_acts`, `component_acts`, `input_values`. New code = the phone-span builder
+ per-accent driver.

- **C1 — self-patch control:** patch a native utterance's *own* phone-aligned activations into itself →
  must reproduce baseline WER (≈0).
- **C2 — whole-residual denoise trace:** overwrite each encoder layer's residual with the donor's
  (phone-aligned) activations; WER restoration by layer.
- **C3 — component heatmap:** patch ONE component (attention vs feed-forward) per layer; the (component,
  layer) with maximum restoration is the causal carrier.

## Results

### C1 — controls pass
Self-patch |ΔWER| = **0.0000 for every accent** → the phone-aligned hooks transplant native activations
faithfully. Phone-span coverage 0.57–0.90 (lower for Vietnamese/Korean, whose phone realizations diverge
more from the native canonical sequence).

### C3 — the causal carrier is universal (`assets/phase5_component_heatmap.png`, `phase5_carrier_summary.png`)
**Every L1's causal accent carrier is the feed-forward (MLP), localized to the mid-late layers:**

| Accent | Carrier | Restoration |
|---|---|---|
| Arabic | mlp @ L8 | +0.096 |
| Mandarin | mlp @ L8 | +0.117 |
| Hindi | mlp @ L7 | +0.117 |
| Korean | mlp @ L6 | +0.089 |
| Spanish | mlp @ L8 | +0.118 |
| Vietnamese | mlp @ L8 | +0.144 |

Four of six land at **exactly L8 — the same layer Phase 2 flagged for Spanish** on a different corpus
via a different alignment (phone vs word). Hindi (L7) and Korean (L6) sit one or two layers earlier.
Attention is consistently weaker than MLP, and **both components turn strongly negative at L11–L12**
(patching the final layers' components *hurts*, because they carry the recipient's own content).

### C2 — whole-residual is too blunt here (honest negative)
Whole-residual patching does **not** denoise in this setting — restoration is ≈0 to negative at every
layer and sharply negative at L11–L12. Expected: short utterances, large donor/recipient duration
differences (lossy resampling), ~0.83 mean coverage (boundary frames stay accented), and native donors
that are not error-free. This matches Phase 2's own caveat that whole-residual patching is blunt; the
clean localization comes from the **surgical C3** patch — exactly the experiment Phase 2 relied on.

## Takeaway
The accent-causal carrier is a **late feed-forward block in every L1 (L6–L8, mostly L8)**. Combined with
Phase 4: **where** the model's accent damage is generated is **universal**; **which sounds** trigger it
is L1-specific. Phase 5 is the causal complement to Phase 4's correlational generalization — the same
*mechanism*, not just the same *symptom*.

## Files (all new; Phases 1–4 untouched)
- `phase5_crossaccent_causal.py` — phone-span builder + C1–C3 driver (`python phase5_crossaccent_causal.py all|Spanish`).
- `build_phase5_notebook.py` → `phase5_crossaccent_causal.ipynb` (presentation notebook, 0 error cells).
- `assets/phase5_residual_trace.png`, `phase5_component_heatmap.png`, `phase5_carrier_summary.png`,
  `phase5_results.json`, `phase5_summary.md`.

## Run
```bash
.venv/Scripts/python.exe phase5_crossaccent_causal.py Spanish   # pilot (validates vs Phase 2)
.venv/Scripts/python.exe phase5_crossaccent_causal.py all       # all 6 accents (~25 min on a 4070)
.venv/Scripts/python.exe build_phase5_notebook.py               # rebuild the notebook
```
