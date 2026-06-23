# Phase 6 — Vowel-Selective Patch: Acoustic Site vs Late Carrier

> Standalone Phase-6 readme. Phases 1–5 are **untouched**; all Phase-6 code is new and only *imports*
> the earlier modules read-only.

## Why
A targeted causal test prompted by a direct question: **if we surgically patch only the vowel spans —
taking a native donor's activations and inserting them into a non-native recipient's forward pass — does
replacing the vowel's *acoustic* representation repair the model's downstream *orthographic*
hallucinations?** Phases 1 & 4 predict no: the vowel *content* is preserved early (Spanish's signature
error `ih→iy` is a late orthographic confusion, not a failure to encode the vowel acoustically), and the
damage is generated late (Phase 5's MLP carrier).

## Method
Native CMU donors → accented L2-ARCTIC recipients (3/3/8 donors/recipients/prompts per accent), reusing
Phase 5's phone-span builder, prompt sampling, and donor/recipient prep, and Phase 2's patch hooks. The
**one new piece** is class-filtered span pairing: `aligned_pairs_by_class` aligns on the **full** phone
sequence first (so donor/recipient vowels stay correctly paired across the odd consonant insert/delete),
then keeps only the wanted class. `VOWELS` = the full ARPABET vowel inventory incl. reduced `ax/axr/ix`.

Two patch **sites** × two phone **classes**, measuring WER restoration (accented baseline − patched):
- **ACOUSTIC site** = whole-residual at the **early** layers (0–2), where Phase 1 located acoustic detail
  — the literal "acoustic representation of the vowel."
- **CARRIER site** = the **MLP component** at the **late** layers (7–9) — Phase 5's causal carrier, where
  the surgical component patch actually restores WER (whole-residual is too blunt and only hurts).
- **classes:** vowels vs consonants (specificity control).

## Results (`assets/phase6_acoustic_vs_late.png`)

Self-patch control = **0.0000** for every accent (hooks + phone alignment exact). The pattern is
identical across all six L1s:

| Accent | Vowel @ ACOUSTIC | Cons @ ACOUSTIC | Vowel @ CARRIER | Cons @ CARRIER |
|---|---|---|---|---|
| Arabic | −0.081 | −0.330 | +0.043 | +0.019 |
| Mandarin | −0.133 | −0.263 | +0.042 | +0.019 |
| Hindi | −0.074 | −0.223 | +0.065 | +0.034 |
| Korean | −0.013 | −0.176 | +0.031 | +0.045 |
| Spanish | −0.098 | −0.239 | +0.047 | +0.050 |
| Vietnamese | −0.012 | −0.175 | +0.073 | +0.062 |

- **The acoustic vowel patch never repairs** — restoration is negative for every accent (it slightly
  *hurts*; the consonant acoustic patch hurts even more, since consonants are more numerous and carry
  more of the residual).
- **Repair appears only at the late-MLP carrier** — positive for every accent.
- At the carrier the signal is **roughly equally vowel- and consonant-driven** (vowels ≥ consonants for
  4/6 accents despite ~8 vowel spans/utterance — so per-span, vowels are efficient carriers of the *late*
  accent signal, not the early acoustic one).

## Takeaway
**Replacing the vowel's acoustic representation does not repair the model's orthographic hallucinations.**
The vowel is encoded fine acoustically; the hallucination is generated **late**, at the MLP carrier —
exactly where Phases 1–5 localized it, and now confirmed with a phoneme-class-specific, two-site patch
across all 6 accents. This is the surgical complement to the whole-utterance patching of Phases 2 and 5.

**Honest caveats.** Bounded run (3 donors / 3 recipients / 8 prompts per accent). Whole-residual patching
is blunt (negative even when "right"), which is *why* the carrier test uses the MLP component. The metric
is overall WER — a coarse proxy for specifically "vowel-driven" orthographic errors.

## Files (all new; Phases 1–5 untouched)
- `phase6_vowel_patch.py` — vowel/consonant span filtering + two-site driver (`python phase6_vowel_patch.py all|Spanish`).
- `build_phase6_notebook.py` → `phase6_vowel_patch.ipynb` (presentation notebook, 0 error cells).
- `assets/phase6_vowel_residual_trace.png` (acoustic-site trace), `phase6_mlp_carrier_trace.png`
  (carrier-site trace), `phase6_acoustic_vs_late.png` (headline), `phase6_results.json`, `phase6_summary.md`.

## Run
```bash
.venv/Scripts/python.exe phase6_vowel_patch.py Spanish   # pilot
.venv/Scripts/python.exe phase6_vowel_patch.py all       # all 6 accents (~30 min on a 4070)
.venv/Scripts/python.exe build_phase6_notebook.py        # rebuild the notebook
```
