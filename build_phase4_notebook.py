"""Assemble phase4_crossaccent.ipynb from the saved Phase 4 artifacts.

This is a PRESENTATION notebook: the heavy GPU compute lives in
phase4_crossaccent.py (run once, ~25 min for all 6 accents) and writes
assets/phase4_*.png + phase4_results.json. The notebook loads those and
renders the figures + headline numbers, so it executes in seconds with 0
error cells. Phase 1-3 files are untouched.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 4 - cross-accent generalization (L2-ARCTIC + CMU ARCTIC)
**Interpretability & Explainability in AI - MSc AI, University of Amsterdam - Phase 4**

Phases 1-3 asked *where* a single (Spanish) accent breaks Wav2Vec2 and found the damage is
**late, distributed, content-bound**. Phase 4 asks whether that picture **generalizes** across L1
accents, on a completely different corpus:

- **L2-ARCTIC V5.0** - 24 non-native speakers in **6 L1 accents** (Arabic, Mandarin, Hindi, Korean,
  Spanish, Vietnamese; 4 each), with forced-aligned `words`+`phones` TextGrids and a **gold
  phone-error annotation** subset (150 utts/speaker, manually transcribed).
- **CMU ARCTIC** - 4 native US speakers (bdl/clb/rms/slt) reading the **same ARCTIC prompts**: the
  matched native baseline.

Three generalization experiments (`phase4_crossaccent.py`), all reusing the Phase 1-3 code read-only:

- **G1 - WER by layer:** does the late-layer collapse + accent gap replicate per L1?
- **G2 - phoneme-probe gap by layer:** probes trained on native CMU frames, tested on held-out native
  vs each accent - does the gap behave the same way per L1?
- **G3 - gold phone-error signatures:** per-accent top errored phones / substitutions from the gold
  annotations (replaces Phase 3's *word-level* proxy with ground truth); cross-check Spanish vs SAA H6.

Data is read straight out of the L2-ARCTIC speaker zips (no bulk extraction). The native CMU phone
labels come from Festival `.lab` files.""")

code("""import json, os
from IPython.display import Image, display

ASSETS = "assets"
R = json.load(open(os.path.join(ASSETS, "phase4_results.json"), encoding="utf-8"))
accents = R["accents"]
print("Accents:", accents)
print("G1 utts/speaker:", R["g1_utts"], "| G2 utts/speaker:", R["g2_utts"])""")

md(r"""## 1. G1 - CTC-lens WER by layer (native vs each L1 accent)

One line per group. The native curve should collapse to a low WER in the late layers; each accent
should track it early and then lag in the late layers (the accent penalty is orthographic / late).""")

code("""display(Image(os.path.join(ASSETS, "phase4_wer_by_layer.png")))
nat = R["G1_wer_by_layer"]["native"]["mean"][-1]
print(f"native (CMU) layer-12 WER = {nat:.3f}")
for a in accents:
    g = R["G1_wer_by_layer"][a]
    print(f"  {a:11s} layer-12 WER {g['mean'][-1]:.3f}  gap {g['layer12_gap']:+.3f}")""")

md(r"""**Result.** The native baseline collapses to ~0.05 WER by layer 10-12 (sanity: loader + CTC lens
are wired correctly), and **every** L1 accent reproduces the Phase-1 pattern - curves are
indistinguishable through the early/middle layers (all near WER 1.0, carrying no text) and then the
accent gap **opens up in the late layers**. The size of the layer-12 gap orders the accents by how
hard each L1 is for the model. (Per-speaker n=4, so the *gap magnitude* is the signal; the
"first-significant layer" is unreliable at this n and is not over-interpreted.)""")

md(r"""## 2. G2 - phoneme-probe gap by layer

Probes (per phoneme category) trained on **native** CMU frames, tested on held-out native vs each
accent (leave-one-native-speaker-out, averaged). Left: raw decodability; right: the native->accent
**gap** per layer.""")

code("""display(Image(os.path.join(ASSETS, "phase4_phoneme_gap.png")))
for a in accents:
    g = R["G2_phoneme_gap"][a]
    print(f"  {a:11s} gap  L0 {g['gap_layer0']:+.3f} -> L12 {g['gap_layer12']:+.3f}")""")

md(r"""**Result.** Native phoneme decodability rises to ~0.98 mid-stack; every accent sits below it. The
native->accent **gap is U-shaped** in depth for most L1s: largest at the input and again at layers
11-12, with a **minimum around layers 8-9** where phoneme abstraction peaks - the model partially
*normalizes* accent mid-stack, then the gap re-widens at the orthographic end (exactly where G1's WER
gap explodes). This is a more detailed picture than Phase-1 H2's single "narrows with depth" curve, and
it is largely consistent across the six L1s.""")

md(r"""## 3. G3 - gold phone-error signatures by L1 accent

From the L2-ARCTIC **gold** `annotation/` tier (`canonical,perceived,tag`, tag in {s,d,a}). Per accent:
the most-errored canonical phones (bars) and the top substitution pairs (printed).""")

code("""display(Image(os.path.join(ASSETS, "phase4_phone_errors.png")))
for a in accents:
    g = R["G3_phone_errors"][a]
    subs = ", ".join(f"{s}({c})" for s, c in g["top_substitutions"][:6])
    print(f"  {a:11s} {g['n_errors']} errors / {g['n_utts']} utts ({g['errors_per_utt']}/utt)")
    print(f"      top subs: {subs}")""")

md(r"""**Result.** Each L1 has a recognizable signature. Shared hard-for-everyone English phones (the
*th* sounds `dh`/`th`, voiced `z`/`v`) sit near the top for all accents, but the **accent-specific**
pattern is clear: Spanish leans on vowel tensing (`ih->iy`, `ae->aa`) and voiced finals (`z->s`);
Mandarin adds liquids (`l`,`r`) and final-nasal `n->ng`; etc. The Spanish signature **cross-validates
the SAA H6 word-level proxy** (clusters / *th* / voiced finals) with ground-truth phone labels on an
independent corpus.

## Synthesis

Phase 4 promotes the single-accent Phase 1-3 story to a **cross-accent** finding: the late-layer
orthographic WER collapse + accent gap (G1) and the late re-widening of the phoneme gap (G2) **replicate
across all six L1 accents** on a different corpus with a proper native baseline, while the **gold**
phone-error signatures (G3) show each L1 breaks a *partly shared, partly idiosyncratic* set of sounds.
Where the model's accent damage *lives* (late, distributed) is general; *which sounds* trigger it is
L1-specific.

*New code only: `phase4_data.py` (zip/`.lab` loaders), `phase4_crossaccent.py` (G1-G3),
`build_phase4_notebook.py`. Phase 1-3 files untouched; reused read-only via `import stella_lib`,
`import phase4_data`, and `from run_phase1 import ...`. Artifacts under `assets/phase4_*`.*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase4_crossaccent.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase4_crossaccent.ipynb with", len(cells), "cells")
