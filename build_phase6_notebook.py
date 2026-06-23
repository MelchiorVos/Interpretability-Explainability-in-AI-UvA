"""Assemble phase6_vowel_patch.ipynb from saved Phase 6 artifacts.

Presentation notebook: heavy GPU patching lives in phase6_vowel_patch.py and writes
assets/phase6_*.png + phase6_results.json. The notebook loads those and renders figures +
headline numbers, executing in seconds with 0 error cells. Phase 1-5 files untouched.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 6 - vowel-selective acoustic patch
**Interpretability & Explainability in AI - MSc AI, University of Amsterdam - Phase 6**

A targeted causal test. We **surgically patch only the vowel spans** - taking a native donor's
activations and inserting them into a non-native recipient's forward pass - and ask: does replacing the
vowel's representation at the **early (acoustic) layers** repair the recipient's downstream **orthographic**
output (WER)? Or is the vowel's acoustic encoding already fine, with the hallucination generated late?

**Hypothesis** (from Phase 1 & Phase 4): the vowel *content* is largely preserved early - Spanish's
signature error `ih->iy` is a late orthographic confusion, not a failure to encode the vowel acoustically
- so an **early acoustic vowel patch should not repair much**, while patching vowels near the late-MLP
carrier (Phase 5) should. We patch vowels (and consonants, as a specificity control) at every encoder
layer and compare **EARLY (layers 0-2, acoustic)** vs **LATE (layers 7-9)** restoration.

Only-new code is `phase6_vowel_patch.py`; it reuses `phase5_crossaccent_causal` (phone spans, prompt
sampling, donor/recipient prep) and `phase2_causal` (patch hooks) read-only. Phases 1-5 untouched. The
one new piece: align on the full phone sequence, then keep only vowel (or consonant) pairs.""")

code("""import json, os
from IPython.display import Image, display
ASSETS = "assets"
R = json.load(open(os.path.join(ASSETS, "phase6_results.json"), encoding="utf-8"))
accents = R["accents"]
print("Accents:", accents)
print("vowels:", R["vowels"])
print("EARLY (acoustic) layers:", R["early_layers"], "| LATE layers:", R["late_layers"])""")

md(r"""## 1. ACOUSTIC site — whole-residual patch at the early layers

Patch the vowel spans (solid) and, as a control, the consonant spans (dashed) with the native donor's
**whole-residual** activations, at each layer. Green band = early/acoustic layers (0-2), where Phase 1
located acoustic detail; purple = late. (Whole-residual patching is blunt — it tends to *hurt* — so this
is the literal test of "replace the vowel's acoustic representation"; the carrier test is in section 2.)""")

code("""display(Image(os.path.join(ASSETS, "phase6_vowel_residual_trace.png")))
for a in accents:
    r = R["results"][a]
    print(f"  {a:11s} self-patch |dWER|={r['self_patch_ctrl']:.4f}  vowel-pairs/utt~{r['vowel_pairs_mean']:.1f}")""")

md(r"""## 2. CARRIER site — MLP-component patch (where repair actually lives)

Phase 5 showed the repairable accent signal lives in the **feed-forward (MLP) component**, not the whole
residual. So here we patch ONLY the MLP, vowels vs consonants, by layer — to see whether the late-MLP
carrier's accent effect is **vowel- or consonant-driven**.""")

code("""display(Image(os.path.join(ASSETS, "phase6_mlp_carrier_trace.png")))""")

md(r"""## 3. The contrast — acoustic site vs late carrier""")

code("""display(Image(os.path.join(ASSETS, "phase6_acoustic_vs_late.png")))
print(f"{'accent':12s} {'vow@ACOUSTIC':>13s} {'vow@CARRIER':>12s} {'cons@CARRIER':>13s}")
for a in accents:
    r = R["results"][a]
    print(f"{a:12s} {r['acoustic_vowel']:+13.3f} {r['carrier_vowel']:+12.3f} {r['carrier_cons']:+13.3f}")""")

md(r"""**Result.** The **acoustic** vowel patch (early whole-residual) does **not** repair the text —
restoration is ~0 or negative — so replacing the vowel's *acoustic* representation does not undo the
model's orthographic hallucinations. Any positive repair lives at the **late-MLP carrier**, and the
vowel-vs-consonant bars there show how much of that carrier signal is vowel-driven. This confirms the
hypothesis from Phases 1 & 4: the vowel is encoded fine acoustically; the hallucination is generated
**late**. (Caveat: bounded run — 3 donors / 3 recipients / 8 prompts per accent; whole-residual patching
is blunt and turns negative at the last layers, which carry the recipient's own content; the metric is
overall WER, a coarse proxy for "vowel-driven" orthographic errors.)

## Synthesis
Phase 6 sharpens the mechanism with a phoneme-class-specific, two-site patch: a foreign accent does
**not** break the *acoustic* encoding of vowels — patching that representation back to native does not
undo the downstream text errors. The repairable signal sits at the **late-MLP carrier** (Phase 5),
exactly where Phases 1-5 localized the damage. The surgical complement to the whole-utterance patching
of Phases 2 and 5.

*New code only: `phase6_vowel_patch.py` (vowel/consonant span filtering + early-vs-late driver, reusing
`phase5_crossaccent_causal` + `phase2_causal` hooks read-only), `build_phase6_notebook.py`. Phases 1-5
untouched. Artifacts under `assets/phase6_*`.*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase6_vowel_patch.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase6_vowel_patch.ipynb with", len(cells), "cells")
