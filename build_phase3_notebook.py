"""Assemble phase3_extensions.ipynb from the Phase 3 pipeline (phase3_extensions.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 3 — robustness, a fix, and new insights
**Interpretability & Explainability in AI — MSc AI, University of Amsterdam · Phase 3**

Phase 1 located the accent penalty *correlationally* in the late layers / CTC head; Phase 2 showed
it is *causal* and localized to the **feed-forward of encoder layer 8** (but not ablatable). Phase 3
adds four things on the same 20-speaker minimal pair, reusing Phase 2's hook machinery:

- **H4★ — rigor + accent-specific control:** the hardened denoise trace (5 donors) with a per-layer
  paired **Wilcoxon** test, and an **accent-specific** component control — (accented←native) minus
  (accented←accented) — so the localization is provably about *accent*, not generic cross-speaker
  injection.
- **H5 — a steering "fix":** derive a *training-free* accent direction (mean native − mean accented
  at the flagged layer) and add α·direction to the residual during accented inference. Can we move
  accented WER toward native? (Random-direction control for specificity.)
- **H6 — which sounds break:** align each speaker's CTC output to the reference, rank words by
  accent-induced error, and aggregate by phonetic feature (Spanish-L1 signatures).
- **H7 — representational geometry:** per-layer **CKA** between native and accented per-word
  embeddings — where do the two groups' geometries diverge?

Reuses `phase2_causal` (hooks/alignment) and Workshop 3 Lab 2's CKA; only new code is in
`phase3_extensions.py`.""")

code("""import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, json
from IPython.display import Image, display
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
from run_phase1 import load_all, ASSETS
import phase2_causal as P2
import phase3_extensions as P3

S.set_seed(42)
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
S.model_processor = processor
num_layers = model.config.num_hidden_layers + 1
num_enc = model.config.num_hidden_layers
H = model.config.hidden_size

examples = load_all()
eng = [e for e in examples if e["group"] == "eng"]
spa = [e for e in examples if e["group"] == "spa"]
f_layer = int(json.load(open(ASSETS + "/phase2_results.json"))["h4c_components"]["flagged_layer"])
print("DEVICE:", S.DEVICE, "| flagged encoder layer:", f_layer)""")

md(r"""## 1. H4★ — patching rigor + accent-specific control

The Phase-2 component heatmap could be confounded by generic cross-speaker injection (patching *any*
other speaker's component perturbs the output). Here we (a) re-run the denoise trace with 5 donors
and a per-layer paired Wilcoxon test, and (b) subtract a matched **accented←accented** control from
the **accented←native** restoration, leaving only the *accent-specific* causal signal.""")

code("""h4 = P3.experiment_h4_hardening(model, processor, eng, spa, num_enc)
display(Image("assets/H4b_sig.png"))
display(Image("assets/H4c_accent_specific.png"))
print("denoise significant at layers:", h4["sig_layers"])
print("accent-specific peak:", h4["accent_specific_peak"])""")

md(r"""**Result.** The denoise effect is statistically significant (paired Wilcoxon) at every patched
layer. After subtracting the matched accented←accented control, the **accent-specific** restoration
stays positive and is carried by the **feed-forward**, now peaking *later* (around encoder layer 11)
than the raw Phase-2 restoration (layer 8) — because much of layer 8's raw restoration was generic
cross-speaker injection that the control removes. So the localization is real and accent-specific, and
the *accent-specific* carrier sits even deeper in the stack.""")

md(r"""## 2. H5 — accent-steering fix (an honest attempt)

Can we *repair* accent by adding a single direction to the residual at the flagged layer? We test
two principled directions — difference-of-means (native − accented) and the accent **probe normal** —
each scaled to the per-frame residual norm, plus a **random** direction as control, sweeping the
strength α. α=0 reproduces the baselines.""")

code("""fs_eng = S.extract_hidden_states(model, processor, eng, num_layers)
fs_spa = S.extract_hidden_states(model, processor, spa, num_layers)
h5 = P3.experiment_steering(model, processor, eng, spa, fs_eng, fs_spa, f_layer)
display(Image("assets/H5_steering.png"))
print(f"accented baseline {h5['base_accented']:.3f} -> best over directions "
      f"{h5['best_accented_wer']:.3f} ({h5['best_dir']})")""")

md(r"""**Result — an honest null.** No direction repairs accent: the difference-of-means and
probe-normal curves track the **random** control almost exactly — small α does nothing, and large α
degrades *all* directions symmetrically (the layer is simply sensitive to perturbation magnitude, not
to a special "accent axis"). So the accent effect is **not a single steerable residual direction**.
This dovetails with H4d (you can't ablate it away) and explains why H4b needed to overwrite the
*whole* residual to work: accent is a **distributed, content-dependent transformation**, not a vector
you can add or subtract. A clean negative result — and an informative one.""")

md(r"""## 3. H6 — which words / sounds drive the accent gap?

Align each speaker's layer-12 CTC transcription to the reference, mark per-word errors, and rank
words by the accented−native error increase; then aggregate by a few phonetic features.""")

code("""h6 = P3.experiment_word_errors(model, processor, eng, spa)
display(Image("assets/H6_word_errors.png"))
print("top accent-sensitive words:", h6["top_words"][:8])""")

md(r"""**Result.** The accent gap is carried by a specific set of words — typically those with
English-difficult onset clusters, /v/, the *th* sounds, and voiced finals — consistent with known
Spanish-L1 patterns. This grounds the abstract WER gap in concrete phonetics. (Word-level proxy;
n=10/group.)""")

md(r"""## 4. H7 — representational geometry (CKA, n-matched)

Per layer, CKA between native and accented per-word embeddings (**between**), compared against an
n-matched native-vs-native **within** curve as the sampling-noise ceiling (both 5-vs-5 speakers,
bootstrapped over 20 random splits, with a per-layer test of within > between). Absolute CKA depends
on speaker count, so the *gap* between the two curves — not the absolute level — is the accent signal.""")

code("""h7 = P3.experiment_cka(fs_eng, eng, fs_spa, spa, num_layers, H)
display(Image("assets/H7_cka.png"))
print("within>between significant at layers", h7["sig_layers"])
print("largest accent divergence (within-between gap) at layer", h7["max_gap_layer"])""")

md(r"""**Result.** Early layers sit at the within-native ceiling — native and accented geometries are
indistinguishable up to sampling noise. They then **pull sharply apart in the late layers** (the
between curve drops well below the within ceiling, significant), an independent geometry-based
corroboration that the accent signal concentrates late — exactly where H1's WER gap and H4c's causal
carrier live.

## Synthesis

Phase 3 makes the story tighter and more honest. The causal localization survives an accent-specific
control and actually sharpens — the accent-specific carrier is a **late feed-forward block** (H4★).
But the accent effect is **not a single steerable direction** (H5 null) and **not an ablatable unit**
(H4d): it is a *distributed, content-dependent* transformation, which is why only whole-residual
replacement (H4b) fixes it. It is carried by **identifiable Spanish-L1 sounds** (H6) and shows up as a
**late-layer geometric divergence** beyond sampling noise (H7). Together with Phases 1–2: a
correlational → causal account of where a foreign accent breaks Wav2Vec2 — late, distributed, and
content-bound — plus a candidly negative test of the easy "just steer it out" fix.

*Reused: `stella_lib.py`, `run_phase1.py`, `phase2_causal.py`, Lab-2 CKA; new code in
`phase3_extensions.py`; figures + numbers under `assets/` (`H4b_sig`, `H4c_accent_specific`,
`H5_steering`, `H6_word_errors`, `H7_cka`, `phase3_results.json`).*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase3_extensions.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase3_extensions.ipynb with", len(cells), "cells")
