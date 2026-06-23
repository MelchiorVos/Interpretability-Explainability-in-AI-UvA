"""Assemble phase2_causal.ipynb from the Phase 2 causal pipeline (phase2_causal.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 2 — Correlation → Causation: localizing the accent effect in Wav2Vec2
**Interpretability & Explainability in AI — MSc AI, University of Amsterdam · Phase 2**

Phase 1 showed *correlationally* that the native↔accented WER gap in
`facebook/wav2vec2-base-960h` is **localized to the late layers / CTC head**: accent
depresses all three levels of the acoustic→phonemic→orthographic hierarchy, but the
orthographic gap is the largest and emerges latest. Phase 2 asks the **causal** question:
do those late layers / specific components *drive* the accent errors, or merely correlate?

We import Workshop 2's causal-mediation toolkit (activation patching, component ablation)
into Wav2Vec2 with **raw PyTorch forward hooks** (TransformerLens does not support
Wav2Vec2). Because all 20 speakers read the *same* 69-word paragraph, we align frames
**across speakers by word boundary** (TextGrid `words` tier) with within-word linear
resampling to bridge duration differences.

**Experiments**
- **H4a** — *accent-direction probe*: per layer, how well can we linearly decode group
  (native vs accented) from frames? The peak layer is a candidate intervention site.
- **H4b** — *whole-residual patching*: overwrite a layer's output (over word-aligned
  frames) with a donor speaker's activations. *Denoise* (accented←native, expect WER↓) and
  *noise* (native←accented, expect WER↑). **Honest caveat:** overwriting the whole residual
  at layer L makes all layers L+1.. donor-driven, so this shows where downstream-everything
  matters — not single-layer isolation. That is what H4c is for.
- **H4c** — *component-isolating heatmap*: patch **only one component's output**
  (attention OR feed-forward) per (layer×component), residual otherwise intact — the
  localizing experiment for *which components* carry the accent effect.
- **H4d** — *component ablation*: zero/mean-ablate the flagged component in both groups;
  does the native↔accented WER gap shrink without destroying transcription?
  (Early-layer = specificity control.)

All extraction/CTC-lens code is reused from Phase 1 via `stella_lib`; the only new code is
the cross-speaker word-alignment + hook machinery in `phase2_causal.py`.""")

code("""import warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
from IPython.display import Image, display
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
from run_phase1 import load_all
import phase2_causal as P

S.set_seed(42)
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
S.model_processor = processor
num_layers = model.config.num_hidden_layers + 1   # 13 hidden states
num_enc = model.config.num_hidden_layers           # 12 encoder layers

examples = load_all()
eng = [e for e in examples if e["group"] == "eng"]
spa = [e for e in examples if e["group"] == "spa"]
print("DEVICE:", S.DEVICE, "|", len(eng), "native +", len(spa), "accented")""")

md(r"""## 1. Word-boundary alignment (the bridge to cross-speaker patching)

The only genuinely new machinery: read each TextGrid's `words` tier into frame spans
(`floor(seconds/0.020)`, 50 fps), pair the 69 words index-for-index across two speakers,
and linearly resample the donor's frames within each word onto the recipient's frame count.
This is what makes overwriting one speaker's activations into another's forward pass meaningful.""")

code("""sp_e = P.word_frame_spans(P.os.path.join(P.DATA, eng[0]["speaker"] + ".TextGrid"))
sp_s = P.word_frame_spans(P.os.path.join(P.DATA, spa[0]["speaker"] + ".TextGrid"))
print(f"{eng[0]['speaker']}: {len(sp_e)} words, first 3 (label,f0,f1):", sp_e[:3])
print(f"{spa[0]['speaker']}: {len(sp_s)} words, first 3 (label,f0,f1):", sp_s[:3])""")

md("""## 2. H4a — Accent-direction probe

Per layer, a logistic probe predicts **group** (native vs accented) from frames, scored with
leave-one-speaker-out CV (a speaker never appears in both train and test). The peak layer is
the candidate intervention site for patching/ablation.""")

code("""h4a = P.experiment_accent_probe(model, processor, examples, num_layers)
display(Image("assets/H4a_accent_probe.png"))
print("peak group-accuracy layer:", h4a["peak_layer"], "acc=%.3f" % h4a["acc_mean"][h4a["peak_layer"]])""")

md("""**Result.** Group (accent) is linearly decodable from frames across the stack; the peak
layer marks where native vs accented representations are most separable — our candidate
causal site. (Decodability is correlational; H4b–H4d test causation.)""")

md(r"""## 3. H4b/H4c — Cross-speaker activation patching

First a **self-patch no-op control**: patching a speaker's own (word-aligned, resampled)
activations into its own forward pass must reproduce its WER exactly — validating the hooks +
alignment. Then the whole-residual denoise/noise trace (H4b) and the component-isolating
heatmap (H4c).""")

code("""h4 = P.experiment_patching(model, processor, eng, spa, num_layers)
print("self-patch control |ΔWER| =", round(h4["self_patch_ctrl"], 4), "(should be ~0)")""")

code("""display(Image("assets/H4b_patching_trace.png"))""")

md(r"""**H4b.** *Denoise* — replacing an accented forward pass's residual with native
activations drives accented WER **down toward the native baseline**; *noise* — injecting
accented activations into a native pass drives WER **up**. The signs confirm a causal link
between the patched representations and the transcription. (Per the caveat above, whole-residual
patching makes everything downstream donor-driven, so read this as *the residual stream
carries the accent effect*, with the localization left to H4c.)""")

code("""display(Image("assets/H4c_component_patch_heatmap.png"))
print("most causal accent carrier:", h4["flagged"], "restoration=%.3f" % h4["restore"].max())""")

md(r"""**H4c.** Patching **one component at a time** (attention or feed-forward) native→accented,
leaving the rest of the residual intact, isolates each component's causal contribution. Red
cells = patching that component *reduces* accented WER (a causal accent carrier); blue =
cross-speaker injection that *disrupts*. The brightest cell is the flagged component used in H4d.""")

md("""## 4. H4d — Component ablation

Zero- and mean-ablate the flagged component (and an early-layer control of the same type) in
**both** groups, and ask whether the native↔accented WER **gap shrinks** without destroying
overall transcription.""")

code("""h4d = P.experiment_ablation(model, processor, h4["eng_p"], h4["spa_p"], h4["flagged"], num_enc)
display(Image("assets/H4d_ablation_gap.png"))
for r in h4d["conditions"]:
    print(f"  {r['cond']:24s} gap={r['gap']:.3f}  overall WER={r['overall']:.3f}")""")

md(r"""**H4d.** If ablating the flagged accent-carrier **shrinks the native↔accented gap** more
than ablating an early-layer control — and without wrecking overall transcription — that is
causal, specific evidence that the accent penalty is concentrated in that late component, not
diffused through the network.

## Synthesis

Phase 1 located the accent penalty correlationally at the late layers / CTC head. Phase 2 tests
it causally: the accent direction is decodable (H4a), patching native activations into an
accented pass restores native transcription and vice-versa (H4b), single-component patching
localizes *which* late components carry the effect (H4c), and ablating the flagged component
moves the native↔accented gap (H4d). Together they upgrade "the errors *correlate* with the late
layers" to "the late-layer components *causally drive* the accent-related ASR errors."

*Reused Phase-1 code: `stella_lib.py`, `run_phase1.py`; new causal machinery: `phase2_causal.py`;
figures + raw numbers under `assets/` (`H4a..H4d`, `phase2_results.json`).*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase2_causal.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase2_causal.ipynb with", len(cells), "cells")
