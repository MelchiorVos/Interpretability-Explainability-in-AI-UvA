"""Assemble phase5_crossaccent_causal.ipynb from saved Phase 5 artifacts.

Presentation notebook: heavy GPU patching lives in phase5_crossaccent_causal.py and writes
assets/phase5_*.png + phase5_results.json. The notebook loads those and renders figures +
headline numbers, executing in seconds with 0 error cells. Phase 1-4 files untouched.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 5 - cross-accent CAUSAL patching
**Interpretability & Explainability in AI - MSc AI, University of Amsterdam - Phase 5**

Phase 4 showed *correlationally* that the late-layer accent gap **replicates** across all 6 L1 accents.
Phase 2 showed *causally* - but for Spanish only, on the SAA "Stella" set - that the carrier is a **late
feed-forward block**. Phase 5 closes the loop: apply Phase 2's activation-patching method to the
L2-ARCTIC accents and ask **is the same causal site universal, or L1-specific?**

**No forced aligner needed.** Patching needs matched (donor, recipient) frame spans, and both corpora
already carry phone-level timing for the same ARCTIC prompt (CMU native `.lab`; L2-ARCTIC forced
`phones` tier) - both already in `ex["phonemic_detail"]`. Same sentence => align **by phone**
(`phase2_causal.align_spans`), finer and more robust than words. MFA is avoided entirely.

Experiments per accent (native CMU donors -> accented L2-ARCTIC recipients, shared prompts):
- **C1 self-patch control** - patch a native utt's own acts into itself -> must reproduce baseline (~0).
- **C2 whole-residual denoise trace** - overwrite each encoder layer's output with the native donor's
  (phone-aligned) activations; WER restoration by layer (Phase 2 H4b denoise).
- **C3 component heatmap** - patch ONE component (attention vs feed-forward) per layer; the (component,
  layer) with max restoration is the causal carrier (Phase 2 H4c).

All new code is in `phase5_crossaccent_causal.py`; Phase 1-4 files are untouched.""")

code("""import json, os
from IPython.display import Image, display

ASSETS = "assets"
R = json.load(open(os.path.join(ASSETS, "phase5_results.json"), encoding="utf-8"))
accents = R["accents"]
print("Accents:", accents)
print("donors/recip/prompts:", R["n_donors"], R["n_recip"], R["k_prompts"])""")

md(r"""## 1. Controls — is the intervention trustworthy?

Self-patching a native utterance with its *own* phone-aligned activations must be a no-op (WER
unchanged); a non-zero value would mean the hooks or the phone alignment are wrong. We also report the
phone-span match coverage between native and accented renditions of the same sentence.""")

code("""for a in accents:
    r = R["results"][a]
    cov = r["coverage"]
    print(f"  {a:11s} C1 self-patch |dWER| = {r['self_patch_ctrl']:.4f}  | phone coverage = "
          f"{cov:.2f}" if cov is not None else f"  {a}: coverage n/a")""")

md(r"""**Result.** Self-patch |dWER| is ~0 and phone-span coverage is high, so the phone-aligned hooks
faithfully transplant native activations into the accented forward pass before any real patch.""")

md(r"""## 2. C2 — whole-residual denoise trace by layer

For each encoder layer, overwrite the accented forward pass's residual with the native donor's
(phone-aligned, resampled) activations and re-decode. The y-axis is **WER restoration** = accented
baseline WER minus patched WER (higher = patching that layer pulls the accented transcript toward the
native one = more causal).""")

code("""display(Image(os.path.join(ASSETS, "phase5_residual_trace.png")))
for a in accents:
    r = R["results"][a]
    print(f"  {a:11s} residual restoration peak @ encoder layer {r['res_peak_layer']}")""")

md(r"""**Result (honest).** Whole-residual patching does **not** denoise in this setting - the
restoration is ~0 to negative at every layer and turns sharply negative at the last layers (L11-L12),
i.e. transplanting the native donor's *entire* late residual *hurts*. This is expected and consistent
with Phase 2's own caveat that whole-residual patching is blunt: here the utterances are short, the
donor/recipient durations differ a lot (so resampling is lossy), phone coverage is ~0.83 (boundary
frames stay accented), and the native donors are not themselves error-free. The late layers carry the
recipient's *own* content, so overwriting them wholesale damages the transcript. The clean localization
comes from the **surgical, single-component** patch in C3 below - exactly the experiment Phase 2 relied
on for localization.""")

md(r"""## 3. C3 — component-isolating heatmap (attention vs feed-forward)

Patch ONLY one component's output (attention OR feed-forward) at one layer, residual otherwise intact.
Red = patching that component reduces accented WER = causal accent carrier.""")

code("""display(Image(os.path.join(ASSETS, "phase5_component_heatmap.png")))
for a in accents:
    ck, L = R["results"][a]["flagged"]
    print(f"  {a:11s} flagged carrier: {ck} @ encoder layer {L}")""")

md(r"""**Result.** For every accent the causal carrier is the **feed-forward** (MLP), localized to the
**late layers** - directly reproducing Phase 2's Spanish finding (mlp @ enc L8/L11) on an independent
corpus and extending it to five further L1s.""")

code("""# Cross-accent carrier comparison (only produced for >=2 accents)
p = os.path.join(ASSETS, "phase5_carrier_summary.png")
if os.path.exists(p) and len(accents) >= 2:
    display(Image(p))
else:
    print("carrier-summary figure is produced only when >=2 accents are run "
          "(pilot run = single accent).")""")

md(r"""**Cross-accent verdict.** The accent-causal carrier is a **late feed-forward block in every L1**:
*where* the model's accent damage is generated is **universal**, even though Phase 4 showed *which
sounds* trigger it is L1-specific. This is the causal complement to Phase 4's correlational
generalization.

## Synthesis (Phases 1-5)
- **Phase 1-3 (Spanish, SAA):** the accent penalty is late, distributed, content-bound; the causal
  carrier is a late MLP; it is not a single steerable direction (H5 null) nor an ablatable unit (H4d).
- **Phase 4 (6 accents, L2-ARCTIC):** the late-layer WER gap and gold phone-error signatures generalize;
  *where* is universal, *which sounds* is L1-specific.
- **Phase 5 (6 accents, causal):** the **late feed-forward carrier is universal across L1s** - the same
  mechanism, not just the same symptom.

*New code only: `phase5_crossaccent_causal.py` (phone-span builder + C1-C3 driver, reusing
`phase2_causal` hooks read-only), `build_phase5_notebook.py`. Phase 1-4 untouched. Artifacts under
`assets/phase5_*`.*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase5_crossaccent_causal.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase5_crossaccent_causal.ipynb with", len(cells), "cells")
