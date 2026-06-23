"""Assemble phase7_crossaccent_battery.ipynb from saved Phase 7 artifacts (0 error cells)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Phase 7 - the full Spanish/English battery, ported to all 6 accents
**Interpretability & Explainability in AI - MSc AI, University of Amsterdam - Phase 7**

Phases 1-3 ran a rich battery on the SAA Spanish/English minimal pair; Phases 4-6 ported only some of it
to the 6 L1 accents. Phase 7 fills the gap so **every** Spanish analysis has a 6-accent counterpart
(L2-ARCTIC vs CMU native): WER+CER (H1), accent-decodability probe (H4a), the envelope acoustic control
(H3), per phoneme-category gap (H2), CKA geometry (H7), carrier ablation (H4d), the steering null (H5),
per-speaker spread, and a combined panel. All new code is in `phase7_crossaccent_battery.py`, importing
Phases 1-6 read-only.""")

code("""import json, os
from IPython.display import Image, display
ASSETS = "assets"
R = json.load(open(os.path.join(ASSETS, "phase7_results.json"), encoding="utf-8"))
accents = R["accents"]
print("Accents:", accents)""")

for fname, title, note in [
    ("phase7_wer_cer.png", "1. H1 - WER & CER by layer",
     "The late-layer error gap (both WER and CER), native vs each accent."),
    ("phase7_accent_probe.png", "2. H4a - native-vs-accent decodability by layer",
     "Where each L1 becomes linearly separable from native; rises into the late layers."),
    ("phase7_envelope_r2.png", "3. H3 - amplitude-envelope R^2 (acoustic control)",
     "The low-level envelope is encoded ~equally across groups - the gaps are linguistic, not gain."),
    ("phase7_phoneme_by_category.png", "4. H2 - phoneme-category native->accent gap",
     "Per phonetic feature (stops/fricatives/nasals/approximants/vowels), by accent."),
    ("phase7_cka.png", "5. H7 - native<->accent CKA geometry",
     "Between-group CKA vs the within-native ceiling; geometry diverges late."),
    ("phase7_ablation.png", "6. H4d - ablating the MLP carrier (L8)",
     "Does zero-ablating the universal carrier shrink the gap? (it wrecks overall WER instead.)"),
    ("phase7_steering.png", "7. H5 - steering at the carrier layer",
     "Principled direction vs random control - the null replicates across accents."),
    ("phase7_per_speaker.png", "8. Per-speaker layer-12 WER",
     "Per-speaker spread with group means - honest about n."),
    ("phase7_combined.png", "9. Combined panel",
     "Orthographic / accent-decodability / acoustic side by side, all 6 accents."),
]:
    md("## " + title + "\n\n" + note)
    code('display(Image(os.path.join(ASSETS, "%s")))' % fname)

md(r"""## Synthesis
Phase 7 gives the six-accent study full parity with the original Spanish/English battery. The picture is
consistent across L1s: the **orthographic** WER/CER gap is late (H1), accent is increasingly **decodable**
toward the late layers (H4a), the **acoustic** envelope control is ~accent-blind (H3), the **phonemic**
gap is modest and feature-dependent (H2), the **geometry** diverges late (H7), and the late-MLP carrier is
**load-bearing not removable** (H4d) and **not a steerable direction** (H5) - exactly the Spanish story,
now shown for all six accents.

*New code: `phase7_crossaccent_battery.py` (reuses Phases 1-6 read-only), `build_phase7_notebook.py`.*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("phase7_crossaccent_battery.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote phase7_crossaccent_battery.ipynb with", len(cells), "cells")
