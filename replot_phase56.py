"""Regenerate the Phase 5/6 figures with fixed spacing, from saved JSON (no GPU recompute).

Reads assets/phase5_results.json and assets/phase6_results.json, reconstructs the `results` dicts,
and calls the (now layout-fixed) plot functions in phase5_crossaccent_causal / phase6_vowel_patch.
"""
import json
import numpy as np

import phase5_crossaccent_causal as P5
import phase6_vowel_patch as P6

NUM_ENC = 12


def _arr(d):
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()}


# ---- Phase 5: component heatmap (the one with the title/axis overlap) ----
R5 = json.load(open("assets/phase5_results.json", encoding="utf-8"))
a5 = R5["accents"]
res5 = {}
for a in a5:
    r = _arr(R5["results"][a])
    r["flagged"] = tuple(R5["results"][a]["flagged"])
    res5[a] = r
P5.plot_component_grids(res5, a5, NUM_ENC)
print("rewrote phase5_component_heatmap.png")

# ---- Phase 6: the two small-multiple traces (suptitle was tight) ----
R6 = json.load(open("assets/phase6_results.json", encoding="utf-8"))
a6 = R6["accents"]
res6 = {a: _arr(R6["results"][a]) for a in a6}
P6._small_multiples(res6, a6, NUM_ENC, "trace_res_vowel", "trace_res_cons",
                    "phase6_vowel_residual_trace.png",
                    "Phase 6 - WHOLE-RESIDUAL patch (acoustic site): vowels vs consonants by layer")
P6._small_multiples(res6, a6, NUM_ENC, "trace_mlp_vowel", "trace_mlp_cons",
                    "phase6_mlp_carrier_trace.png",
                    "Phase 6 - MLP-COMPONENT patch (carrier site): vowels vs consonants by layer")
print("rewrote phase6_vowel_residual_trace.png + phase6_mlp_carrier_trace.png")
print("done")
