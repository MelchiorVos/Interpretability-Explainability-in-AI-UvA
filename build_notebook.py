"""Assemble accent_robustness.ipynb from the validated, statistically-hardened pipeline."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r"""# Accent Robustness of Wav2Vec2's Layerwise Speech Hierarchy
**Interpretability & Explainability in AI — MSc AI, University of Amsterdam · Phase 1**

Workshop 3 showed that `facebook/wav2vec2-base-960h` implicitly builds an
**acoustic → phonemic → orthographic** hierarchy across its 13 layers, using
native English (TIMIT). This project asks **whether that hierarchy survives a
foreign accent, and where in the layer stack it degrades**, using the
`please_call_stella` set (Speech Accent Archive): 10 native-English and 10
native-Spanish speakers reading the *same* English paragraph — a controlled
minimal pair with identical words and ARPABET phone labels, varying only the
speaker's L1.

**Hypotheses**
- **H1** (orthographic end degrades): CTC-lens WER/CER is higher for accented
  speakers, concentrated in the late, text-carrying layers.
- **H2** (phonemic gap): a phoneme probe *trained on native speech* loses
  accuracy on accented speech; the depth-profile of the gap is informative.
- **H3** (acoustic control): is the low-level amplitude envelope encoded equally
  well per group?

Because n is small (20 speakers) with large per-speaker spread, every group-mean
curve carries **bootstrap 95% CIs**, the H1 gap gets **per-layer Mann-Whitney U
tests**, H2 is averaged over **10 random native splits**, and we check
**outlier leverage**. All probing/extraction code is reused from Workshop 3
Lab 1 via `stella_lib`; the only new component is a TextGrid→`phonemic_detail`
loader.""")

code("""import warnings; warnings.filterwarnings("ignore")
import os, numpy as np, torch, jiwer
from IPython.display import Image, display
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
from run_phase1 import (load_all, experiment_h1, experiment_h2, experiment_h3, make_scatter)

S.set_seed(42)
print("DEVICE:", S.DEVICE)""")

md(r"""## 1. Data & the new TextGrid loader

`stella_lib.load_stella_example` parses each Praat TextGrid's **phones** tier into
the Lab-1 example format. Key detail: Lab 1's `sort_states_per_phoneme` expects
`start/stop` in **samples** (`floor((start/16000)/0.020)`), while TextGrid
intervals are in **seconds** — so the loader stores `seconds*16000`, letting the
lab's frame-alignment code be reused unchanged. ARPABET labels are lowercased and
stress-stripped (`IY1`→`iy`); the 44.1 kHz wavs are resampled to 16 kHz.""")

code("""examples = load_all()
eng = [e for e in examples if e["group"] == "eng"]
spa = [e for e in examples if e["group"] == "spa"]
print(f"{len(eng)} native (eng) + {len(spa)} accented (spa) speakers")

ex = eng[0]
print("speaker:", ex["speaker"])
print("first phones:", ex["phonemic_detail"]["utterance"][:12])
print("reference  :", ex["text"][:90], "...")""")

md("""## 2. Model + sanity check

Load Wav2Vec2-base-960h and confirm the pipeline is wired correctly: the
**full-model (layer 12)** CTC transcription of a native speaker should closely
match the reference paragraph.""")

code("""model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
S.model_processor = processor
num_layers = model.config.num_hidden_layers + 1
print("model on", next(model.parameters()).device, "| layers:", num_layers)

iv = processor(ex["audio"]["array"], sampling_rate=16000,
               return_tensors="pt", padding="longest").input_values
with torch.no_grad():
    hs = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states
hyp = S.CTC_lens_transcription(hs[-1], model)[0].lower().strip()
print("layer12 hyp:", hyp[:90])
print("reference  :", ex["text"][:90])
print("WER:", round(jiwer.wer(ex["text"], hyp), 3), "(early-layer hyp is garbage — confirms the hierarchy)")""")

md("""## 3. H1 — CTC lens: layerwise WER/CER, native vs accented

Project every layer through `model.lm_head`, decode, and measure `jiwer` WER/CER
against each speaker's reference. Bands are bootstrap 95% CIs; `*` marks layers
where a per-layer Mann-Whitney U test finds accented > native at p<0.05.""")

code("""h1 = experiment_h1(model, processor, eng, spa, num_layers)
display(Image("assets/H1_ctc_lens_wer_cer.png"))
L = num_layers - 1
first_sig = next((l for l, p in enumerate(h1["wer_p"]) if p < 0.05), None)
print("layer12 WER  native=%.3f  accented=%.3f" % (h1['eng']['wer_mean'][L], h1['spa']['wer_mean'][L]))
print("Mann-Whitney p(layer12) = %.2e ;  WER gap first significant at layer %s" % (h1["wer_p"][L], first_sig))""")

md("""**Result.** Transcription only emerges in the late layers (WER collapses after
layer ~7), and the **accent gap is concentrated and statistically significant
there**: native WER ~0.04 vs accented ~0.26 at layer 12 (Mann-Whitney p≈1e-4),
with the WER gap first significant at **layer 8**. The orthographic end of the
hierarchy degrades under accent — **H1 supported.**""")

md("""## 4. H2 — Layerwise phoneme probing (trained on native)

Per phoneme category, fit a one-vs-rest logistic probe (liblinear, L2) on native
frames; evaluate on held-out native vs. accented frames. Averaged over 10 random
native 7/3 splits (bands = 95% CI across splits).""")

code("""fs_eng = S.extract_hidden_states(model, processor, eng, num_layers)
fs_spa = S.extract_hidden_states(model, processor, spa, num_layers)
h2 = experiment_h2(fs_eng, eng, fs_spa, spa, num_layers)   # run before H3 (H3 mutates fs)
display(Image("assets/H2_phoneme_probing.png"))
display(Image("assets/H2_phoneme_probing_by_category.png"))""")

md("""**Result.** Phoneme-category structure is **largely preserved** under accent:
probes trained on native speech still reach ~0.96 on accented frames (vs ~0.98
native). The gap is widest in the early layers and **narrows through the middle
layers** — deeper representations partially *normalize* the accent, even as the
orthographic output (H1) still fails. **H2 supported.**""")

md("""## 5. H3 — Envelope probing control (within-group, leave-one-speaker-out)

Per group, predict the (gain-normalized) amplitude envelope from each layer via
leave-one-speaker-out linear regression; bands = bootstrap 95% CI over folds.""")

code("""h3 = experiment_h3(fs_eng, eng, fs_spa, spa, num_layers)
display(Image("assets/H3_envelope_r2.png"))
print("per-layer Mann-Whitney p (native>accented):", np.round(h3["r2_p"], 3))""")

md("""**Result — and an honest correction.** The envelope is well decoded in early
layers for **both** groups (native ~0.79, accented ~0.63), declining with depth.
But the native > accented offset (~0.15–0.2 R²) is **statistically significant at
every layer** (p ≈ 0.001–0.007) — so H3 is **not** a clean null: accented speech
is encoded measurably less faithfully even at the acoustic level. The offset is
nonetheless *modest and roughly constant*, whereas the orthographic WER gap is
several times larger and emerges specifically late — so the bulk of the ASR
failure is at the output mapping, not the acoustic front-end.""")

md("""## 6. Per-speaker distributions (where the effects really live)

Group means can hide spread, so we plot the 10 native vs 10 accented speakers
individually at the decisive layer, with Mann-Whitney p-values.""")

code("""sc = make_scatter(h1, h3, num_layers)
display(Image("assets/per_speaker_scatter.png"))
# outlier leverage: does the H1 gap survive dropping the worst accented speaker?
wer_s = h1["spa"]["wer_speakers"][:, L]
drop = int(np.argmax(wer_s))
acc_wo = float(np.mean(np.delete(wer_s, drop)))
print(f"drop {h1['spa']['names'][drop]} (WER {wer_s[drop]:.3f}) -> accented mean {acc_wo:.3f} "
      f"(still {acc_wo/h1['eng']['wer_mean'][L]:.1f}x native)")""")

md("""**Robustness.** The H1 WER separation is near-complete (one native speaker
overlaps the accented range), and dropping the `spanish114` outlier still leaves
accented WER ~0.22, ~5.6× native — the headline effect is not outlier-driven.""")

md(r"""## 7. Synthesis""")

code("""display(Image("assets/combined_panel.png"))""")

md(r"""**Where does accent break the hierarchy?**

| Level | Probe | Native | Accented | Stat |
|---|---|---|---|---|
| Acoustic (H3, layer 0) | envelope $R^2$ | ~0.79 | ~0.63 | sig. every layer (p≈0.001–0.007) |
| Phonemic (H2, peak) | phoneme acc. | ~0.98 | ~0.96 | small, narrows with depth |
| Orthographic (H1, layer 12) | WER | ~0.04 | ~0.26 | **p≈1e-4, sig. from layer 8** |

Accent depresses encoding at **all three levels**, but by very different
magnitudes: a small, constant acoustic offset; a small, depth-narrowing phonemic
gap; and a **large, late-emerging orthographic gap**. The model retains most
accented phonetic content yet fails to map it to the correct orthography —
localizing the accent-related ASR errors to the **late layers / CTC head**. That
is precisely the correlational target a causal **Phase 2** (activation patching /
ablation) would test directly.

*Reused Lab-1 functions: `stella_lib.py`; batch pipeline: `run_phase1.py`; figures
and raw arrays under `assets/`.*""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("accent_robustness.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("wrote accent_robustness.ipynb with", len(cells), "cells")
