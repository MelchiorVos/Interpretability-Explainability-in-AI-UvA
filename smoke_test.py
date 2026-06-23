"""Quick validation of loader + model + CTC lens before the full Phase 1 run."""
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import jiwer
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S

DATA = os.path.join(os.path.dirname(__file__), "..", "workshops", "workshop3", "please_call_stella")

print("DEVICE:", S.DEVICE)

# --- 1. loader on one eng + one spa file ---
for name, grp in [("english1", "eng"), ("spanish22", "spa")]:
    ex = S.load_stella_example(os.path.join(DATA, name + ".wav"),
                               os.path.join(DATA, name + ".TextGrid"),
                               group=grp, speaker=name)
    n = len(ex["phonemic_detail"]["utterance"])
    dur = len(ex["audio"]["array"]) / S.SR
    n_frames = int(dur / 0.020)
    max_stop_frame = max(int((s / 16000) / 0.020) for s in ex["phonemic_detail"]["stop"])
    print(f"\n[{name}] group={grp} dur={dur:.1f}s frames~{n_frames} phones={n} "
          f"max_phone_frame={max_stop_frame} (must be <~{n_frames})")
    print(f"  first phones: {ex['phonemic_detail']['utterance'][:12]}")
    print(f"  reference[:80]: {ex['text'][:80]!r}")

# --- 2. model load + GPU ---
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
S.model_processor = processor
num_layers = model.config.num_hidden_layers + 1
print("\nmodel on:", next(model.parameters()).device, "| num_layers:", num_layers)

# --- 3. CTC lens sanity: full-model transcription of a native speaker ~ reference ---
ex = S.load_stella_example(os.path.join(DATA, "english1.wav"),
                           os.path.join(DATA, "english1.TextGrid"), "eng", "english1")
iv = processor(ex["audio"]["array"], sampling_rate=16000, return_tensors="pt", padding="longest").input_values
with torch.no_grad():
    out = model(iv.to(S.DEVICE), output_hidden_states=True)
hs = out.hidden_states  # 13 x [1, T, 768]
print("hidden states:", len(hs), "shape:", tuple(hs[-1].shape))

final = S.CTC_lens_transcription(hs[-1], model)[0].lower().strip()
ref = ex["text"]
print("\nlayer12 hyp[:90]:", repr(final[:90]))
print("reference[:90] :", repr(ref[:90]))
print("WER:", round(jiwer.wer(ref, final), 3), "CER:", round(jiwer.cer(ref, final), 3))

# CTC lens at an early layer should be near-garbage (sanity that layers differ)
early = S.CTC_lens_transcription(hs[1], model)[0].lower().strip()
print("layer1 hyp[:60] :", repr(early[:60]))
print("\nSMOKE TEST OK")
