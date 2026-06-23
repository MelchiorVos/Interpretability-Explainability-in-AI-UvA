# Phase 2 results — causal accent localization in Wav2Vec2

n = 10 native + 10 accented · donors/dir = 3 · seed 42

## H4a — accent-direction probe
- group decodable per layer; peak at **layer 10** (acc 0.919)

## H4b — whole-residual patching (control + trace)
- self-patch no-op control |dWER| = 0.0000 (should be ~0)
- baselines: native 0.039 / accented 0.258
- denoise min WER 0.044 @ layer 9; noise max WER 0.552 @ layer 12

## H4c — component-isolating heatmap
- most causal accent carrier: **mlp @ encoder layer 8** (WER restoration +0.187)

## H4d — ablation
- baseline gap 0.219; best ablation 'zero mlp L1 (ctrl)' -> gap 0.199 (overall WER 0.175)
