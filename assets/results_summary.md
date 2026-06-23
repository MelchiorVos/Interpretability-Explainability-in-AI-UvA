# Phase 1 results — accent robustness of Wav2Vec2 (with statistics)

n = 10 native + 10 accented speakers · bootstrap 2000× · H2 over 10 splits · H3 leave-one-speaker-out

## H1 — CTC-lens (layer 12)
- native WER 0.039 / CER 0.013
- accented WER 0.258 / CER 0.101
- Mann-Whitney U (accented>native): **p = 9.98e-05**; gap first significant at layer 8
- outlier leverage: dropping spanish114 (WER 0.609) -> accented mean 0.219 (still 5.6× native)

## H2 — phoneme probe (peak layer, mean of splits)
- native peak 0.983 @ layer 9
- accented peak 0.956 @ layer 8

## H3 — envelope R^2 (peak layer) + per-speaker test
- native peak 0.790  accented peak 0.631
- per-speaker MWU at layer 1 (native>accented): p = 0.0057
