# Phase 6 - vowel-selective patch: acoustic site vs late carrier (summary)

Patch ONLY vowel (or consonant) spans, native donor -> non-native recipient.
ACOUSTIC site = whole-residual @ early layers 0-2; CARRIER site = MLP component @ layers 7-9.
Metric = WER restoration (base - patched). donors/recip/prompts = 3/3/8.

## Arabic
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 7.8
- ACOUSTIC (early residual): vowel -0.081  cons -0.330
- CARRIER  (late MLP):       vowel +0.043  cons +0.019

## Mandarin
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 9.2
- ACOUSTIC (early residual): vowel -0.133  cons -0.263
- CARRIER  (late MLP):       vowel +0.042  cons +0.019

## Hindi
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 10.3
- ACOUSTIC (early residual): vowel -0.074  cons -0.223
- CARRIER  (late MLP):       vowel +0.065  cons +0.034

## Korean
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 8.2
- ACOUSTIC (early residual): vowel -0.013  cons -0.176
- CARRIER  (late MLP):       vowel +0.031  cons +0.045

## Spanish
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 8.2
- ACOUSTIC (early residual): vowel -0.098  cons -0.239
- CARRIER  (late MLP):       vowel +0.047  cons +0.050

## Vietnamese
- self-patch |dWER| = 0.0000; vowel pairs/utt ~ 6.8
- ACOUSTIC (early residual): vowel -0.012  cons -0.175
- CARRIER  (late MLP):       vowel +0.073  cons +0.062

