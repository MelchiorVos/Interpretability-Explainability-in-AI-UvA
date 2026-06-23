# Phase 5 - cross-accent causal patching (summary)

Native donors = CMU; recipients = L2-ARCTIC; phone-aligned patching (no MFA).
donors/recip/prompts = 3/3/8; seed 42

## Arabic
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.88
- C2 residual restoration peak @ encoder layer 5
- C3 flagged carrier: **mlp @ encoder layer 8** (restoration +0.096)

## Mandarin
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.87
- C2 residual restoration peak @ encoder layer 5
- C3 flagged carrier: **mlp @ encoder layer 8** (restoration +0.117)

## Hindi
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.90
- C2 residual restoration peak @ encoder layer 7
- C3 flagged carrier: **mlp @ encoder layer 7** (restoration +0.117)

## Korean
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.66
- C2 residual restoration peak @ encoder layer 6
- C3 flagged carrier: **mlp @ encoder layer 6** (restoration +0.089)

## Spanish
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.83
- C2 residual restoration peak @ encoder layer 4
- C3 flagged carrier: **mlp @ encoder layer 8** (restoration +0.118)

## Vietnamese
- C1 self-patch |dWER| = 0.0000 (control, ~0 = hooks+alignment OK)
- phone-span coverage = 0.57
- C2 residual restoration peak @ encoder layer 7
- C3 flagged carrier: **mlp @ encoder layer 8** (restoration +0.144)

