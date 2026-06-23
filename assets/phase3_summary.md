# Phase 3 results — robustness, a fix, and new insights

n = 10 native + 10 accented · seed 42

## H4* — patching rigor + accent-specific control
- denoise significant (Wilcoxon p<0.05) at layers [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
- accent-specific restoration peak: mlp @ encoder layer 11 (+0.328)

## H5 — accent-steering fix
- direction at hidden state 9 (residual norm 8.6); baseline accented 0.258 -> best over directions 0.258 (mean native-accented)

## H6 — per-word linguistic errors
- top accent-sensitive words: slabs, stella, plastic, call, thick, fresh, kids, snow

## H7 — CKA geometry (n-matched within vs between)
- within>between (accent-specific divergence) significant at layers [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]; largest gap at layer 11
