"""
Phase 3 — robustness, a fix, and new insights for the accent-robustness study.

Builds on Phase 1 (correlational probing) and Phase 2 (causal patching/ablation, which flagged the
feed-forward of encoder layer 8 / hidden state 9 as the causal accent carrier). Four additions, all
on the same 20-speaker minimal pair, reusing Phase 2's hook machinery (`phase2_causal`):

  H4*  Patching rigor + accent-specific control.
       - H4b denoise re-run with 5 donors/dir + per-layer paired Wilcoxon (patched WER < baseline?).
       - H4c control: accented<-native restoration vs a matched-headroom accented<-accented control
         (other Spanish donor); accent_specific = native-donor restoration minus spa-donor restoration,
         so the localization is provably accent-specific, not generic cross-speaker injection.
  H5   Accent-steering "fix" (constructive). Direction = mean(native) - mean(accented) at hidden
       state 9; add alpha*dir to the residual at layer 8 during accented inference and sweep alpha.
       Does accented WER drop without hurting native? Random-direction control for specificity.
  H6   Per-word / phoneme linguistic error analysis. Align each speaker's CTC output to the
       reference, rank words by accent-induced error, and aggregate by phonetic feature to surface
       Spanish-L1 signatures.
  H7   CKA representational-geometry lens. Per-layer CKA between native and accented per-word mean
       embeddings: where do the two groups' geometries diverge?

Outputs: H4b_sig / H4c_accent_specific / H5_steering / H6_word_errors / H7_cka PNGs +
phase3_results.json + phase3_summary.md in ./assets/. Phase 1 & 2 files are untouched.
"""
import os
import json
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.linear_model import LogisticRegression

import stella_lib as S
import phase2_causal as P2
from run_phase1 import bootstrap_ci, load_all, DATA, ASSETS, ENG_C, SPA_C
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

SEED = 42
N_DONORS_H4B = 5      # donors for the hardened H4b denoise trace
N_DONORS_H4C = 3      # donors per condition for the H4c control (bounds runtime)
# steering strength in units of the mean per-frame residual norm at the flagged layer
ALPHAS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
STEER_COLOR, GEOM_COLOR = "#2ca02c", "#6a3d9a"


# =================================================================== CKA (Lab 2)
def center_gram(gram):
    n = gram.shape[0]
    h = np.eye(n) - np.ones((n, n)) / n
    return h @ gram @ h


def gram_linear(x):
    return x @ x.T


def cka(gram_x, gram_y):
    gx, gy = center_gram(gram_x), center_gram(gram_y)
    hsic = float(gx.ravel() @ gy.ravel())
    return hsic / (np.linalg.norm(gx) * np.linalg.norm(gy) + 1e-12)


# ====================================================================== helpers
def _prep(model, processor, ex):
    iv = P2.input_values(processor, ex["audio"]["array"])
    with torch.no_grad():
        T = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states[1].shape[1]
    return {"ex": ex, "iv": iv, "text": ex["text"], "T": T,
            "base": P2.forward_wer(model, processor, iv, ex["text"]),
            "spans": P2._spans_for(ex["speaker"])}


def _final_hyp(model, processor, iv):
    with torch.no_grad():
        logits = model(iv.to(S.DEVICE)).logits
    return P2.decode_logits(processor, logits)


def _group_mean_at_layer(fs, n_speakers, L):
    allf = [np.stack([f.numpy() for f in fs[L][wi]]) for wi in range(n_speakers)]
    return np.concatenate(allf, 0).mean(0)


# ============================================== H4*: rigor + accent-specific ctrl
def experiment_h4_hardening(model, processor, eng, spa, num_enc):
    print("\n=== H4* : patching rigor (5 donors + Wilcoxon) + accent-specific control ===")
    spa_p = [_prep(model, processor, e) for e in spa]
    eng_donors = [_prep(model, processor, e) for e in eng[:N_DONORS_H4B]]
    for d in eng_donors:
        d["res"] = P2.whole_residual_acts(model, d["iv"])

    # ---- H4b denoise with 5 donors + per-layer paired Wilcoxon (patched < baseline) ----
    denoise = np.full((len(spa_p), num_enc), np.nan)
    for ri, r in enumerate(spa_p):
        for i in range(num_enc):
            w = []
            for d in eng_donors:
                spans = P2.align_spans(d["spans"], r["spans"], d["T"], r["T"])
                spec = [(model.wav2vec2.encoder.layers[i], P2.patch_hook(d["res"][i + 1], spans))]
                w.append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
            denoise[ri, i] = np.mean(w)
    base = np.array([r["base"] for r in spa_p])
    pvals = []
    for i in range(num_enc):
        diff = denoise[:, i] - base
        if np.allclose(diff, 0):
            pvals.append(1.0)
        else:
            pvals.append(wilcoxon(denoise[:, i], base, alternative="less").pvalue)
    pvals = np.array(pvals)
    dn_m, dn_lo, dn_hi = bootstrap_ci(denoise)

    enc = np.arange(1, num_enc + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.axhline(base.mean(), color=SPA_C, ls="--", lw=1, label="accented baseline")
    ax.plot(enc, dn_m, "-o", color=STEER_COLOR, ms=4, label=f"accented patched <- native ({N_DONORS_H4B} donors)")
    ax.fill_between(enc, dn_lo, dn_hi, color=STEER_COLOR, alpha=0.15)
    sig = [enc[i] for i in range(num_enc) if pvals[i] < 0.05]
    if sig:
        ax.scatter(sig, [dn_m.min() * 0.9] * len(sig), marker="*", color="black", s=45,
                   zorder=5, label="* Wilcoxon p<0.05 (patched<baseline)")
    ax.set_xlabel("patched layer (hidden state i+1)"); ax.set_ylabel("accented WER after patch")
    ax.set_title("H4* — hardened denoise trace (bands = bootstrap 95% CI; * = paired Wilcoxon)")
    ax.set_xticks(enc); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H4b_sig.png"), dpi=140); plt.close(fig)
    print(f"  denoise significant (p<0.05) at layers: {sig}")

    # ---- H4c accent-specific control: accented<-native vs accented<-accented(other) ----
    eng_cd = eng_donors[:N_DONORS_H4C]
    spa_cd = [_prep(model, processor, e) for e in spa[:N_DONORS_H4C + 1]]   # +1 so each recip has donors
    for d in eng_cd + spa_cd:
        d["comp"] = P2.component_acts(model, d["iv"], num_enc)

    comp_keys = ["attn", "mlp"]

    def restore(recips, donors, ck, i):
        sub = (model.wav2vec2.encoder.layers[i].attention if ck == "attn"
               else model.wav2vec2.encoder.layers[i].feed_forward)
        per = []
        for r in recips:
            dw = []
            for d in donors:
                if d["ex"]["speaker"] == r["ex"]["speaker"]:
                    continue
                spans = P2.align_spans(d["spans"], r["spans"], d["T"], r["T"])
                spec = [(sub, P2.patch_hook(d["comp"][(ck, i)], spans))]
                dw.append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
            if dw:
                per.append(np.mean(dw))
        return base.mean() - np.mean(per)

    native_restore = np.zeros((2, num_enc)); spa_restore = np.zeros((2, num_enc))
    for ci, ck in enumerate(comp_keys):
        for i in range(num_enc):
            native_restore[ci, i] = restore(spa_p, eng_cd, ck, i)
            spa_restore[ci, i] = restore(spa_p, spa_cd, ck, i)
        print(f"  H4c {ck}: native-donor & spa-donor restoration computed")
    accent_specific = native_restore - spa_restore

    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    vmax = np.abs(accent_specific).max()
    im = ax.imshow(accent_specific, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["attention", "feed-forward"])
    ax.set_xticks(np.arange(num_enc)); ax.set_xticklabels(np.arange(1, num_enc + 1))
    ax.set_xlabel("encoder layer (hidden state i+1)")
    ax.set_title("H4c control — ACCENT-SPECIFIC restoration\n"
                 "(accented<-native) minus (accented<-accented); red = accent-specific causal carrier")
    for ci in range(2):
        for i in range(num_enc):
            ax.text(i, ci, f"{accent_specific[ci, i]:+.02f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="accent-specific WER reduction"); fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "H4c_accent_specific.png"), dpi=140); plt.close(fig)
    fi = int(np.argmax(accent_specific)); f_ck = comp_keys[fi // num_enc]; f_l = fi % num_enc
    print(f"  accent-specific peak: {f_ck} @ encoder layer {f_l} (+{accent_specific.max():.3f})")

    return {"denoise_mean": dn_m, "denoise_p": pvals, "sig_layers": [int(s) for s in sig],
            "native_restore": native_restore, "spa_restore": spa_restore,
            "accent_specific": accent_specific, "comp_keys": comp_keys,
            "accent_specific_peak": [f_ck, int(f_l), float(accent_specific.max())],
            "spa_p": spa_p}


# ============================================================== H5: steering fix
def _all_frames_at(fs, n, L):
    return np.concatenate([np.stack([f.numpy() for f in fs[L][wi]]) for wi in range(n)], 0)


def experiment_steering(model, processor, eng, spa, fs_eng, fs_spa, f_layer):
    """Add a unit accent-direction (scaled to the residual norm) to the residual at the flagged
    layer and sweep its strength. Two principled directions (difference-of-means and the accent
    probe's normal) plus a random control, so a null is a *fair* null."""
    print("\n=== H5 : accent-steering fix (residual-norm-scaled directions + probe + random) ===")
    Lh = f_layer + 1
    Fe = _all_frames_at(fs_eng, len(eng), Lh)
    Fa = _all_frames_at(fs_spa, len(spa), Lh)
    res_norm = float(np.mean(np.linalg.norm(np.concatenate([Fe, Fa], 0), axis=1)))
    rng = np.random.RandomState(SEED)

    # accent probe normal (toward native = class 0)
    ne, na = min(2000, len(Fe)), min(2000, len(Fa))
    ie, ia = rng.choice(len(Fe), ne, replace=False), rng.choice(len(Fa), na, replace=False)
    X = np.concatenate([Fe[ie], Fa[ia]]); y = np.r_[np.zeros(ne), np.ones(na)]
    probe_dir = -LogisticRegression(max_iter=200).fit(X, y).coef_[0]

    def unit(v): return v / (np.linalg.norm(v) + 1e-12)
    dirs = {"mean native-accented": unit(Fe.mean(0) - Fa.mean(0)),
            "probe normal": unit(probe_dir),
            "random (control)": unit(rng.randn(Fe.shape[1]))}
    print(f"  residual norm @ hidden state {Lh}: {res_norm:.1f}  (alpha in these units)")

    def steer_hook(vec, alpha):
        d = torch.tensor(vec * res_norm, dtype=torch.float32, device=S.DEVICE)
        def hook(m, i, o):
            t, rebuild = P2._split_output(o)
            return rebuild(t + alpha * d)
        return hook

    eng_iv = [(P2.input_values(processor, e["audio"]["array"]), e["text"]) for e in eng]
    spa_iv = [(P2.input_values(processor, e["audio"]["array"]), e["text"]) for e in spa]
    layer = model.wav2vec2.encoder.layers[f_layer]

    def mean_wer(items, vec, alpha):
        spec = None if alpha == 0 else [(layer, steer_hook(vec, alpha))]
        return float(np.mean([P2.forward_wer(model, processor, iv, txt, spec) for iv, txt in items]))

    curves = {name: [mean_wer(spa_iv, vec, a) for a in ALPHAS] for name, vec in dirs.items()}
    nat_curve = [mean_wer(eng_iv, dirs["mean native-accented"], a) for a in ALPHAS]
    for name, c in curves.items():
        print(f"  accented  {name:22s}: " + " ".join(f"{a:+.2f}={w:.3f}" for a, w in zip(ALPHAS, c)))

    base_acc = curves["mean native-accented"][ALPHAS.index(0.0)]
    base_nat = nat_curve[ALPHAS.index(0.0)]
    best_name = min(curves, key=lambda k: min(curves[k]))
    best_acc = min(curves[best_name])

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    cols = {"mean native-accented": SPA_C, "probe normal": "#ff7f0e", "random (control)": "grey"}
    for name, c in curves.items():
        ax.plot(ALPHAS, c, "-o", color=cols[name], ms=4,
                ls="--" if name.startswith("random") else "-", label="accented: " + name)
    ax.plot(ALPHAS, nat_curve, "-^", color=ENG_C, ms=4, label="native: mean dir (safety)")
    ax.axhline(base_acc, color=SPA_C, ls=":", lw=1, alpha=0.6)
    ax.axvline(0, color="black", lw=0.8, alpha=0.4)
    ax.set_xlabel(r"steering strength $\alpha$ (× residual norm @ hidden state %d)" % Lh)
    ax.set_ylabel("mean WER")
    ax.set_title("H5 — accent-steering fix: can a residual direction move accented WER toward native?")
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H5_steering.png"), dpi=140); plt.close(fig)
    print(f"  baseline accented {base_acc:.3f}; best over directions {best_acc:.3f} ({best_name})")
    return {"alphas": ALPHAS, "curves": curves, "native_meandir": nat_curve, "res_norm": res_norm,
            "hidden_state": Lh, "base_accented": base_acc, "base_native": base_nat,
            "best_dir": best_name, "best_accented_wer": best_acc}


# ==================================================== H6: per-word / phoneme errors
_VOICED_FINAL = re.compile(r"[bdgvz]$")
_ONSET_CLUSTER = re.compile(r"^[^aeiou]{2,}")

def _features(word):
    w = word.lower()
    return {"onset cluster": bool(_ONSET_CLUSTER.match(w)),
            "has /v/": "v" in w,
            "has th": "th" in w,
            "voiced final": bool(_VOICED_FINAL.search(w))}


def _word_error_flags(ref_words, hyp_words):
    out = jiwer.process_words(" ".join(ref_words), " ".join(hyp_words))
    flags = np.zeros(len(ref_words))   # 1 = error (sub/del), 0 = correct
    for ch in out.alignments[0]:
        if ch.type in ("substitute", "delete"):
            for r in range(ch.ref_start_idx, ch.ref_end_idx):
                if r < len(flags):
                    flags[r] = 1.0
    return flags


def experiment_word_errors(model, processor, eng, spa):
    print("\n=== H6 : per-word / phoneme linguistic error analysis ===")
    canon = eng[0]["text"].split()
    nW = len(canon)

    def group_err(examples):
        acc = np.zeros(nW); used = 0
        for e in examples:
            iv = P2.input_values(processor, e["audio"]["array"])
            hyp = _final_hyp(model, processor, iv)
            rw = e["text"].split()
            if len(rw) != nW:
                continue
            acc += _word_error_flags(rw, hyp.split()); used += 1
        return acc / max(used, 1), used

    nat_err, n_used = group_err(eng)
    acc_err, a_used = group_err(spa)
    delta = acc_err - nat_err
    order = np.argsort(-delta)[:12]
    print(f"  speakers used: native {n_used}, accented {a_used}")
    print("  top accent-sensitive words:", [canon[i] for i in order[:8]])

    # feature aggregation
    feats = ["onset cluster", "has /v/", "has th", "voiced final"]
    agg_nat = {f: [] for f in feats}; agg_acc = {f: [] for f in feats}
    for i, w in enumerate(canon):
        fw = _features(w)
        for f in feats:
            if fw[f]:
                agg_nat[f].append(nat_err[i]); agg_acc[f].append(acc_err[i])
    fn = [np.mean(agg_nat[f]) if agg_nat[f] else 0 for f in feats]
    fa = [np.mean(agg_acc[f]) if agg_acc[f] else 0 for f in feats]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    y = np.arange(len(order)); ww = 0.4
    axes[0].barh(y - ww / 2, nat_err[order], ww, color=ENG_C, label="native")
    axes[0].barh(y + ww / 2, acc_err[order], ww, color=SPA_C, label="accented")
    axes[0].set_yticks(y); axes[0].set_yticklabels([canon[i] for i in order]); axes[0].invert_yaxis()
    axes[0].set_xlabel("word error rate across speakers")
    axes[0].set_title("Top accent-sensitive words"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="x")
    x = np.arange(len(feats))
    axes[1].bar(x - ww / 2, fn, ww, color=ENG_C, label="native")
    axes[1].bar(x + ww / 2, fa, ww, color=SPA_C, label="accented")
    axes[1].set_xticks(x); axes[1].set_xticklabels(feats, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("mean word error rate"); axes[1].set_title("By phonetic feature (heuristic)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("H6 — which words / sounds drive the accent gap?", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H6_word_errors.png"), dpi=140); plt.close(fig)
    return {"words": canon, "nat_err": nat_err.tolist(), "acc_err": acc_err.tolist(),
            "top_words": [canon[i] for i in order],
            "feature_native": dict(zip(feats, fn)), "feature_accented": dict(zip(feats, fa))}


# ==================================================================== H7: CKA
def _per_word_speaker_embeddings(fs, examples, L, H):
    """(nW, n_speakers, H): each speaker's mean-frame embedding per word at layer L (nan if missing)."""
    spans = [P2.word_frame_spans(os.path.join(DATA, e["speaker"] + ".TextGrid")) for e in examples]
    nW = min(len(s) for s in spans)
    acc = np.full((nW, len(examples), H), np.nan)
    for si in range(len(examples)):
        frames = np.stack([f.numpy() for f in fs[L][si]]); T = len(frames)
        for w in range(nW):
            _, f0, f1 = spans[si][w]; f0 = max(0, f0); f1 = min(T, f1)
            if f1 > f0:
                acc[w, si] = frames[f0:f1].mean(0)
    return acc


def experiment_cka(fs_eng, eng, fs_spa, spa, num_layers, H, n_splits=20, half=5):
    """n-MATCHED CKA: per layer compare native-vs-accented (between) against native-vs-native
    (within) using equal-size speaker subsets, bootstrapped over random splits. The within curve
    is the proper sampling-noise ceiling; between < within (esp. late) = accent-specific divergence."""
    print("\n=== H7 : CKA geometry, n-matched within-vs-between (5 vs 5, 20 splits) ===")
    emb_e = {L: _per_word_speaker_embeddings(fs_eng, eng, L, H) for L in range(num_layers)}
    emb_s = {L: _per_word_speaker_embeddings(fs_spa, spa, L, H) for L in range(num_layers)}
    rng = np.random.RandomState(SEED)
    between = np.zeros((n_splits, num_layers)); within = np.zeros((n_splits, num_layers))
    for s in range(n_splits):
        ei = rng.choice(len(eng), half, replace=False)
        si = rng.choice(len(spa), half, replace=False)
        perm = rng.permutation(len(eng)); a, b = perm[:half], perm[half:2 * half]
        for L in range(num_layers):
            Xe = np.nanmean(emb_e[L][:, ei], 1); Ys = np.nanmean(emb_s[L][:, si], 1)
            Xa = np.nanmean(emb_e[L][:, a], 1); Xb = np.nanmean(emb_e[L][:, b], 1)
            between[s, L] = cka(gram_linear(Xe), gram_linear(Ys))
            within[s, L] = cka(gram_linear(Xa), gram_linear(Xb))
    bm, blo, bhi = bootstrap_ci(between); wm, wlo, whi = bootstrap_ci(within)
    # per-layer one-sided test: is between < within (accent reduces similarity beyond noise)?
    pvals = np.array([mannwhitneyu(within[:, L], between[:, L], alternative="greater").pvalue
                      for L in range(num_layers)])

    layers = np.arange(num_layers)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(layers, wm, "-o", color=ENG_C, ms=4, label="within native (5v5) — noise ceiling")
    ax.fill_between(layers, wlo, whi, color=ENG_C, alpha=0.15)
    ax.plot(layers, bm, "-o", color=GEOM_COLOR, ms=4, label="between native↔accented (5v5)")
    ax.fill_between(layers, blo, bhi, color=GEOM_COLOR, alpha=0.15)
    sig = [L for L in range(num_layers) if pvals[L] < 0.05]
    if sig:
        ax.scatter(sig, [min(blo.min(), wlo.min()) - 0.03] * len(sig), marker="*", color="black",
                   s=40, zorder=5, label="* within>between, p<0.05 (MWU)")
    ax.set_xlabel("layer (hidden state)"); ax.set_ylabel("CKA similarity (n-matched)")
    ax.set_title("H7 — representational geometry: accent divergence vs sampling-noise ceiling")
    ax.set_xticks(layers); ax.grid(alpha=0.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H7_cka.png"), dpi=140); plt.close(fig)
    gap = wm - bm
    print(f"  largest within-between gap at layer {int(np.argmax(gap))} (gap {gap.max():.3f}); "
          f"sig layers {sig}")
    return {"between": bm.tolist(), "within": wm.tolist(), "p_within_gt_between": pvals.tolist(),
            "sig_layers": sig, "max_gap_layer": int(np.argmax(gap))}


# ====================================================================== main
def main():
    S.set_seed(SEED)
    print("DEVICE:", S.DEVICE)
    examples = load_all()
    eng = [e for e in examples if e["group"] == "eng"]
    spa = [e for e in examples if e["group"] == "spa"]
    print(f"loaded {len(eng)} native + {len(spa)} accented speakers")

    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    S.model_processor = processor
    num_layers = model.config.num_hidden_layers + 1
    num_enc = model.config.num_hidden_layers
    H = model.config.hidden_size

    with open(os.path.join(ASSETS, "phase2_results.json"), encoding="utf-8") as f:
        flagged = json.load(f)["h4c_components"]
    f_layer = int(flagged["flagged_layer"])
    print(f"Phase-2 flagged carrier: {flagged['flagged_component']} @ encoder layer {f_layer}")

    h4 = experiment_h4_hardening(model, processor, eng, spa, num_enc)

    # extract hidden states once for H5 (needs layer f_layer+1) and H7 (needs all layers)
    fs_eng = S.extract_hidden_states(model, processor, eng, num_layers)
    fs_spa = S.extract_hidden_states(model, processor, spa, num_layers)
    h5 = experiment_steering(model, processor, eng, spa, fs_eng, fs_spa, f_layer)
    h6 = experiment_word_errors(model, processor, eng, spa)
    h7 = experiment_cka(fs_eng, eng, fs_spa, spa, num_layers, H)

    out = {
        "h4_hardening": {
            "denoise_mean": h4["denoise_mean"].tolist(), "denoise_p": h4["denoise_p"].tolist(),
            "sig_layers": h4["sig_layers"], "accent_specific": h4["accent_specific"].tolist(),
            "comp_keys": h4["comp_keys"], "accent_specific_peak": h4["accent_specific_peak"]},
        "h5_steering": {"alphas": h5["alphas"], "curves": h5["curves"],
                        "native_meandir": h5["native_meandir"], "res_norm": h5["res_norm"],
                        "hidden_state": h5["hidden_state"], "base_accented": h5["base_accented"],
                        "base_native": h5["base_native"], "best_dir": h5["best_dir"],
                        "best_accented_wer": h5["best_accented_wer"]},
        "h6_word_errors": {"top_words": h6["top_words"], "feature_native": h6["feature_native"],
                           "feature_accented": h6["feature_accented"]},
        "h7_cka": h7,
    }
    with open(os.path.join(ASSETS, "phase3_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    with open(os.path.join(ASSETS, "phase3_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 3 results — robustness, a fix, and new insights\n\n")
        f.write(f"n = {len(eng)} native + {len(spa)} accented · seed {SEED}\n\n")
        f.write("## H4* — patching rigor + accent-specific control\n")
        f.write(f"- denoise significant (Wilcoxon p<0.05) at layers {h4['sig_layers']}\n")
        f.write(f"- accent-specific restoration peak: {h4['accent_specific_peak'][0]} @ encoder layer "
                f"{h4['accent_specific_peak'][1]} (+{h4['accent_specific_peak'][2]:.3f})\n\n")
        f.write("## H5 — accent-steering fix\n")
        f.write(f"- direction at hidden state {h5['hidden_state']} (residual norm {h5['res_norm']:.1f}); "
                f"baseline accented {h5['base_accented']:.3f} -> best over directions "
                f"{h5['best_accented_wer']:.3f} ({h5['best_dir']})\n\n")
        f.write("## H6 — per-word linguistic errors\n")
        f.write(f"- top accent-sensitive words: {', '.join(h6['top_words'][:8])}\n\n")
        f.write("## H7 — CKA geometry (n-matched within vs between)\n")
        f.write(f"- within>between (accent-specific divergence) significant at layers {h7['sig_layers']}; "
                f"largest gap at layer {h7['max_gap_layer']}\n")
    print("\nALL DONE - see ./assets/ (H4b_sig, H4c_accent_specific, H5_steering, H6_word_errors, "
          "H7_cka, phase3_results.json, phase3_summary.md)")


if __name__ == "__main__":
    main()
