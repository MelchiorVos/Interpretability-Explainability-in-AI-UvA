"""
Phase 1 (+ statistical hardening) — Accent Robustness of Wav2Vec2's Layerwise Hierarchy.

Three experiments on the please_call_stella (Speech Accent Archive) set, all
reusing Workshop 3 Lab 1 code via stella_lib:

  H1  CTC-lens WER/CER per layer, native (eng) vs accented (spa).
  H2  Layerwise phoneme probing, trained on NATIVE, tested on held-out native
      vs. accented (native->accented drop is the headline effect).
  H3  Amplitude-envelope probing (R^2) per layer, within-group leave-one-speaker-out
      control (does the acoustic front-end encode both groups alike?).

Statistical hardening (n=20, large per-speaker spread): bootstrap 95% CIs on every
group-mean curve, per-layer Mann-Whitney U tests on the H1 gap, H2 averaged over 10
random native splits, per-speaker scatter, and an outlier-leverage check.

Outputs: figures + results.npz/json + results_summary.md in ./assets/.
"""
import os
import csv
import json
import warnings
warnings.filterwarnings("ignore")
from collections import Counter, defaultdict

import numpy as np
import torch
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "workshops", "workshop3", "please_call_stella")
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

SEED = 42
N_BOOT = 2000
N_SPLITS = 10
ENG_C, SPA_C = "#1f77b4", "#d62728"   # native = blue, accented = red


# ------------------------------------------------------------ statistics ----
def bootstrap_ci(per_speaker, n_boot=N_BOOT, ci=95, seed=SEED):
    """per_speaker: (n_speakers, n_layers). Resample speakers with replacement to
    get the mean and a `ci`% percentile interval per layer."""
    x = np.asarray(per_speaker, dtype=float)
    n = x.shape[0]
    rng = np.random.RandomState(seed)
    boot = np.empty((n_boot, x.shape[1]))
    for b in range(n_boot):
        boot[b] = np.nanmean(x[rng.randint(0, n, n)], axis=0)
    lo = np.nanpercentile(boot, (100 - ci) / 2, axis=0)
    hi = np.nanpercentile(boot, 100 - (100 - ci) / 2, axis=0)
    return np.nanmean(x, 0), lo, hi


def mannwhitney_per_layer(eng_mat, spa_mat, alt_accented_greater=True):
    """One-sided Mann-Whitney U per layer. Default tests accented > native (for WER);
    set alt_accented_greater=False to test native > accented (for accuracy / R^2)."""
    eng_mat, spa_mat = np.asarray(eng_mat), np.asarray(spa_mat)
    ps = []
    for L in range(eng_mat.shape[1]):
        a, b = eng_mat[:, L], spa_mat[:, L]
        if np.ptp(np.concatenate([a, b])) == 0:        # all identical -> undefined
            ps.append(1.0); continue
        if alt_accented_greater:
            ps.append(mannwhitneyu(b, a, alternative="greater").pvalue)
        else:
            ps.append(mannwhitneyu(a, b, alternative="greater").pvalue)
    return np.array(ps)


def _sig_markers(ax, pvals, y, thresh=0.05):
    """Put a '*' at height y for every layer whose p-value < thresh."""
    xs = [L for L, p in enumerate(pvals) if p < thresh]
    if xs:
        ax.scatter(xs, [y] * len(xs), marker="*", color="black", s=40, zorder=5,
                   label=f"* p<{thresh} (MWU)")


# ------------------------------------------------------------------ data ----
def load_all():
    rows = []
    with open(os.path.join(DATA, "speakers.csv"), newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            rows.append((r["file_name"], r["language"], r["gender"]))
    examples = []
    for fname, lang, gender in rows:
        ex = S.load_stella_example(os.path.join(DATA, fname + ".wav"),
                                   os.path.join(DATA, fname + ".TextGrid"),
                                   group=lang, speaker=fname)
        ex["gender"] = gender
        examples.append(ex)
    return examples


# ----------------------------------------------------- H1: CTC lens ---------
def experiment_h1(model, processor, eng, spa, num_layers):
    print("\n=== H1: CTC-lens WER/CER per layer ===")
    per = {"eng": {"wer": [], "cer": [], "names": [e["speaker"] for e in eng]},
           "spa": {"wer": [], "cer": [], "names": [e["speaker"] for e in spa]}}
    for ex in eng + spa:
        iv = processor(ex["audio"]["array"], sampling_rate=16000,
                       return_tensors="pt", padding="longest").input_values
        with torch.no_grad():
            hs = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states
        ref = ex["text"]
        wers, cers = [], []
        for L in range(num_layers):
            hyp = S.CTC_lens_transcription(hs[L], model)[0].lower().strip()
            wers.append(jiwer.wer(ref, hyp) if hyp else 1.0)
            cers.append(jiwer.cer(ref, hyp) if hyp else 1.0)
        per[ex["group"]]["wer"].append(wers)
        per[ex["group"]]["cer"].append(cers)
        print(f"  {ex['speaker']:11s} [{ex['group']}] layer12 WER={wers[-1]:.3f}")

    out = {}
    for g in ("eng", "spa"):
        w = np.array(per[g]["wer"]); c = np.array(per[g]["cer"])
        wm, wlo, whi = bootstrap_ci(w); cm, clo, chi = bootstrap_ci(c)
        out[g] = {"wer_mean": wm, "wer_ci": (wlo, whi), "wer_speakers": w,
                  "cer_mean": cm, "cer_ci": (clo, chi), "cer_speakers": c,
                  "names": per[g]["names"]}
    out["wer_p"] = mannwhitney_per_layer(out["eng"]["wer_speakers"], out["spa"]["wer_speakers"])
    out["cer_p"] = mannwhitney_per_layer(out["eng"]["cer_speakers"], out["spa"]["cer_speakers"])

    layers = np.arange(num_layers)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric, title, pkey in [(axes[0], "wer", "Word Error Rate", "wer_p"),
                                     (axes[1], "cer", "Character Error Rate", "cer_p")]:
        for g, col, lab in [("eng", ENG_C, "native (eng)"), ("spa", SPA_C, "accented (spa)")]:
            m = out[g][metric + "_mean"]; lo, hi = out[g][metric + "_ci"]
            ax.plot(layers, m, "-o", color=col, label=lab, ms=4)
            ax.fill_between(layers, lo, hi, color=col, alpha=0.15)
        top = max(out["eng"][metric + "_mean"].max(), out["spa"][metric + "_mean"].max())
        _sig_markers(ax, out[pkey], y=top * 1.04)
        ax.set_xlabel("layer"); ax.set_ylabel(metric.upper()); ax.set_title(title)
        ax.grid(alpha=0.3); ax.set_xticks(layers)
    axes[0].legend(fontsize=8)
    fig.suptitle("H1 — CTC-lens transcription error by layer (bands = bootstrap 95% CI)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H1_ctc_lens_wer_cer.png"), dpi=140); plt.close(fig)

    L = num_layers - 1
    first_sig = next((l for l, p in enumerate(out["wer_p"]) if p < 0.05), None)
    print(f"  layer12 WER native={out['eng']['wer_mean'][L]:.3f} accented={out['spa']['wer_mean'][L]:.3f}"
          f"  MWU p={out['wer_p'][L]:.2e}  first-sig-layer={first_sig}")
    return out


# --------------------------------------- H2: phoneme probing ----------------
def sort_subset(fs_all, examples_all, idxs, num_layers):
    """Sort a subset of speakers' frame states by phoneme (re-indexed 0..k-1)."""
    idxs = list(idxs)
    sub_fs = {L: {j: fs_all[L][i] for j, i in enumerate(idxs)} for L in range(num_layers)}
    sub_data = [examples_all[i] for i in idxs]
    return S.sort_states_per_phoneme(sub_data, sub_fs, num_layers)


def _h2_curves(ps_train, ps_nat, ps_acc, num_layers):
    """Per-category logistic probes (one split); returns mean-over-category curves + per-cat."""
    per_cat = {}
    for cat, phones in S.PHONEME_DICT.items():
        nat_accs, acc_accs = [], []
        for L in range(num_layers):
            trX, trY = S.balance_classes(*S.phoneme_data_loader(ps_train, L, target_phonemes=phones))
            if len(set(trY)) < 2:
                nat_accs.append(np.nan); acc_accs.append(np.nan); continue
            probe = OneVsRestClassifier(
                LogisticRegression(solver="liblinear", penalty="l2", max_iter=10))
            probe.fit(trX, trY)
            def ev(ps):
                teX, teY = S.balance_classes(*S.phoneme_data_loader(ps, L, target_phonemes=phones))
                if len(teY) == 0 or len(set(teY)) < 2:
                    return np.nan
                return accuracy_score(teY, probe.predict(teX))
            nat_accs.append(ev(ps_nat)); acc_accs.append(ev(ps_acc))
        per_cat[cat] = {"native": np.array(nat_accs), "accented": np.array(acc_accs)}
    nat_mean = np.nanmean([per_cat[c]["native"] for c in per_cat], 0)
    acc_mean = np.nanmean([per_cat[c]["accented"] for c in per_cat], 0)
    return nat_mean, acc_mean, per_cat


def experiment_h2(fs_eng, ex_eng, fs_spa, ex_spa, num_layers, n_splits=N_SPLITS):
    # Average over n_splits random native 7/3 splits so the phoneme gap is not an
    # artifact of which 7 speakers trained the probe. Accented test = all 10 spa.
    print(f"\n=== H2: phoneme probing (train native, test native vs accented), {n_splits} splits ===")
    ps_acc = sort_subset(fs_spa, ex_spa, range(len(ex_spa)), num_layers)
    rng = np.random.RandomState(SEED)
    nat_all, acc_all = [], []
    pc_nat = {c: [] for c in S.PHONEME_DICT}; pc_acc = {c: [] for c in S.PHONEME_DICT}
    for s in range(n_splits):
        order = rng.permutation(len(ex_eng))
        ps_tr = sort_subset(fs_eng, ex_eng, order[:7], num_layers)
        ps_te = sort_subset(fs_eng, ex_eng, order[7:], num_layers)
        nat_mean, acc_mean, per_cat = _h2_curves(ps_tr, ps_te, ps_acc, num_layers)
        nat_all.append(nat_mean); acc_all.append(acc_mean)
        for c in S.PHONEME_DICT:
            pc_nat[c].append(per_cat[c]["native"]); pc_acc[c].append(per_cat[c]["accented"])
    nat_all = np.array(nat_all); acc_all = np.array(acc_all)   # (K, L)
    nat_m, nat_lo, nat_hi = bootstrap_ci(nat_all); acc_m, acc_lo, acc_hi = bootstrap_ci(acc_all)
    layers = np.arange(num_layers)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for m, lo, hi, col, lab in [(nat_m, nat_lo, nat_hi, ENG_C, "test: held-out native"),
                                (acc_m, acc_lo, acc_hi, SPA_C, "test: accented")]:
        ax.plot(layers, m, "-o", color=col, label=lab, ms=4)
        ax.fill_between(layers, lo, hi, color=col, alpha=0.15)
    ax.set_xlabel("layer"); ax.set_ylabel("phoneme-probe accuracy (mean over categories)")
    ax.set_title(f"H2 — phoneme decodability by layer\n(probe trained on native; bands = 95% CI over {n_splits} splits)")
    ax.grid(alpha=0.3); ax.set_xticks(layers); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H2_phoneme_probing.png"), dpi=140); plt.close(fig)

    # per-category small multiples (averaged over splits)
    fig, axes = plt.subplots(1, len(S.PHONEME_DICT), figsize=(3.0 * len(S.PHONEME_DICT), 3.2), sharey=True)
    per_category = {}
    for ax, cat in zip(axes, S.PHONEME_DICT):
        cn = np.nanmean(pc_nat[cat], 0); ca = np.nanmean(pc_acc[cat], 0)
        per_category[cat] = {"native": cn.tolist(), "accented": ca.tolist()}
        ax.plot(layers, cn, "-o", color=ENG_C, ms=3); ax.plot(layers, ca, "-o", color=SPA_C, ms=3)
        ax.set_title(cat, fontsize=10); ax.set_xlabel("layer"); ax.grid(alpha=0.3); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy")
    fig.suptitle(f"H2 — per phoneme-category (blue=native, red=accented; mean of {n_splits} splits)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H2_phoneme_probing_by_category.png"), dpi=140); plt.close(fig)

    print(f"  native peak {np.nanmax(nat_m):.3f}  accented peak {np.nanmax(acc_m):.3f}")
    return {"native_mean": nat_m, "accented_mean": acc_m, "native_ci": (nat_lo, nat_hi),
            "accented_ci": (acc_lo, acc_hi), "native_splits": nat_all, "accented_splits": acc_all,
            "per_category": per_category, "n_splits": n_splits}


# ------------------------------------------- H3: envelope control -----------
def _stack(fs, num_layers):
    for L in range(num_layers):
        for wi in list(fs[L].keys()):
            fs[L][wi] = torch.stack(fs[L][wi]).numpy()


def _envelopes(examples):
    # Envelope on a per-utterance zero-mean / unit-variance waveform, matching
    # Wav2Vec2's input normalization. The Speech Accent Archive has heterogeneous
    # recording gain; normalizing makes the target gain-invariant so H3 tests
    # acoustic *encoding*, not microphone level.
    out = {}
    for i, ex in enumerate(examples):
        a = ex["audio"]["array"].astype(np.float64)
        a = (a - a.mean()) / (a.std() + 1e-8)
        out[i] = S.amplitude_envelope(a, 16000)[0]
    return out


def _xy_for(fs, envs, L, idxs):
    """Non-mutating envelope (X,y) builder (same alignment as Lab 1's loader)."""
    Xs, ys = [], []
    for wi in idxs:
        f = np.asarray(fs[L][wi]); e = np.asarray(envs[wi])
        m = min(len(f), len(e))
        Xs.append(f[:m]); ys.append(e[:m])
    return np.concatenate(Xs), np.concatenate(ys)


def _loso_folds(fs, envs, n, num_layers):
    """Leave-one-speaker-out R^2: returns the (n_speakers, n_layers) fold matrix."""
    folds = np.empty((n, num_layers))
    for L in range(num_layers):
        for test_wi in range(n):
            train_idx = [i for i in range(n) if i != test_wi]
            Xtr, ytr = _xy_for(fs, envs, L, train_idx)
            Xte, yte = _xy_for(fs, envs, L, [test_wi])
            folds[test_wi, L] = LinearRegression().fit(Xtr, ytr).score(Xte, yte)
    return folds


def experiment_h3(fs_eng, ex_eng, fs_spa, ex_spa, num_layers):
    # WITHIN-GROUP control via leave-one-speaker-out CV; bands = bootstrap 95% CI
    # over the per-speaker folds. Overlap => acoustic front-end treats both groups
    # alike, so the H1/H2 gaps are linguistic not low-level artifacts.
    print("\n=== H3: envelope control, leave-one-speaker-out (R^2 per layer) ===")
    _stack(fs_eng, num_layers); _stack(fs_spa, num_layers)
    env_eng, env_spa = _envelopes(ex_eng), _envelopes(ex_spa)
    nat_folds = _loso_folds(fs_eng, env_eng, len(ex_eng), num_layers)
    acc_folds = _loso_folds(fs_spa, env_spa, len(ex_spa), num_layers)
    nat_m, nat_lo, nat_hi = bootstrap_ci(nat_folds)
    acc_m, acc_lo, acc_hi = bootstrap_ci(acc_folds)
    r2_p = mannwhitney_per_layer(nat_folds, acc_folds, alt_accented_greater=False)  # native > accented
    for L in range(num_layers):
        print(f"  layer {L:2d}  R2 native={nat_m[L]:.3f}  accented={acc_m[L]:.3f}  (p={r2_p[L]:.2g})")

    layers = np.arange(num_layers)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for m, lo, hi, col, lab in [(nat_m, nat_lo, nat_hi, ENG_C, "native (eng)"),
                                (acc_m, acc_lo, acc_hi, SPA_C, "accented (spa)")]:
        ax.plot(layers, m, "-o", color=col, label=lab, ms=4)
        ax.fill_between(layers, lo, hi, color=col, alpha=0.15)
    ax.set_xlabel("layer"); ax.set_ylabel("envelope probe $R^2$ (leave-one-speaker-out)")
    ax.set_title("H3 — amplitude-envelope decodability by layer\n(within-group control; bands = bootstrap 95% CI)")
    ax.grid(alpha=0.3); ax.set_xticks(layers); ax.legend(fontsize=8)
    ax.set_ylim(max(-0.6, min(nat_lo.min(), acc_lo.min()) - 0.05), 1.0)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H3_envelope_r2.png"), dpi=140); plt.close(fig)
    return {"native_r2": nat_m, "accented_r2": acc_m, "native_ci": (nat_lo, nat_hi),
            "accented_ci": (acc_lo, acc_hi), "native_folds": nat_folds, "accented_folds": acc_folds,
            "r2_p": r2_p}


# ------------------------------------------ per-speaker scatter --------------
def make_scatter(h1, h3, num_layers, seed=SEED):
    """Per-speaker distributions at the decisive layer: H1 WER (layer 12) and
    H3 envelope R^2 (peak native layer), with Mann-Whitney p-values."""
    rng = np.random.RandomState(seed)
    L12 = num_layers - 1
    wer_e = h1["eng"]["wer_speakers"][:, L12]; wer_s = h1["spa"]["wer_speakers"][:, L12]
    pL = int(np.nanargmax(h3["native_r2"]))
    r2_e = h3["native_folds"][:, pL]; r2_s = h3["accented_folds"][:, pL]
    p_wer = mannwhitneyu(wer_s, wer_e, alternative="greater").pvalue
    p_r2 = mannwhitneyu(r2_e, r2_s, alternative="greater").pvalue

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    panels = [(axes[0], f"H1: layer {L12} WER per speaker", wer_e, wer_s, p_wer, "WER", h1),
              (axes[1], f"H3: layer {pL} envelope $R^2$ per speaker", r2_e, r2_s, p_r2, "$R^2$", None)]
    for ax, title, ev, sv, p, ylab, src in panels:
        for x0, vals, col in [(0, ev, ENG_C), (1, sv, SPA_C)]:
            jit = x0 + (rng.rand(len(vals)) - 0.5) * 0.12
            ax.scatter(jit, vals, color=col, s=42, alpha=0.85, zorder=3)
            ax.hlines(np.mean(vals), x0 - 0.18, x0 + 0.18, color=col, lw=2, zorder=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["native (eng)", "accented (spa)"])
        ax.set_ylabel(ylab); ax.set_title(title); ax.grid(alpha=0.3, axis="y")
        ax.annotate(f"Mann-Whitney p = {p:.2g}", xy=(0.5, 0.02), xycoords="axes fraction",
                    ha="center", fontsize=9)
    # label the WER outlier
    names = h1["spa"]["names"]; oi = int(np.argmax(wer_s))
    axes[0].annotate(names[oi], xy=(1, wer_s[oi]), xytext=(1.12, wer_s[oi]),
                     fontsize=8, va="center", color=SPA_C)
    fig.suptitle("Per-speaker distributions at the decisive layer", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "per_speaker_scatter.png"), dpi=140); plt.close(fig)
    return {"p_wer_layer12": float(p_wer), "p_r2_peak": float(p_r2), "r2_peak_layer": pL}


# ----------------------------------------------------------------- main -----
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

    h1 = experiment_h1(model, processor, eng, spa, num_layers)

    # extract each group's 10 speakers once; H2 (sorts, reads) before H3 (stacks/mutates)
    fs_eng = S.extract_hidden_states(model, processor, eng, num_layers)
    fs_spa = S.extract_hidden_states(model, processor, spa, num_layers)
    h2 = experiment_h2(fs_eng, eng, fs_spa, spa, num_layers)
    h3 = experiment_h3(fs_eng, eng, fs_spa, spa, num_layers)
    sc = make_scatter(h1, h3, num_layers)

    # combined panel
    layers = np.arange(num_layers)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(layers, h1["eng"]["wer_mean"], "-o", color=ENG_C, ms=4, label="native")
    ax[0].plot(layers, h1["spa"]["wer_mean"], "-o", color=SPA_C, ms=4, label="accented")
    ax[0].set_title("H1 CTC-lens WER"); ax[0].legend()
    ax[1].plot(layers, h2["native_mean"], "-o", color=ENG_C, ms=4)
    ax[1].plot(layers, h2["accented_mean"], "-o", color=SPA_C, ms=4)
    ax[1].set_title("H2 phoneme accuracy")
    ax[2].plot(layers, h3["native_r2"], "-o", color=ENG_C, ms=4)
    ax[2].plot(layers, h3["accented_r2"], "-o", color=SPA_C, ms=4)
    ax[2].set_title("H3 envelope $R^2$")
    for a in ax:
        a.set_xlabel("layer"); a.grid(alpha=0.3); a.set_xticks(layers)
    fig.suptitle("Accent robustness across Wav2Vec2 layers (blue=native, red=accented)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "combined_panel.png"), dpi=140); plt.close(fig)

    # ---- outlier-leverage check on the H1 headline gap ----
    L = num_layers - 1
    wer_s = h1["spa"]["wer_speakers"][:, L]
    drop = int(np.argmax(wer_s))
    acc_wo = float(np.mean(np.delete(wer_s, drop)))
    nat12 = float(h1["eng"]["wer_mean"][L]); acc12 = float(h1["spa"]["wer_mean"][L])

    np.savez(os.path.join(ASSETS, "results.npz"),
             h1_eng_wer=h1["eng"]["wer_mean"], h1_spa_wer=h1["spa"]["wer_mean"],
             h1_eng_cer=h1["eng"]["cer_mean"], h1_spa_cer=h1["spa"]["cer_mean"],
             h1_wer_p=h1["wer_p"], h2_native=h2["native_mean"], h2_accented=h2["accented_mean"],
             h3_native=h3["native_r2"], h3_accented=h3["accented_r2"], h3_r2_p=h3["r2_p"])
    with open(os.path.join(ASSETS, "results.json"), "w") as f:
        json.dump({
            "h1": {"eng_wer": h1["eng"]["wer_mean"].tolist(), "spa_wer": h1["spa"]["wer_mean"].tolist(),
                   "eng_cer": h1["eng"]["cer_mean"].tolist(), "spa_cer": h1["spa"]["cer_mean"].tolist(),
                   "wer_p_per_layer": h1["wer_p"].tolist(), "cer_p_per_layer": h1["cer_p"].tolist()},
            "h2": {"native_mean": h2["native_mean"].tolist(), "accented_mean": h2["accented_mean"].tolist(),
                   "n_splits": h2["n_splits"], "per_category": h2["per_category"]},
            "h3": {"native_r2": h3["native_r2"].tolist(), "accented_r2": h3["accented_r2"].tolist(),
                   "r2_p_per_layer": h3["r2_p"].tolist()},
            "stats": {"h1_layer12_wer_p": float(h1["wer_p"][L]),
                      "h1_first_sig_layer": next((int(l) for l, p in enumerate(h1["wer_p"]) if p < 0.05), None),
                      "h1_acc_wer_excl_outlier": acc_wo, "h1_outlier": h1["spa"]["names"][drop],
                      **sc},
        }, f, indent=2)

    with open(os.path.join(ASSETS, "results_summary.md"), "w") as f:
        f.write("# Phase 1 results — accent robustness of Wav2Vec2 (with statistics)\n\n")
        f.write(f"n = {len(eng)} native + {len(spa)} accented speakers · bootstrap {N_BOOT}× · "
                f"H2 over {h2['n_splits']} splits · H3 leave-one-speaker-out\n\n")
        f.write("## H1 — CTC-lens (layer 12)\n")
        f.write(f"- native WER {nat12:.3f} / CER {h1['eng']['cer_mean'][L]:.3f}\n")
        f.write(f"- accented WER {acc12:.3f} / CER {h1['spa']['cer_mean'][L]:.3f}\n")
        f.write(f"- Mann-Whitney U (accented>native): **p = {h1['wer_p'][L]:.2e}**; "
                f"gap first significant at layer {next((l for l,p in enumerate(h1['wer_p']) if p<0.05), '—')}\n")
        f.write(f"- outlier leverage: dropping {h1['spa']['names'][drop]} (WER {wer_s[drop]:.3f}) "
                f"-> accented mean {acc_wo:.3f} (still {acc_wo/nat12:.1f}× native)\n\n")
        f.write("## H2 — phoneme probe (peak layer, mean of splits)\n")
        f.write(f"- native peak {np.nanmax(h2['native_mean']):.3f} @ layer {int(np.nanargmax(h2['native_mean']))}\n")
        f.write(f"- accented peak {np.nanmax(h2['accented_mean']):.3f} @ layer {int(np.nanargmax(h2['accented_mean']))}\n\n")
        f.write("## H3 — envelope R^2 (peak layer) + per-speaker test\n")
        f.write(f"- native peak {np.nanmax(h3['native_r2']):.3f}  accented peak {np.nanmax(h3['accented_r2']):.3f}\n")
        f.write(f"- per-speaker MWU at layer {sc['r2_peak_layer']} (native>accented): p = {sc['p_r2_peak']:.2g}\n")
    print(f"\nH1 layer12 MWU p={h1['wer_p'][L]:.2e} | accented WER w/o outlier={acc_wo:.3f} "
          f"| H3 peak p={sc['p_r2_peak']:.2g}")
    print("ALL DONE — see ./assets/")


if __name__ == "__main__":
    main()
