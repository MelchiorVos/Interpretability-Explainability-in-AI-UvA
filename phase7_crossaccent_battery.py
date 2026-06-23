"""
phase7_crossaccent_battery.py — Phase 7: port the full Spanish/English battery to all 6 accents.

Phases 1-3 ran a rich battery on the SAA Spanish/English set; only some analyses got 6-accent analogs
(Phases 4-6). This phase reproduces the REST for all 6 L1 accents (L2-ARCTIC) vs the CMU native baseline,
so every Spanish figure has a cross-accent counterpart:

  WER+CER   H1 with CER added (G1 was WER-only)            -> phase7_wer_cer.png
  H4a       per-layer native-vs-accent decodability (LOSO) -> phase7_accent_probe.png
  H3        amplitude-envelope R^2 control by layer         -> phase7_envelope_r2.png
  H2cat     per phoneme-category native->accent gap         -> phase7_phoneme_by_category.png
  H7        per-accent native<->accent CKA geometry         -> phase7_cka.png
  H4d       ablate the MLP carrier (L8), gap shrink?         -> phase7_ablation.png
  H5        steering null at the carrier layer               -> phase7_steering.png
  scatter   per-speaker layer-12 WER                         -> phase7_per_speaker.png
  combined  WER / phoneme / envelope side by side            -> phase7_combined.png

Strictly additive: imports Phases 1-6 read-only. Reuses run_phase1 (_envelopes/_loso_folds/bootstrap_ci),
stella_lib (extract/probe/envelope/phoneme helpers), phase2_causal (ablate_hook/patch_hook/forward_wer),
phase3_extensions (cka/gram_linear), phase4_crossaccent (shared_utt_ids), phase5 (prep/COLORS).

Run: python phase7_crossaccent_battery.py Spanish   # pilot (validate vs Phase 1-3)
     python phase7_crossaccent_battery.py all        # all 6 accents
ASCII prints only; files opened encoding="utf-8".
"""
import os
import gc
import sys
import json
import warnings
warnings.filterwarnings("ignore")
from collections import defaultdict

import numpy as np
import torch
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
import phase4_data as D
import phase2_causal as P2
import phase3_extensions as P3
import phase5_crossaccent_causal as P5
import phase4_crossaccent as P4
from run_phase1 import bootstrap_ci, _envelopes, _loso_folds, _stack

ASSETS = P5.ASSETS
SEED = 42
UTTS = 30            # utts/speaker for frame extraction (memory-bound)
NACC_SPK = 3         # accent speakers per L1
PROBE_FRAMES = 100   # frames/speaker subsample for H4a
CARRIER = 8          # encoder layer of the MLP carrier (Phase 5)
NATIVE_C = "#1f77b4"


def chosen_accents():
    spec = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else "Spanish"
    if spec.lower() == "all":
        return list(D.L2_SPEAKERS.keys())
    return [a.strip() for a in spec.split(",") if a.strip()]


# ------------------------------------------------------------- examples -----
def build_native(uids):
    out = []
    for s in D.CMU_SPEAKERS:
        pr = D.load_cmu_prompts(s)
        for u in uids:
            try:
                ex = D.load_cmuarctic_utterance(s, u, pr); ex["utt"] = u; out.append(ex)
            except Exception as e:
                print("  skip nat", s, u, repr(e)[:40])
    return out


def build_accent(acc, uids):
    out = []
    for s in D.L2_SPEAKERS[acc][:NACC_SPK]:
        avail = set(D.l2_list_utterances(s, "textgrid"))
        for u in uids:
            if u not in avail:
                continue
            try:
                ex = D.load_l2arctic_from_zip(s, u, acc); ex["utt"] = u; out.append(ex)
            except Exception as e:
                print("  skip", acc, s, u, repr(e)[:40])
    return out


def frames_np(model, processor, examples, num_layers):
    """Extract hidden states and stack each (wi) to a numpy (n_frames, H) array."""
    fs = S.extract_hidden_states(model, processor, examples, num_layers)
    _stack(fs, num_layers)   # mutate lists -> numpy arrays
    return fs


# ----------------------------------------------------- WER + CER (H1) -------
def per_layer_wer_cer(model, processor, examples, num_layers):
    W, C, spk = [], [], []
    for ex in examples:
        iv = P2.input_values(processor, ex["audio"]["array"])
        with torch.no_grad():
            hs = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states
        ref = ex["text"]; wr, cr = [], []
        for L in range(num_layers):
            hyp = S.CTC_lens_transcription(hs[L], model)[0].lower().strip()
            wr.append(jiwer.wer(ref, hyp) if hyp else 1.0)
            cr.append(jiwer.cer(ref, hyp) if hyp else 1.0)
        W.append(wr); C.append(cr); spk.append(ex["speaker"])
    return np.array(W), np.array(C), spk


def _by_speaker(mat, spk):
    return np.array([mat[[i for i, x in enumerate(spk) if x == s]].mean(0) for s in sorted(set(spk))])


# --------------------------------------------------- H4a accent probe -------
def accent_probe(fs_n, ex_n, fs_a, ex_a, num_layers, rng):
    """Per-layer LOSO logistic decodability native(0) vs accent(1)."""
    feats, labels, who = {L: [] for L in range(num_layers)}, [], []
    groups = [(fs_n, ex_n, 0), (fs_a, ex_a, 1)]
    for fs, exs, lab in groups:
        for wi in range(len(exs)):
            who.append((exs[wi]["speaker"], lab)); labels.append(lab)
            for L in range(num_layers):
                arr = fs[L][wi]
                idx = rng.choice(len(arr), size=min(PROBE_FRAMES, len(arr)), replace=False)
                feats[L].append(arr[idx])
    n = len(labels)
    speakers = sorted(set(who))
    acc = np.zeros((len(speakers), num_layers))
    for L in range(num_layers):
        for si, sp in enumerate(speakers):
            te = [i for i in range(n) if who[i] == sp]
            tr = [i for i in range(n) if who[i] != sp]
            Xtr = np.concatenate([feats[L][i] for i in tr])
            ytr = np.concatenate([[labels[i]] * len(feats[L][i]) for i in tr])
            Xte = np.concatenate([feats[L][i] for i in te])
            clf = LogisticRegression(max_iter=200).fit(Xtr, ytr)
            acc[si, L] = accuracy_score([labels[te[0]]] * len(Xte), clf.predict(Xte))
    return acc.mean(0)


# --------------------------------------------------- H3 envelope (R2) -------
def envelope_r2(fs, examples, num_layers):
    envs = _envelopes(examples)
    return _loso_folds(fs, envs, len(examples), num_layers).mean(0)


# ------------------------------------------- H2 phoneme by category ---------
def phoneme_category_gap(fs_n, ex_n, fs_a, ex_a, num_layers):
    ps_n = S.sort_states_per_phoneme(ex_n, fs_n, num_layers)
    ps_a = S.sort_states_per_phoneme(ex_a, fs_a, num_layers)
    cats = list(S.PHONEME_DICT)
    gap = {c: np.full(num_layers, np.nan) for c in cats}
    for c in cats:
        ph = S.PHONEME_DICT[c]
        for L in range(num_layers):
            trX, trY = S.balance_classes(*S.phoneme_data_loader(ps_n, L, target_phonemes=ph))
            if len(set(trY)) < 2:
                continue
            probe = OneVsRestClassifier(LogisticRegression(solver="liblinear", max_iter=10)).fit(trX, trY)
            def ev(ps):
                teX, teY = S.balance_classes(*S.phoneme_data_loader(ps, L, target_phonemes=ph))
                return accuracy_score(teY, probe.predict(teX)) if len(teX) else np.nan
            gap[c][L] = ev(ps_n) - ev(ps_a)
    return gap


# ------------------------------------------------------- H7 CKA -------------
def _utt_matrix(fs, examples, speakers, utts, L):
    by = defaultdict(list)
    for wi, ex in enumerate(examples):
        if ex["speaker"] in speakers and ex["utt"] in utts:
            by[ex["utt"]].append(fs[L][wi].mean(0))
    keep = [u for u in utts if u in by]
    return np.array([np.mean(by[u], axis=0) for u in keep]), keep


def cka_curves(fs_n, ex_n, fs_a, ex_a, num_layers):
    nat_spk = sorted(set(e["speaker"] for e in ex_n))
    utts_n = set(e["utt"] for e in ex_n); utts_a = set(e["utt"] for e in ex_a)
    shared = sorted(utts_n & utts_a)
    half = len(nat_spk) // 2
    A, B = nat_spk[:half], nat_spk[half:]
    between, within = np.full(num_layers, np.nan), np.full(num_layers, np.nan)
    for L in range(num_layers):
        Xn, kn = _utt_matrix(fs_n, ex_n, set(nat_spk), shared, L)
        Xa, ka = _utt_matrix(fs_a, ex_a, set(e["speaker"] for e in ex_a), shared, L)
        common = [u for u in kn if u in set(ka)]
        if len(common) >= 4:
            ni = [kn.index(u) for u in common]; ai = [ka.index(u) for u in common]
            between[L] = P3.cka(P3.gram_linear(Xn[ni]), P3.gram_linear(Xa[ai]))
        Xaa, kaA = _utt_matrix(fs_n, ex_n, set(A), shared, L)
        Xbb, kaB = _utt_matrix(fs_n, ex_n, set(B), shared, L)
        c2 = [u for u in kaA if u in set(kaB)]
        if len(c2) >= 4:
            ia = [kaA.index(u) for u in c2]; ib = [kaB.index(u) for u in c2]
            within[L] = P3.cka(P3.gram_linear(Xaa[ia]), P3.gram_linear(Xbb[ib]))
    return between, within


# --------------------------------------------------- H4d ablation -----------
def ablation(model, processor, native_prep, accent_prep, num_enc):
    def grp(prep, mode):
        if mode is None:
            return np.array([p["base"] for p in prep])
        sub = model.wav2vec2.encoder.layers[CARRIER].feed_forward
        spec = [(sub, P2.ablate_hook(mode))]
        return np.array([P2.forward_wer(model, processor, p["iv"], p["text"], spec) for p in prep])
    out = {}
    for name, mode in [("baseline", None), ("zero mlp L%d" % CARRIER, "zero"), ("mean mlp L%d" % CARRIER, "mean")]:
        we, wa = grp(native_prep, mode), grp(accent_prep, mode)
        out[name] = {"native": float(we.mean()), "accent": float(wa.mean()),
                     "gap": float(wa.mean() - we.mean()), "overall": float(np.concatenate([we, wa]).mean())}
    return out


# --------------------------------------------------- H5 steering ------------
def steering(model, processor, accent_prep, fs_n, ex_n, fs_a, ex_a, num_layers):
    Lh = CARRIER + 1
    Fe = np.concatenate([fs_n[Lh][wi] for wi in range(len(ex_n))])
    Fa = np.concatenate([fs_a[Lh][wi] for wi in range(len(ex_a))])
    res_norm = float(np.linalg.norm(Fa, axis=1).mean())
    def unit(v):
        return v / (np.linalg.norm(v) + 1e-8)
    dirs = {"mean native-accent": unit(Fe.mean(0) - Fa.mean(0)),
            "random": unit(np.random.RandomState(SEED).randn(Fe.shape[1]))}
    alphas = [-1.0, -0.5, 0.0, 0.5, 1.0]
    curves = {}
    for dname, vec in dirs.items():
        vt = torch.tensor((vec * res_norm), dtype=torch.float32, device=S.DEVICE)
        row = []
        for a in alphas:
            def hook(m, inp, out, av=a):
                t, rebuild = P2._split_output(out)
                return rebuild(t + av * vt.to(t.dtype))
            h = model.wav2vec2.encoder.layers[CARRIER].register_forward_hook(hook)
            try:
                wers = [P2.forward_wer(model, processor, p["iv"], p["text"]) for p in accent_prep]
            finally:
                h.remove()
            row.append(float(np.mean(wers)))
        curves[dname] = row
    return {"alphas": alphas, "curves": curves}


# ============================================================== driver ======
def run(model, processor, accents, num_layers, num_enc):
    rng = np.random.RandomState(SEED)
    uids = P4.shared_utt_ids(accents, UTTS)
    print("shared prompts:", len(uids))

    native = build_native(uids)
    fs_n = frames_np(model, processor, native, num_layers)
    Wn, Cn, spk_n = per_layer_wer_cer(model, processor, native, num_layers)
    nat_wer = _by_speaker(Wn, spk_n); nat_cer = _by_speaker(Cn, spk_n)
    nat_env = envelope_r2(fs_n, native, num_layers)
    # native prep for ablation/steering (recipients-style, reuse P5.prep_recipient)
    nat_prep = [P5.prep_recipient(model, processor, e) for e in native[:NACC_SPK * 3]]

    R = {"accents": accents, "native": {"wer": nat_wer.mean(0).tolist(), "cer": nat_cer.mean(0).tolist(),
                                        "wer_by_spk": nat_wer.tolist(), "envelope_r2": nat_env.tolist()}}
    per = {}
    for acc in accents:
        print("\n=== %s ===" % acc)
        ax = build_accent(acc, uids)
        fs_a = frames_np(model, processor, ax, num_layers)
        Wa, Ca, spk_a = per_layer_wer_cer(model, processor, ax, num_layers)
        a_wer = _by_speaker(Wa, spk_a); a_cer = _by_speaker(Ca, spk_a)
        probe = accent_probe(fs_n, native, fs_a, ax, num_layers, rng)
        env = envelope_r2(fs_a, ax, num_layers)
        catgap = phoneme_category_gap(fs_n, native, fs_a, ax, num_layers)
        betw, wthn = cka_curves(fs_n, native, fs_a, ax, num_layers)
        acc_prep = [P5.prep_recipient(model, processor, e) for e in ax[:NACC_SPK * 3]]
        abl = ablation(model, processor, nat_prep, acc_prep, num_enc)
        steer = steering(model, processor, acc_prep, fs_n, native, fs_a, ax, num_layers)
        per[acc] = {
            "wer": a_wer.mean(0).tolist(), "cer": a_cer.mean(0).tolist(), "wer_by_spk": a_wer.tolist(),
            "accent_probe": probe.tolist(), "envelope_r2": env.tolist(),
            "phoneme_cat_gap": {c: catgap[c].tolist() for c in catgap},
            "cka_between": betw.tolist(), "cka_within": wthn.tolist(),
            "ablation": abl, "steering": steer,
        }
        print("  L12 WER %.3f CER %.3f | probe peak %.2f@L%d | envR2 L0 %.2f | ablation gap base %.3f->zero %.3f"
              % (a_wer.mean(0)[-1], a_cer.mean(0)[-1], np.nanmax(probe), int(np.nanargmax(probe)),
                 env[0], abl["baseline"]["gap"], abl["zero mlp L%d" % CARRIER]["gap"]))
        del fs_a, ax, acc_prep; gc.collect()
    R["per_accent"] = per
    return R


# =============================================================== plots ======
def plot_all(R, accents, num_layers):
    layers = np.arange(num_layers)
    col = lambda a: P5.COLORS.get(a, "#555")

    # 1) WER + CER
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, key, ttl in [(axes[0], "wer", "WER"), (axes[1], "cer", "CER")]:
        ax.plot(layers, R["native"][key], "-o", color=NATIVE_C, ms=3, label="native")
        for a in accents:
            ax.plot(layers, R["per_accent"][a][key], "-o", color=col(a), ms=3, label=a)
        ax.set_title("H1 - %s by layer" % ttl); ax.set_xlabel("layer"); ax.set_ylabel(ttl)
        ax.set_xticks(layers); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase7_wer_cer.png"), dpi=140); plt.close(fig)

    # 2) accent probe
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for a in accents:
        ax.plot(layers, R["per_accent"][a]["accent_probe"], "-o", color=col(a), ms=3, label=a)
    ax.axhline(0.5, ls="--", color="grey", lw=1, label="chance")
    ax.set_title("H4a - native-vs-accent decodability by layer (LOSO)")
    ax.set_xlabel("layer"); ax.set_ylabel("accuracy"); ax.set_xticks(layers); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase7_accent_probe.png"), dpi=140); plt.close(fig)

    # 3) envelope R2
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(layers, R["native"]["envelope_r2"], "-o", color=NATIVE_C, ms=3, label="native")
    for a in accents:
        ax.plot(layers, R["per_accent"][a]["envelope_r2"], "-o", color=col(a), ms=3, label=a)
    ax.set_title("H3 - amplitude-envelope R^2 by layer (acoustic control)")
    ax.set_xlabel("layer"); ax.set_ylabel("R^2 (LOSO)"); ax.set_xticks(layers); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase7_envelope_r2.png"), dpi=140); plt.close(fig)

    # 4) phoneme by category (small multiples)
    cats = list(S.PHONEME_DICT)
    fig, axs = plt.subplots(1, len(cats), figsize=(3 * len(cats), 3.2), sharey=True, squeeze=False)
    for ax, c in zip(axs[0], cats):
        for a in accents:
            ax.plot(layers, R["per_accent"][a]["phoneme_cat_gap"][c], "-o", color=col(a), ms=2, label=a)
        ax.axhline(0, color="grey", lw=0.8); ax.set_title(c); ax.set_xlabel("layer"); ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("native->accent gap"); axs[0][-1].legend(fontsize=6)
    fig.suptitle("H2 - phoneme-category native->accent accuracy gap by layer", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(ASSETS, "phase7_phoneme_by_category.png"), dpi=140); plt.close(fig)

    # 5) CKA small multiples
    n = len(accents); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axs.flat:
        ax.set_visible(False)
    for k, a in enumerate(accents):
        ax = axs[k // ncol][k % ncol]; ax.set_visible(True)
        ax.plot(layers, R["per_accent"][a]["cka_within"], "-o", color="#1f77b4", ms=3, label="within native")
        ax.plot(layers, R["per_accent"][a]["cka_between"], "-o", color=col(a), ms=3, label="native<->accent")
        ax.set_title(a); ax.set_xlabel("layer"); ax.set_xticks(layers); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7); ax.set_ylabel("CKA")
    fig.suptitle("H7 - native<->accent CKA (between) vs within-native ceiling, by layer", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(ASSETS, "phase7_cka.png"), dpi=140); plt.close(fig)

    # 6) ablation
    fig, ax = plt.subplots(figsize=(1.6 * len(accents) + 3, 4.4))
    x = np.arange(len(accents)); w = 0.25
    base = [R["per_accent"][a]["ablation"]["baseline"]["gap"] for a in accents]
    zero = [R["per_accent"][a]["ablation"]["zero mlp L%d" % CARRIER]["gap"] for a in accents]
    overall = [R["per_accent"][a]["ablation"]["zero mlp L%d" % CARRIER]["overall"] for a in accents]
    ax.bar(x - w, base, w, color="#888", label="baseline gap")
    ax.bar(x, zero, w, color="#d62728", label="gap after zero-ablate MLP@L%d" % CARRIER)
    ax.bar(x + w, overall, w, color="#000", alpha=0.4, label="overall WER (ablated)")
    ax.set_xticks(x); ax.set_xticklabels(accents, rotation=15, ha="right"); ax.grid(alpha=0.3, axis="y")
    ax.set_ylabel("WER"); ax.set_title("H4d - ablating the MLP carrier: gap shrink vs transcription damage")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase7_ablation.png"), dpi=140); plt.close(fig)

    # 7) steering small multiples
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axs.flat:
        ax.set_visible(False)
    for k, a in enumerate(accents):
        ax = axs[k // ncol][k % ncol]; ax.set_visible(True)
        st = R["per_accent"][a]["steering"]
        for dname, c in [("mean native-accent", col(a)), ("random", "#888")]:
            ax.plot(st["alphas"], st["curves"][dname], "-o", ms=3, color=c, label=dname)
        ax.set_title(a); ax.set_xlabel("alpha"); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=6); ax.set_ylabel("accent WER")
    fig.suptitle("H5 - steering at the carrier layer (null: principled ~ random)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(ASSETS, "phase7_steering.png"), dpi=140); plt.close(fig)

    # 8) per-speaker scatter (layer 12 WER)
    fig, ax = plt.subplots(figsize=(1.4 * (len(accents) + 1) + 2, 4.4))
    groups = [("native", NATIVE_C, np.array(R["native"]["wer_by_spk"]))]
    for a in accents:
        groups.append((a, col(a), np.array(R["per_accent"][a]["wer_by_spk"])))
    for xi, (name, c, mat) in enumerate(groups):
        y = mat[:, -1]
        ax.scatter([xi] * len(y), y, color=c, s=30)
        ax.scatter([xi], [y.mean()], color=c, marker="_", s=400)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], rotation=15, ha="right")
    ax.set_ylabel("layer-12 WER"); ax.set_title("Per-speaker layer-12 WER (bar = group mean)"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase7_per_speaker.png"), dpi=140); plt.close(fig)

    # 9) combined panel
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for a in accents:
        axes[0].plot(layers, R["per_accent"][a]["wer"], "-", color=col(a), label=a)
        axes[1].plot(layers, R["per_accent"][a]["accent_probe"], "-", color=col(a))
        axes[2].plot(layers, R["per_accent"][a]["envelope_r2"], "-", color=col(a))
    axes[0].plot(layers, R["native"]["wer"], "--", color=NATIVE_C, label="native")
    axes[2].plot(layers, R["native"]["envelope_r2"], "--", color=NATIVE_C)
    for ax, t in zip(axes, ["WER (orthographic)", "accent decodability", "envelope R^2 (acoustic)"]):
        ax.set_title(t); ax.set_xlabel("layer"); ax.set_xticks(layers); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.suptitle("Combined - orthographic / accent / acoustic by layer, 6 accents", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(ASSETS, "phase7_combined.png"), dpi=140); plt.close(fig)


def main():
    S.set_seed(SEED)
    accents = chosen_accents()
    print("PHASE 7 - full battery port - accents:", accents)
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    S.model_processor = processor
    num_layers = model.config.num_hidden_layers + 1
    num_enc = model.config.num_hidden_layers
    print("DEVICE:", S.DEVICE, "| utts/spk:", UTTS, "| accent spk:", NACC_SPK)

    R = run(model, processor, accents, num_layers, num_enc)
    plot_all(R, accents, num_layers)
    with open(os.path.join(ASSETS, "phase7_results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, default=P5._json_default)
    print("\nPhase 7 done. Wrote 9 assets/phase7_*.png + phase7_results.json")


if __name__ == "__main__":
    main()
