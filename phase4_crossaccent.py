"""
phase4_crossaccent.py — Phase 4: cross-accent generalization (NEW FILE).

Phases 1-3 asked *where* a single (Spanish) accent breaks Wav2Vec2. Phase 4 asks
whether those findings GENERALIZE across L1 accents, using L2-ARCTIC (6 L1s, gold
phone-error annotations) vs CMU ARCTIC (native US baseline, same ARCTIC prompts).

Strictly additive: this module only *imports* the Phase 1-3 code and reuses it
read-only (stella_lib as S; bootstrap_ci / mannwhitney_per_layer / _sig_markers
from run_phase1). Nothing in phase 1-3 is edited.

Experiments (per accent vs native):
  G1  CTC-lens WER by layer, native vs each accent. Does the late-layer collapse +
      accent gap replicate per L1? (first-significant layer + layer-12 gap.)
  G2  Phoneme-probe gap by layer: probes trained on NATIVE CMU frames, tested on
      held-out native vs each accent. Does "narrows with depth" hold per L1?
  G3  GOLD phone-error signatures from L2-ARCTIC annotation/ (canonical,perceived,
      tag). Per-accent top errored phones + substitution pairs; cross-check Spanish
      against the SAA H6 word-level proxy.

Execution: PILOT first (Spanish + Mandarin) then scale ACCENTS to all 6. Pick via
the PHASE4_ACCENTS env var (comma list) or edit DEFAULT_ACCENTS.

Encoding: keep all print()/file text ASCII; write files with encoding="utf-8".
"""
import os
import gc
import json
import random
import warnings
warnings.filterwarnings("ignore")
from collections import Counter, defaultdict

import numpy as np
import torch
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
import phase4_data as D
from run_phase1 import bootstrap_ci, mannwhitney_per_layer, _sig_markers  # read-only reuse

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

SEED = 42
G1_UTTS = 60      # utts/speaker for the WER sweep
G2_UTTS = 30      # utts/speaker for frame-level phoneme probing (memory-bound)

DEFAULT_ACCENTS = ["Spanish", "Mandarin"]   # pilot; set PHASE4_ACCENTS=all for the 6

# one stable color per accent + native
COLORS = {
    "native": "#1f77b4", "Spanish": "#d62728", "Mandarin": "#2ca02c",
    "Arabic": "#9467bd", "Hindi": "#ff7f0e", "Korean": "#8c564b",
    "Vietnamese": "#e377c2",
}


def _json_default(o):
    """numpy -> json (MWU p-arrays etc. are np types)."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError("not JSON serializable: {0}".format(type(o)))


def chosen_accents():
    """Accents from CLI arg (sys.argv[1]) or PHASE4_ACCENTS env, else the pilot.
    CLI is used because inline env vars do not propagate WSL -> Windows python."""
    import sys
    spec = ""
    if len(sys.argv) > 1 and sys.argv[1].strip():
        spec = sys.argv[1].strip()
    else:
        spec = os.environ.get("PHASE4_ACCENTS", "").strip()
    if not spec:
        return list(DEFAULT_ACCENTS)
    if spec.lower() == "all":
        return list(D.L2_SPEAKERS.keys())
    return [a.strip() for a in spec.split(",") if a.strip()]


# ------------------------------------------------------------- sampling -----
def shared_utt_ids(accents, n, seed=SEED):
    """Intersection of utterance ids available across all CMU natives AND every
    speaker of the chosen accents, seed-shuffled, first n kept. Keeps the WER /
    probe comparison on the *same prompts* across groups."""
    sets = [set(D.cmu_list_utterances(s)) for s in D.CMU_SPEAKERS]
    for acc in accents:
        for spk in D.L2_SPEAKERS[acc]:
            sets.append(set(D.l2_list_utterances(spk, "wav")) &
                        set(D.l2_list_utterances(spk, "textgrid")))
    common = sorted(set.intersection(*sets))
    rng = random.Random(seed)
    rng.shuffle(common)
    return common[:n]


def build_native(utt_ids):
    out = []
    for spk in D.CMU_SPEAKERS:
        prompts = D.load_cmu_prompts(spk)
        for uid in utt_ids:
            try:
                out.append(D.load_cmuarctic_utterance(spk, uid, prompts))
            except Exception as e:
                print("  skip native", spk, uid, repr(e)[:60])
    return out


def build_accent(accent, utt_ids):
    out = []
    for spk in D.L2_SPEAKERS[accent]:
        avail = set(D.l2_list_utterances(spk, "textgrid"))
        for uid in utt_ids:
            if uid not in avail:
                continue
            try:
                out.append(D.load_l2arctic_from_zip(spk, uid, accent))
            except Exception as e:
                print("  skip", accent, spk, uid, repr(e)[:60])
    return out


# ------------------------------------------------------- G1: WER by layer ----
def _per_layer_wer(model, processor, examples, num_layers):
    """Returns (n_examples, num_layers) WER matrix + parallel speaker list."""
    wers, spk = [], []
    for i, ex in enumerate(examples):
        iv = processor(ex["audio"]["array"], sampling_rate=16000,
                       return_tensors="pt", padding="longest").input_values
        with torch.no_grad():
            hs = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states
        ref = ex["text"]
        row = []
        for L in range(num_layers):
            hyp = S.CTC_lens_transcription(hs[L], model)[0].lower().strip()
            row.append(jiwer.wer(ref, hyp) if hyp else 1.0)
        wers.append(row); spk.append(ex["speaker"])
        if (i + 1) % 40 == 0:
            print("    G1 {0}/{1}".format(i + 1, len(examples)))
    return np.array(wers), spk


def _by_speaker(mat, spk):
    """Collapse a (n_utt, n_layer) matrix to (n_speaker, n_layer) speaker means."""
    rows, names = [], []
    for s in sorted(set(spk)):
        idx = [i for i, x in enumerate(spk) if x == s]
        rows.append(mat[idx].mean(0)); names.append(s)
    return np.array(rows), names


def g1_wer_by_layer(model, processor, accents, num_layers):
    print("\n=== G1: CTC-lens WER by layer (native vs accents) ===")
    uids = shared_utt_ids(accents, G1_UTTS)
    print("  shared prompts: {0}; native speakers {1}".format(len(uids), D.CMU_SPEAKERS))

    nat_mat, nat_spk = _per_layer_wer(model, processor, build_native(uids), num_layers)
    nat_by, _ = _by_speaker(nat_mat, nat_spk)
    nm, nlo, nhi = bootstrap_ci(nat_by)

    results = {"native": {"by_speaker": nat_by.tolist(), "mean": nm.tolist()}}
    layers = np.arange(num_layers)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(layers, nm, "-o", color=COLORS["native"], ms=4, label="native (CMU)")
    ax.fill_between(layers, nlo, nhi, color=COLORS["native"], alpha=0.15)

    L = num_layers - 1
    for acc in accents:
        am, aspk = _per_layer_wer(model, processor, build_accent(acc, uids), num_layers)
        a_by, _ = _by_speaker(am, aspk)
        m, lo, hi = bootstrap_ci(a_by)
        p = mannwhitney_per_layer(nat_by, a_by)            # accent > native
        first_sig = next((l for l, pv in enumerate(p) if pv < 0.05), None)
        col = COLORS.get(acc, "#555555")
        ax.plot(layers, m, "-o", color=col, ms=4, label="{0} (n={1})".format(acc, len(a_by)))
        ax.fill_between(layers, lo, hi, color=col, alpha=0.12)
        results[acc] = {"by_speaker": a_by.tolist(), "mean": m.tolist(),
                        "p": p, "first_sig_layer": first_sig,
                        "layer12_gap": float(m[L] - nm[L])}
        print("  {0:11s} layer12 WER={1:.3f} (native {2:.3f}, gap {3:+.3f}) first-sig={4}".format(
            acc, m[L], nm[L], m[L] - nm[L], first_sig))

    ax.set_xlabel("layer"); ax.set_ylabel("CTC-lens WER"); ax.set_xticks(layers)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("G1 - WER by layer: native vs L1 accents (bands = bootstrap 95% CI)")
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase4_wer_by_layer.png"), dpi=140)
    plt.close(fig)
    return results


# --------------------------------------------- G2: phoneme-probe gap --------
def _frames(model, processor, examples, num_layers):
    return S.extract_hidden_states(model, processor, examples, num_layers)


def _cat_probe_curve(ps_train, ps_test, num_layers):
    """Mean-over-category logistic-probe accuracy per layer (train ps_train, eval
    ps_test). Mirrors run_phase1 H2 (OneVsRest liblinear, balanced classes)."""
    out = np.full(num_layers, np.nan)
    for L in range(num_layers):
        accs = []
        for cat, phones in S.PHONEME_DICT.items():
            trX, trY = S.balance_classes(*S.phoneme_data_loader(ps_train, L, target_phonemes=phones))
            teX, teY = S.balance_classes(*S.phoneme_data_loader(ps_test, L, target_phonemes=phones))
            if len(set(trY)) < 2 or len(teX) == 0:
                continue
            probe = OneVsRestClassifier(
                LogisticRegression(solver="liblinear", penalty="l2", max_iter=10))
            probe.fit(trX, trY)
            accs.append(accuracy_score(teY, probe.predict(teX)))
        if accs:
            out[L] = float(np.mean(accs))
    return out


def _sort_subset(fs, examples, idxs, num_layers):
    sub_fs = {L: {j: fs[L][i] for j, i in enumerate(idxs)} for L in range(num_layers)}
    return S.sort_states_per_phoneme([examples[i] for i in idxs], sub_fs, num_layers)


def g2_phoneme_gap(model, processor, accents, num_layers):
    print("\n=== G2: phoneme-probe gap by layer (train native, test native vs accent) ===")
    uids = shared_utt_ids(accents, G2_UTTS)
    nat_ex = build_native(uids)
    print("  native frames: {0} utts".format(len(nat_ex)))
    nat_fs = _frames(model, processor, nat_ex, num_layers)
    nat_idx_by_spk = defaultdict(list)
    for i, ex in enumerate(nat_ex):
        nat_idx_by_spk[ex["speaker"]].append(i)
    nat_spk = sorted(nat_idx_by_spk)

    # native self-curve + held-out: leave-one-native-speaker-out, averaged
    self_curves, native_heldout = [], []
    accent_curves = {a: [] for a in accents}

    # pre-extract accent frames (one accent at a time to bound memory)
    accent_ps = {}
    for acc in accents:
        ex = build_accent(acc, uids)
        fs = _frames(model, processor, ex, num_layers)
        accent_ps[acc] = _sort_subset(fs, ex, range(len(ex)), num_layers)
        del fs, ex; gc.collect()

    for held in nat_spk:
        tr_idx = [i for s in nat_spk if s != held for i in nat_idx_by_spk[s]]
        te_idx = list(nat_idx_by_spk[held])
        ps_tr = _sort_subset(nat_fs, nat_ex, tr_idx, num_layers)
        ps_te = _sort_subset(nat_fs, nat_ex, te_idx, num_layers)
        native_heldout.append(_cat_probe_curve(ps_tr, ps_te, num_layers))
        for acc in accents:
            accent_curves[acc].append(_cat_probe_curve(ps_tr, accent_ps[acc], num_layers))
        print("  held-out native {0}: done".format(held))

    nat_curve = np.nanmean(native_heldout, axis=0)
    layers = np.arange(num_layers)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(layers, nat_curve, "-o", color=COLORS["native"], ms=4, label="native (held-out)")
    results = {"native_heldout": nat_curve.tolist()}
    for acc in accents:
        ac = np.nanmean(accent_curves[acc], axis=0)
        gap = nat_curve - ac
        col = COLORS.get(acc, "#555555")
        axes[0].plot(layers, ac, "-o", color=col, ms=4, label=acc)
        axes[1].plot(layers, gap, "-o", color=col, ms=4, label=acc)
        results[acc] = {"accuracy": ac.tolist(), "gap": gap.tolist(),
                        "gap_layer12": float(gap[-1]), "gap_layer0": float(gap[0])}
        print("  {0:11s} probe acc layer12={1:.3f} gap(nat-acc) L0={2:+.3f} -> L12={3:+.3f}".format(
            acc, ac[-1], gap[0], gap[-1]))
    axes[0].set_title("G2 - phoneme decodability by layer"); axes[0].set_ylabel("probe accuracy")
    axes[1].set_title("G2 - native->accent gap by layer"); axes[1].set_ylabel("accuracy gap (nat - acc)")
    for ax in axes:
        ax.set_xlabel("layer"); ax.set_xticks(layers); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase4_phoneme_gap.png"), dpi=140)
    plt.close(fig)
    del nat_fs, accent_ps; gc.collect()
    return results


# ------------------------------------------ G3: gold phone-error signatures --
def g3_phone_errors(accents):
    print("\n=== G3: GOLD phone-error signatures (L2-ARCTIC annotation/) ===")
    results = {}
    fig, axes = plt.subplots(1, len(accents), figsize=(4.6 * len(accents), 4.2), squeeze=False)
    for ax, acc in zip(axes[0], accents):
        tag = Counter(); canon = Counter(); subs = Counter(); n_utt = 0
        for spk in D.L2_SPEAKERS[acc]:
            for uid in D.l2_list_utterances(spk, "annotation"):
                n_utt += 1
                for t in D.parse_l2arctic_annotation(spk, uid):
                    tag[t["tag"]] += 1
                    canon[t["canonical"]] += 1
                    if t["tag"] == "s":
                        subs["{0}->{1}".format(t["canonical"], t["perceived"])] += 1
        total = sum(tag.values())
        top_canon = canon.most_common(10)
        top_subs = subs.most_common(8)
        results[acc] = {
            "n_utts": n_utt, "n_errors": total,
            "tag_counts": dict(tag),
            "errors_per_utt": round(total / max(n_utt, 1), 2),
            "top_error_phones": top_canon,
            "top_substitutions": top_subs,
        }
        print("  {0:11s} utts={1} errors={2} ({3} err/utt) tags={4}".format(
            acc, n_utt, total, results[acc]["errors_per_utt"], dict(tag)))
        print("    top phones:", ", ".join("{0}:{1}".format(p, c) for p, c in top_canon[:6]))
        print("    top subs  :", ", ".join("{0}({1})".format(s, c) for s, c in top_subs[:6]))
        labels = [p for p, _ in top_canon][::-1]
        vals = [c for _, c in top_canon][::-1]
        ax.barh(labels, vals, color=COLORS.get(acc, "#555555"))
        ax.set_title("{0}\n({1} errors, {2}/utt)".format(acc, total, results[acc]["errors_per_utt"]))
        ax.set_xlabel("gold error count")
    fig.suptitle("G3 - gold phone-error signatures by L1 accent (L2-ARCTIC annotation)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase4_phone_errors.png"), dpi=140)
    plt.close(fig)
    return results


# ----------------------------------------------------------------- main -----
def main():
    S.set_seed(SEED)
    accents = chosen_accents()
    print("PHASE 4 - accents:", accents)
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    S.model_processor = processor
    num_layers = model.config.num_hidden_layers + 1
    print("DEVICE:", S.DEVICE, "num_layers:", num_layers)

    out = {"accents": accents, "g1_utts": G1_UTTS, "g2_utts": G2_UTTS}
    out["G1_wer_by_layer"] = g1_wer_by_layer(model, processor, accents, num_layers)
    out["G2_phoneme_gap"] = g2_phoneme_gap(model, processor, accents, num_layers)
    out["G3_phone_errors"] = g3_phone_errors(accents)

    with open(os.path.join(ASSETS, "phase4_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_json_default)
    _write_summary(out)
    print("\nPhase 4 done. Wrote assets/phase4_*.png + phase4_results.json + phase4_summary.md")


def _write_summary(out):
    lines = ["# Phase 4 - cross-accent generalization (summary)", ""]
    lines.append("Accents: " + ", ".join(out["accents"]))
    lines.append("")
    lines.append("## G1 - WER by layer (layer-12, native baseline)")
    nat = out["G1_wer_by_layer"]["native"]["mean"][-1]
    lines.append("- native (CMU) layer-12 WER: {0:.3f}".format(nat))
    for acc in out["accents"]:
        g = out["G1_wer_by_layer"][acc]
        lines.append("- {0}: layer-12 WER {1:.3f} (gap {2:+.3f}), first-sig layer {3}".format(
            acc, g["mean"][-1], g["layer12_gap"], g["first_sig_layer"]))
    lines.append("")
    lines.append("## G2 - phoneme-probe native->accent gap")
    for acc in out["accents"]:
        g = out["G2_phoneme_gap"][acc]
        lines.append("- {0}: gap L0 {1:+.3f} -> L12 {2:+.3f}".format(
            acc, g["gap_layer0"], g["gap_layer12"]))
    lines.append("")
    lines.append("## G3 - gold phone-error signatures")
    for acc in out["accents"]:
        g = out["G3_phone_errors"][acc]
        top = ", ".join("{0}({1})".format(s, c) for s, c in g["top_substitutions"][:5])
        lines.append("- {0}: {1} errors / {2} utts ({3}/utt); top subs {4}".format(
            acc, g["n_errors"], g["n_utts"], g["errors_per_utt"], top))
    with open(os.path.join(ASSETS, "phase4_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
