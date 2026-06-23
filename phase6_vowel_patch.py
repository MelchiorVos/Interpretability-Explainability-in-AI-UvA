"""
phase6_vowel_patch.py — Phase 6: vowel-selective patch, acoustic site vs late carrier (NEW FILE).

Question: if we surgically patch ONLY the vowel spans, taking a native donor's activations and
inserting them into a non-native recipient's forward pass, does that repair the recipient's downstream
*orthographic* output (WER)? And does the repairable accent signal at the late-MLP carrier (Phase 5)
come from vowels or consonants?

Two patch SITES x two phone CLASSES:
  * ACOUSTIC site = whole-residual at the EARLY encoder layers (0-2), where Phase 1 located acoustic
    detail — this is the literal "acoustic representation of the vowel".
  * CARRIER site  = the feed_forward (MLP) component, the causal accent carrier from Phase 5 (where the
    surgical component patch actually restores WER; whole-residual is too blunt and only hurts).
  * classes: VOWELS vs CONSONANTS (specificity control).

Hypothesis (Phases 1/4): the vowel content is preserved acoustically (Spanish ih->iy is a *late*
orthographic confusion), so the ACOUSTIC vowel patch should NOT repair; any repair lives at the late MLP.

Strictly additive: imports Phases 1-5 read-only; reuses `phase5_crossaccent_causal` (phone spans, prompt
sampling, donor/recipient prep) and `phase2_causal` (patch_hook, forward_wer). The one new piece is
class-filtered span pairing (align on full phone sequence, then keep vowel/consonant pairs).

Run: python phase6_vowel_patch.py Spanish    # pilot
     python phase6_vowel_patch.py all        # all 6 accents
ASCII prints only; files opened encoding="utf-8".
"""
import os
import gc
import sys
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
import phase4_data as D
import phase2_causal as P2
import phase5_crossaccent_causal as P5
from run_phase1 import bootstrap_ci

ASSETS = P5.ASSETS
SEED = P5.SEED

# Full ARPABET vowel inventory (after S._norm_phone: lowercased, stress stripped),
# including the reduced vowels CMU's Festival phoneset uses (ax/axr/ix).
VOWELS = {"aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey",
          "ih", "iy", "ow", "oy", "uh", "uw", "ax", "axr", "ix"}
EARLY = [0, 1, 2]      # encoder layers = the "acoustic" site (Phase 1: acoustic dominates early)
LATE = [7, 8, 9]       # around the Phase-5 late-MLP carrier


def chosen_accents():
    spec = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else "Spanish"
    if spec.lower() == "all":
        return list(D.L2_SPEAKERS.keys())
    return [a.strip() for a in spec.split(",") if a.strip()]


def aligned_pairs_by_class(donor_spans, recip_spans, dT, rT, keep):
    """Like phase2_causal.align_spans but KEEPS the phone label and filters by predicate `keep(phone)`.
    Alignment is on the FULL phone sequence (index-for-index, matching labels) so vowels stay correctly
    paired across the occasional consonant insert/delete; THEN keep only the wanted class."""
    pairs = []
    for (dl, d0, d1), (rl, r0, r1) in zip(donor_spans, recip_spans):
        if dl != rl or not keep(dl):
            continue
        d0, d1 = max(0, d0), min(dT, d1)
        r0, r1 = max(0, r0), min(rT, r1)
        if d1 > d0 and r1 > r0:
            pairs.append(((d0, d1), (r0, r1)))
    return pairs


def _is_vowel(ph):
    return ph in VOWELS


def _is_cons(ph):
    return ph not in VOWELS   # phone_frame_spans already drops silence/skip


def run_accent(model, processor, accent, num_enc):
    donor_spk = D.CMU_SPEAKERS[:P5.N_DONORS]
    recip_spk = D.L2_SPEAKERS[accent][:P5.N_RECIP]
    prompts = P5.shared_prompts(accent, donor_spk, recip_spk, P5.K_PROMPTS)
    print("\n=== {0}: donors {1} | recipients {2} | {3} shared prompts ===".format(
        accent, donor_spk, recip_spk, len(prompts)))
    cmu_prompts = {s: D.load_cmu_prompts(s) for s in donor_spk}

    # 4 traces: residual/mlp x vowel/cons
    rows = {("res", "vow"): [], ("res", "con"): [], ("mlp", "vow"): [], ("mlp", "con"): []}
    vcounts, ctrls = [], []

    for p in prompts:
        donors = []
        for s in donor_spk:
            try:
                donors.append(P5.prep_donor(model, processor,
                                            D.load_cmuarctic_utterance(s, p, cmu_prompts[s]), num_enc))
            except Exception as ee:
                print("  skip donor", s, p, repr(ee)[:50])
        recips = []
        for s in recip_spk:
            if p not in set(D.l2_list_utterances(s, "textgrid")):
                continue
            try:
                recips.append(P5.prep_recipient(model, processor, D.load_l2arctic_from_zip(s, p, accent)))
            except Exception as ee:
                print("  skip recip", s, p, repr(ee)[:50])
        if not donors or not recips:
            del donors, recips; gc.collect(); continue

        ctrls.append(P5.self_patch_control(model, processor, donors[0])[2])

        for r in recips:
            vcounts.append(len(aligned_pairs_by_class(donors[0]["spans"], r["spans"],
                                                      donors[0]["T"], r["T"], _is_vowel)))
            trace = {k: np.full(num_enc, np.nan) for k in rows}
            for i in range(num_enc):
                layer = model.wav2vec2.encoder.layers[i]
                acc_w = {("res", "vow"): [], ("res", "con"): [], ("mlp", "vow"): [], ("mlp", "con"): []}
                for d in donors:
                    vp = aligned_pairs_by_class(d["spans"], r["spans"], d["T"], r["T"], _is_vowel)
                    cp = aligned_pairs_by_class(d["spans"], r["spans"], d["T"], r["T"], _is_cons)
                    for cls, pairs in (("vow", vp), ("con", cp)):
                        if not pairs:
                            continue
                        # residual site: patch whole layer output
                        spec = [(layer, P2.patch_hook(d["res"][i + 1], pairs))]
                        acc_w[("res", cls)].append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
                        # carrier site: patch only the feed_forward (MLP) component
                        spec = [(layer.feed_forward, P2.patch_hook(d["comp"][("mlp", i)], pairs))]
                        acc_w[("mlp", cls)].append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
                for k in rows:
                    if acc_w[k]:
                        trace[k][i] = r["base"] - np.mean(acc_w[k])
            for k in rows:
                rows[k].append(trace[k])
        del donors, recips; gc.collect()

    means = {k: bootstrap_ci(np.array(v))[0] for k, v in rows.items()}
    out = {
        "donors": donor_spk, "recipients": recip_spk,
        "n_recip_utts": int(len(rows[("res", "vow")])),
        "self_patch_ctrl": float(np.mean(ctrls)) if ctrls else None,
        "vowel_pairs_mean": float(np.mean(vcounts)) if vcounts else None,
        "trace_res_vowel": means[("res", "vow")], "trace_res_cons": means[("res", "con")],
        "trace_mlp_vowel": means[("mlp", "vow")], "trace_mlp_cons": means[("mlp", "con")],
        # headline numbers: acoustic site (early residual) vs carrier site (late MLP)
        "acoustic_vowel": float(np.nanmean(means[("res", "vow")][EARLY])),
        "acoustic_cons": float(np.nanmean(means[("res", "con")][EARLY])),
        "carrier_vowel": float(np.nanmean(means[("mlp", "vow")][LATE])),
        "carrier_cons": float(np.nanmean(means[("mlp", "con")][LATE])),
    }
    print("  self-patch |dWER|={0:.4f} | vowel pairs/utt~{1:.1f}".format(
        out["self_patch_ctrl"], out["vowel_pairs_mean"]))
    print("  ACOUSTIC (early residual): vowel {0:+.3f}  cons {1:+.3f}".format(
        out["acoustic_vowel"], out["acoustic_cons"]))
    print("  CARRIER  (late MLP):       vowel {0:+.3f}  cons {1:+.3f}".format(
        out["carrier_vowel"], out["carrier_cons"]))
    return out


# ----------------------------------------------------------------- plots ----
def _small_multiples(results, accents, num_enc, key_v, key_c, fname, title):
    enc = np.arange(1, num_enc + 1)
    n = len(accents); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for k, acc in enumerate(accents):
        ax = axes[k // ncol][k % ncol]; ax.set_visible(True)
        r = results[acc]; col = P5.COLORS.get(acc, "#555555")
        ax.plot(enc, np.asarray(r[key_v]), "-o", color=col, ms=3, label="vowels")
        ax.plot(enc, np.asarray(r[key_c]), "--s", color="#888888", ms=3, label="consonants")
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvspan(1, 3, color="#4daf4a", alpha=0.10)
        ax.axvspan(8, 10, color="#984ea3", alpha=0.10)
        ax.set_title(acc, fontsize=10); ax.set_xticks(enc); ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=7)
        if k % ncol == 0:
            ax.set_ylabel("WER restoration")
        ax.set_xlabel("patched layer (i+1)")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(ASSETS, fname), dpi=140)
    plt.close(fig)


def plot_headline(results, accents):
    x = np.arange(len(accents)); w = 0.25
    fig, ax = plt.subplots(figsize=(1.7 * len(accents) + 3, 4.6))
    av = [results[a]["acoustic_vowel"] for a in accents]
    cv = [results[a]["carrier_vowel"] for a in accents]
    cc = [results[a]["carrier_cons"] for a in accents]
    ax.bar(x - w, av, w, color="#4daf4a", label="vowels @ ACOUSTIC site (early residual L0-2)")
    ax.bar(x, cv, w, color="#984ea3", label="vowels @ CARRIER site (late MLP L7-9)")
    ax.bar(x + w, cc, w, color="#c2a5cf", alpha=0.8, label="consonants @ CARRIER (control)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(accents, rotation=15, ha="right")
    ax.set_ylabel("WER restoration (base - patched)")
    ax.set_title("Phase 6 - does patching the VOWEL's ACOUSTIC representation repair the text?\n"
                 "(acoustic site vs late-MLP carrier; consonant = specificity control)")
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase6_acoustic_vs_late.png"), dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ main ----
def main():
    S.set_seed(SEED)
    accents = chosen_accents()
    print("PHASE 6 - vowel-selective patch (acoustic vs carrier) - accents:", accents)
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    S.model_processor = processor
    num_enc = model.config.num_hidden_layers
    print("DEVICE:", S.DEVICE, "| num_enc:", num_enc,
          "| donors/recip/prompts:", P5.N_DONORS, P5.N_RECIP, P5.K_PROMPTS)

    results = {a: run_accent(model, processor, a, num_enc) for a in accents}
    _small_multiples(results, accents, num_enc, "trace_res_vowel", "trace_res_cons",
                     "phase6_vowel_residual_trace.png",
                     "Phase 6 - WHOLE-RESIDUAL patch (acoustic site): vowels vs consonants by layer")
    _small_multiples(results, accents, num_enc, "trace_mlp_vowel", "trace_mlp_cons",
                     "phase6_mlp_carrier_trace.png",
                     "Phase 6 - MLP-COMPONENT patch (carrier site): vowels vs consonants by layer")
    plot_headline(results, accents)

    out = {"accents": accents, "vowels": sorted(VOWELS), "early_layers": EARLY, "late_layers": LATE,
           "n_donors": P5.N_DONORS, "n_recip": P5.N_RECIP, "k_prompts": P5.K_PROMPTS,
           "results": {a: {k: v for k, v in results[a].items()} for a in accents}}
    with open(os.path.join(ASSETS, "phase6_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=P5._json_default)
    _write_summary(results, accents)
    print("\nPhase 6 done. Wrote assets/phase6_*.png + phase6_results.json + phase6_summary.md")


def _write_summary(results, accents):
    lines = ["# Phase 6 - vowel-selective patch: acoustic site vs late carrier (summary)", "",
             "Patch ONLY vowel (or consonant) spans, native donor -> non-native recipient.",
             "ACOUSTIC site = whole-residual @ early layers 0-2; CARRIER site = MLP component @ layers 7-9.",
             "Metric = WER restoration (base - patched). donors/recip/prompts = {0}/{1}/{2}.".format(
                 P5.N_DONORS, P5.N_RECIP, P5.K_PROMPTS), ""]
    for acc in accents:
        r = results[acc]
        lines.append("## {0}".format(acc))
        lines.append("- self-patch |dWER| = {0:.4f}; vowel pairs/utt ~ {1:.1f}".format(
            r["self_patch_ctrl"], r["vowel_pairs_mean"]))
        lines.append("- ACOUSTIC (early residual): vowel {0:+.3f}  cons {1:+.3f}".format(
            r["acoustic_vowel"], r["acoustic_cons"]))
        lines.append("- CARRIER  (late MLP):       vowel {0:+.3f}  cons {1:+.3f}".format(
            r["carrier_vowel"], r["carrier_cons"]))
        lines.append("")
    with open(os.path.join(ASSETS, "phase6_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
