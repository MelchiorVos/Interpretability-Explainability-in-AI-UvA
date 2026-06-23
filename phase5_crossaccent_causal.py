"""
phase5_crossaccent_causal.py — Phase 5: cross-accent CAUSAL patching (NEW FILE).

Phase 4 showed *correlationally* that the late-layer accent gap replicates across all 6 L1
accents. Phase 2 showed *causally* (Spanish only, SAA Stella set) that the carrier is a late
feed-forward block. Phase 5 closes the loop: apply Phase 2's activation-patching method to the
L2-ARCTIC accents and ask whether the **same causal site is universal or L1-specific**.

No forced aligner (MFA) needed: both corpora already carry phone-level timing for the same ARCTIC
prompt — CMU native via `.lab` and L2-ARCTIC accented via the forced `phones` tier, both already in
`ex["phonemic_detail"]` (samples, `_norm_phone`'d). Same sentence => align by phone with
`phase2_causal.align_spans` (index-for-index by label, skips the rare mismatch).

Strictly additive: only *imports* Phase 1-4 code read-only. Nothing earlier is edited.

Experiments per accent (native donors = CMU, recipients = that L1's L2-ARCTIC speakers, shared prompts):
  C1  self-patch control: patch a native utt's own phone-aligned acts into itself -> ~0 WER change.
  C2  whole-residual denoise trace (accented <- native) per encoder layer (Phase 2 H4b denoise).
  C3  component heatmap (attention vs feed_forward, per layer, denoise) (Phase 2 H4c) -> carrier.

Run: python phase5_crossaccent_causal.py Spanish        # pilot (validate vs Phase 2)
     python phase5_crossaccent_causal.py all            # all 6 accents
ASCII prints only (cp1252); files opened encoding="utf-8".
"""
import os
import gc
import sys
import math
import json
import random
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
from run_phase1 import bootstrap_ci

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

SEED = 42
FRAME_SEC = 0.020
N_DONORS = 3       # native CMU donor speakers per prompt
N_RECIP = 3        # accented recipient speakers per accent
K_PROMPTS = 8      # shared prompts per accent (patching is expensive)

DEFAULT_ACCENTS = ["Spanish"]   # pilot; validates against Phase 2's mlp@L8/L11
COLORS = {
    "native": "#1f77b4", "Spanish": "#d62728", "Mandarin": "#2ca02c",
    "Arabic": "#9467bd", "Hindi": "#ff7f0e", "Korean": "#8c564b",
    "Vietnamese": "#e377c2",
}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError("not JSON serializable: {0}".format(type(o)))


def chosen_accents():
    spec = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else ""
    if not spec:
        return list(DEFAULT_ACCENTS)
    if spec.lower() == "all":
        return list(D.L2_SPEAKERS.keys())
    return [a.strip() for a in spec.split(",") if a.strip()]


# ----------------------------------------------------- phone-span alignment ----
def phone_frame_spans(ex):
    """ex['phonemic_detail'] (start/stop in SAMPLES, already _norm_phone'd) ->
    [(phone, f0, f1)] at 50 fps. Same convention as Phase-1 sort_states_per_phoneme."""
    pd = ex["phonemic_detail"]
    spans = []
    for s, e, ph in zip(pd["start"], pd["stop"], pd["utterance"]):
        f0 = int(math.floor((s / 16000) / FRAME_SEC))
        f1 = int(math.ceil((e / 16000) / FRAME_SEC))
        if f1 > f0:
            spans.append((ph, f0, f1))
    return spans


# ------------------------------------------------------------------ prep ----
def _hidden_T(model, iv):
    with torch.no_grad():
        return model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states[1].shape[1]


def prep_recipient(model, processor, ex):
    iv = P2.input_values(processor, ex["audio"]["array"])
    return {"ex": ex, "iv": iv, "text": ex["text"], "T": _hidden_T(model, iv),
            "base": P2.forward_wer(model, processor, iv, ex["text"]),
            "spans": phone_frame_spans(ex)}


def prep_donor(model, processor, ex, num_enc):
    iv = P2.input_values(processor, ex["audio"]["array"])
    res = P2.whole_residual_acts(model, iv)
    return {"ex": ex, "iv": iv, "res": res, "comp": P2.component_acts(model, iv, num_enc),
            "T": res[1].shape[1], "spans": phone_frame_spans(ex)}


# --------------------------------------------------------- shared prompts ----
def shared_prompts(accent, donor_spk, recip_spk, k, seed=SEED):
    sets = [set(D.cmu_list_utterances(s)) for s in donor_spk]
    for spk in recip_spk:
        sets.append(set(D.l2_list_utterances(spk, "wav")) &
                    set(D.l2_list_utterances(spk, "textgrid")))
    common = sorted(set.intersection(*sets))
    rng = random.Random(seed)
    rng.shuffle(common)
    return common[:k]


# ----------------------------------------------------------- C1: control ----
def self_patch_control(model, processor, donor):
    """Patch a native donor's own phone-aligned acts into itself at a mid layer -> ~baseline."""
    base = P2.forward_wer(model, processor, donor["iv"], donor["ex"]["text"])
    pairs = P2.align_spans(donor["spans"], donor["spans"], donor["T"], donor["T"])
    Lmid = len(model.wav2vec2.encoder.layers) // 2
    spec = [(model.wav2vec2.encoder.layers[Lmid], P2.patch_hook(donor["res"][Lmid + 1], pairs))]
    patched = P2.forward_wer(model, processor, donor["iv"], donor["ex"]["text"], spec)
    return base, patched, abs(base - patched), len(pairs), len(donor["spans"])


# ------------------------------------------------------ per-accent driver ----
def run_accent(model, processor, accent, num_enc):
    donor_spk = D.CMU_SPEAKERS[:N_DONORS]
    recip_spk = D.L2_SPEAKERS[accent][:N_RECIP]
    prompts = shared_prompts(accent, donor_spk, recip_spk, K_PROMPTS)
    print("\n=== {0}: donors {1} | recipients {2} | {3} shared prompts ===".format(
        accent, donor_spk, recip_spk, len(prompts)))

    cmu_prompts = {s: D.load_cmu_prompts(s) for s in donor_spk}
    enc = np.arange(1, num_enc + 1)

    # accumulate restoration per recipient
    res_trace_rows = []                                   # (n_recip_utts, num_enc)
    comp_restore = np.zeros((2, num_enc))                 # attn/mlp x layer, summed
    comp_n = 0
    ctrl_diffs = []
    cov = []                                              # phone-span match coverage

    for p in prompts:
        donors = []
        for s in donor_spk:
            try:
                ex = D.load_cmuarctic_utterance(s, p, cmu_prompts[s])
            except Exception as ee:
                print("  skip donor", s, p, repr(ee)[:50]); continue
            donors.append(prep_donor(model, processor, ex, num_enc))
        recips = []
        for s in recip_spk:
            if p not in set(D.l2_list_utterances(s, "textgrid")):
                continue
            try:
                ex = D.load_l2arctic_from_zip(s, p, accent)
            except Exception as ee:
                print("  skip recip", s, p, repr(ee)[:50]); continue
            recips.append(prep_recipient(model, processor, ex))
        if not donors or not recips:
            for d in donors:
                pass
            del donors, recips; gc.collect(); continue

        # C1 control once per prompt (first donor)
        b, pa, diff, npairs, nspans = self_patch_control(model, processor, donors[0])
        ctrl_diffs.append(diff)

        for r in recips:
            # coverage on first donor
            cov.append(len(P2.align_spans(donors[0]["spans"], r["spans"], donors[0]["T"], r["T"]))
                       / max(len(r["spans"]), 1))
            # C2 residual trace
            row = np.full(num_enc, np.nan)
            for i in range(num_enc):
                wers = []
                for d in donors:
                    pairs = P2.align_spans(d["spans"], r["spans"], d["T"], r["T"])
                    spec = [(model.wav2vec2.encoder.layers[i], P2.patch_hook(d["res"][i + 1], pairs))]
                    wers.append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
                row[i] = r["base"] - np.mean(wers)        # restoration (WER reduction)
            res_trace_rows.append(row)
            # C3 component heatmap
            for ci, ck in enumerate(["attn", "mlp"]):
                for i in range(num_enc):
                    sub = (model.wav2vec2.encoder.layers[i].attention if ck == "attn"
                           else model.wav2vec2.encoder.layers[i].feed_forward)
                    wers = []
                    for d in donors:
                        pairs = P2.align_spans(d["spans"], r["spans"], d["T"], r["T"])
                        spec = [(sub, P2.patch_hook(d["comp"][(ck, i)], pairs))]
                        wers.append(P2.forward_wer(model, processor, r["iv"], r["text"], spec))
                    comp_restore[ci, i] += r["base"] - np.mean(wers)
            comp_n += 1
        del donors, recips; gc.collect()

    res_trace = np.array(res_trace_rows)                  # (n, num_enc) restoration
    comp_restore /= max(comp_n, 1)
    mean_restore, lo, hi = bootstrap_ci(res_trace)
    # flagged carrier (component, layer) by max mean restoration
    fi = int(np.argmax(comp_restore))
    f_ck = ["attn", "mlp"][fi // num_enc]; f_layer = fi % num_enc
    res_peak_layer = int(np.nanargmax(mean_restore)) + 1
    ctrl = float(np.mean(ctrl_diffs)) if ctrl_diffs else float("nan")
    print("  C1 self-patch |dWER| mean = {0:.4f} (should be ~0)".format(ctrl))
    print("  phone-span coverage mean = {0:.2f}".format(float(np.mean(cov)) if cov else float("nan")))
    print("  C2 residual restoration peak @ layer {0} (+{1:.3f})".format(
        res_peak_layer, float(np.nanmax(mean_restore))))
    print("  C3 flagged carrier: {0} @ encoder layer {1} (+{2:.3f})".format(
        f_ck, f_layer, float(comp_restore.max())))

    return {
        "donors": donor_spk, "recipients": recip_spk, "n_prompts": len(prompts),
        "n_recip_utts": int(res_trace.shape[0]),
        "self_patch_ctrl": ctrl, "coverage": float(np.mean(cov)) if cov else None,
        "res_restore_mean": mean_restore, "res_restore_ci": (lo, hi),
        "res_peak_layer": res_peak_layer,
        "comp_restore": comp_restore, "flagged": (f_ck, f_layer),
    }


# ----------------------------------------------------------------- plots ----
def plot_residual_trace(results, accents, num_enc):
    enc = np.arange(1, num_enc + 1)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for acc in accents:
        r = results[acc]
        m = np.asarray(r["res_restore_mean"]); lo, hi = r["res_restore_ci"]
        col = COLORS.get(acc, "#555555")
        ax.plot(enc, m, "-o", color=col, ms=4, label="{0} (peak L{1})".format(acc, r["res_peak_layer"]))
        ax.fill_between(enc, lo, hi, color=col, alpha=0.12)
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("patched encoder layer (hidden state i+1)")
    ax.set_ylabel("WER restoration (accented baseline - patched)")
    ax.set_xticks(enc); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("C2 - whole-residual denoise (patch native into accented), by layer\n"
                 "higher = more causal restoration; bands = bootstrap 95% CI")
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase5_residual_trace.png"), dpi=140)
    plt.close(fig)


def plot_component_grids(results, accents, num_enc):
    n = len(accents)
    fig, axes = plt.subplots(n, 1, figsize=(9.0, 2.2 * n + 1.0), squeeze=False,
                             constrained_layout=True)
    vmax = max(np.abs(np.asarray(results[a]["comp_restore"])).max() for a in accents)
    for ax, acc in zip(axes[:, 0], accents):
        grid = np.asarray(results[acc]["comp_restore"])
        im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["attn", "mlp"])
        ax.set_xticks(np.arange(num_enc)); ax.set_xticklabels(np.arange(1, num_enc + 1))
        f_ck, f_layer = results[acc]["flagged"]
        ax.set_title("{0} - carrier {1} @ L{2}".format(acc, f_ck, f_layer), fontsize=9, pad=4)
        for ci in range(2):
            for i in range(num_enc):
                ax.text(i, ci, "{0:+.2f}".format(grid[ci, i]), ha="center", va="center", fontsize=5)
    axes[-1, 0].set_xlabel("encoder layer (patched component, hidden state i+1)")
    fig.colorbar(im, ax=axes[:, 0].tolist(), label="WER restoration", fraction=0.025, pad=0.01)
    fig.suptitle("C3 - WER restoration from patching ONE component native->accented "
                 "(red = causal accent carrier)", fontsize=11)
    fig.savefig(os.path.join(ASSETS, "phase5_component_heatmap.png"), dpi=140)
    plt.close(fig)


def plot_carrier_summary(results, accents, num_enc):
    """accent x layer MLP-restoration heatmap: is the carrier the same layer everywhere?"""
    enc = np.arange(1, num_enc + 1)
    grid = np.array([np.asarray(results[a]["comp_restore"])[1] for a in accents])  # mlp row
    fig, ax = plt.subplots(figsize=(8.6, 0.6 * len(accents) + 1.8))
    vmax = np.abs(grid).max()
    im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(accents))); ax.set_yticklabels(accents)
    ax.set_xticks(np.arange(num_enc)); ax.set_xticklabels(enc)
    ax.set_xlabel("encoder layer"); ax.set_title(
        "Cross-accent MLP causal carrier (feed-forward restoration by layer)\n"
        "is the late-MLP carrier universal or L1-specific?")
    for yi in range(len(accents)):
        for i in range(num_enc):
            ax.text(i, yi, "{0:+.2f}".format(grid[yi, i]), ha="center", va="center", fontsize=6)
        peak = int(np.argmax(grid[yi]))
        ax.add_patch(plt.Rectangle((peak - 0.5, yi - 0.5), 1, 1, fill=False, edgecolor="black", lw=1.6))
    fig.colorbar(im, ax=ax, label="MLP WER restoration")
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "phase5_carrier_summary.png"), dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ main ----
def main():
    S.set_seed(SEED)
    accents = chosen_accents()
    print("PHASE 5 - cross-accent causal patching - accents:", accents)
    model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h").eval().to(S.DEVICE)
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    S.model_processor = processor
    num_enc = model.config.num_hidden_layers
    print("DEVICE:", S.DEVICE, "| num_enc:", num_enc,
          "| donors/recip/prompts:", N_DONORS, N_RECIP, K_PROMPTS)

    results = {}
    for acc in accents:
        results[acc] = run_accent(model, processor, acc, num_enc)

    plot_residual_trace(results, accents, num_enc)
    plot_component_grids(results, accents, num_enc)
    if len(accents) >= 2:
        plot_carrier_summary(results, accents, num_enc)

    out = {"accents": accents, "n_donors": N_DONORS, "n_recip": N_RECIP, "k_prompts": K_PROMPTS,
           "results": {a: {k: v for k, v in results[a].items() if k != "res_restore_ci"}
                       for a in accents}}
    with open(os.path.join(ASSETS, "phase5_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_json_default)
    _write_summary(results, accents)
    print("\nPhase 5 done. Wrote assets/phase5_*.png + phase5_results.json + phase5_summary.md")


def _write_summary(results, accents):
    lines = ["# Phase 5 - cross-accent causal patching (summary)", "",
             "Native donors = CMU; recipients = L2-ARCTIC; phone-aligned patching (no MFA).",
             "donors/recip/prompts = {0}/{1}/{2}; seed {3}".format(N_DONORS, N_RECIP, K_PROMPTS, SEED), ""]
    for acc in accents:
        r = results[acc]
        f_ck, f_layer = r["flagged"]
        lines.append("## {0}".format(acc))
        lines.append("- C1 self-patch |dWER| = {0:.4f} (control, ~0 = hooks+alignment OK)".format(
            r["self_patch_ctrl"]))
        lines.append("- phone-span coverage = {0}".format(
            "{0:.2f}".format(r["coverage"]) if r["coverage"] is not None else "n/a"))
        lines.append("- C2 residual restoration peak @ encoder layer {0}".format(r["res_peak_layer"]))
        lines.append("- C3 flagged carrier: **{0} @ encoder layer {1}** (restoration +{2:.3f})".format(
            f_ck, f_layer, float(np.asarray(r["comp_restore"]).max())))
        lines.append("")
    with open(os.path.join(ASSETS, "phase5_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
