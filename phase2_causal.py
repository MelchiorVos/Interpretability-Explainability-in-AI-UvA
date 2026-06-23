"""
Phase 2 — correlation -> causation for the Wav2Vec2 accent-robustness study.

Phase 1 showed *correlationally* that the native<->accented WER gap is localized to the
late layers / CTC head. Phase 2 tests whether that locus is *causal*, importing Workshop 2's
causal-mediation toolkit into Wav2Vec2 via raw PyTorch forward hooks (TransformerLens does
not support Wav2Vec2). Four experiments:

  H4a  Accent-direction probe — per layer, can we linearly decode group (native vs accented)
       from frames? The peak layer is a candidate intervention site (leave-one-speaker-out CV).
  H4b  Cross-speaker activation patching, whole-residual — overwrite a layer's output (over
       word-aligned frames) with a donor speaker's activations and re-decode. Two directions:
       denoise (accented <- native, expect WER down) and noise (native <- accented, WER up).
       Caveat (stated honestly): whole-residual patching makes all *downstream* layers donor-
       driven, so this shows where downstream-everything matters, not single-layer isolation.
  H4c  Component-isolating patch heatmap — patch ONLY one component's output
       (attention OR feed_forward) per (layer x component), residual otherwise intact. The
       localizing experiment: which components causally carry the accent effect.
  H4d  Component ablation — zero/mean-ablate the flagged component in both groups; does the
       native<->accented WER gap shrink without wrecking transcription? (early-layer = control.)

All 20 speakers read the SAME 69-word paragraph, so frames are aligned by word boundary
(TextGrid `words` tier) with within-word linear resampling to bridge duration differences.

Outputs: H4a..H4d PNGs + phase2_results.json + phase2_summary.md in ./assets/.
Reuses stella_lib (loader/extraction/CTC lens) and run_phase1 (bootstrap_ci, mannwhitney,
load_all). Phase 1 files are read-only.
"""
import os
import json
import math
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from praatio import textgrid as praat_tg
from sklearn.linear_model import LogisticRegression
from scipy.stats import mannwhitneyu
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

import stella_lib as S
from run_phase1 import bootstrap_ci, load_all, DATA, ASSETS, ENG_C, SPA_C

SEED = 42
FRAME_SEC = 0.020
N_DONORS = 3          # donor speakers per direction in the patching sweep (bounds runtime)
PROBE_FRAMES = 120    # frames subsampled per speaker for the accent probe
os.makedirs(ASSETS, exist_ok=True)


# ======================================================================= align
def word_frame_spans(textgrid_path):
    """Read the `words` tier -> [(label, f_start, f_end)] with f = floor(sec/0.020) (50 fps)."""
    tg = praat_tg.openTextgrid(textgrid_path, includeEmptyIntervals=True)
    words = tg.getTier("words")
    spans = []
    for e in words.entries:
        lab = e.label.strip().lower()
        if not lab or lab in S._SKIP:
            continue
        f0 = int(math.floor(e.start / FRAME_SEC))
        f1 = int(math.ceil(e.end / FRAME_SEC))
        spans.append((lab, f0, f1))
    return spans


def align_spans(donor_spans, recip_spans, donor_T, recip_T):
    """Pair donor and recipient word spans index-for-index (identical 69-word sequence),
    clamped to each utterance's hidden length. Returns [((d0,d1),(r0,r1)), ...] for matching words."""
    pairs = []
    for (dl, d0, d1), (rl, r0, r1) in zip(donor_spans, recip_spans):
        if dl != rl:
            continue  # rare label mismatch -> skip that word
        d0, d1 = max(0, d0), min(donor_T, d1)
        r0, r1 = max(0, r0), min(recip_T, r1)
        if d1 > d0 and r1 > r0:
            pairs.append(((d0, d1), (r0, r1)))
    return pairs


def resample_frames(seg, n):
    """Linear time-interpolation of donor frames seg (1, nd, H) onto n recipient frames."""
    nd = seg.shape[1]
    if nd == n:
        return seg
    x = seg.permute(0, 2, 1)                         # (1, H, nd)
    x = F.interpolate(x, size=n, mode="linear", align_corners=False)
    return x.permute(0, 2, 1)                        # (1, n, H)


# ======================================================================= hooks
def _split_output(o):
    """Return (tensor, rebuild_fn) for a module output that may be a tensor or a tuple."""
    if isinstance(o, tuple):
        return o[0], (lambda t: (t,) + tuple(o[1:]))
    return o, (lambda t: t)


def patch_hook(donor_act, span_pairs):
    """Forward hook that overwrites a module's per-frame output over aligned word spans with
    the donor's (resampled) activations; frames outside any word are left untouched."""
    def hook(module, inp, out):
        t, rebuild = _split_output(out)
        t = t.clone()
        for (d0, d1), (r0, r1) in span_pairs:
            seg = resample_frames(donor_act[:, d0:d1, :].to(t.device), r1 - r0)
            t[:, r0:r1, :] = seg.to(t.dtype)
        return rebuild(t)
    return hook


def ablate_hook(mode):
    """Forward hook that ablates a component's output: 'zero' -> 0, 'mean' -> temporal mean frame."""
    def hook(module, inp, out):
        t, rebuild = _split_output(out)
        if mode == "zero":
            t = torch.zeros_like(t)
        else:  # mean: replace every frame by the utterance-mean frame
            t = t.mean(dim=1, keepdim=True).expand_as(t).clone()
        return rebuild(t)
    return hook


# ===================================================================== decoding
def decode_logits(processor, logits):
    ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(ids)[0].lower().strip()


def forward_wer(model, processor, iv, ref, hook_specs=None):
    """Run a (optionally hooked) forward pass and return WER of the CTC decode vs ref.
    hook_specs: list of (module, hook_fn)."""
    handles = []
    if hook_specs:
        handles = [m.register_forward_hook(h) for m, h in hook_specs]
    try:
        with torch.no_grad():
            logits = model(iv.to(S.DEVICE)).logits
    finally:
        for h in handles:
            h.remove()
    hyp = decode_logits(processor, logits)
    return jiwer.wer(ref, hyp) if hyp else 1.0


def input_values(processor, audio):
    return processor(audio, sampling_rate=16000, return_tensors="pt",
                     padding="longest").input_values


def whole_residual_acts(model, iv):
    """All 13 hidden states (embeddings + 12 layer outputs) for one utterance, on CPU."""
    with torch.no_grad():
        hs = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states
    return [h.detach().cpu() for h in hs]


def component_acts(model, iv, num_enc):
    """Capture each encoder layer's attention- and feed_forward-output for one utterance."""
    store = {("attn", i): None for i in range(num_enc)}
    store.update({("mlp", i): None for i in range(num_enc)})
    handles = []
    for i in range(num_enc):
        layer = model.wav2vec2.encoder.layers[i]
        def mk(key):
            def hook(m, inp, out):
                t, _ = _split_output(out)
                store[key] = t.detach().cpu()
            return hook
        handles.append(layer.attention.register_forward_hook(mk(("attn", i))))
        handles.append(layer.feed_forward.register_forward_hook(mk(("mlp", i))))
    try:
        with torch.no_grad():
            model(iv.to(S.DEVICE))
    finally:
        for h in handles:
            h.remove()
    return store


# ================================================================ H4a: probe
def experiment_accent_probe(model, processor, examples, num_layers):
    """Per-layer logistic probe predicting group (native=0/accented=1) from frames, with
    leave-one-speaker-out CV. The peak layer is a candidate intervention site."""
    print("\n=== H4a: accent-direction probe (group decodability per layer) ===")
    rng = np.random.RandomState(SEED)
    fs = S.extract_hidden_states(model, processor, examples, num_layers)
    y_group = np.array([0 if e["group"] == "eng" else 1 for e in examples])
    n = len(examples)

    # per (layer, speaker): a subsampled (PROBE_FRAMES, H) matrix
    feats = {L: [] for L in range(num_layers)}
    for L in range(num_layers):
        for wi in range(n):
            arr = np.stack([f.numpy() for f in fs[L][wi]])
            idx = rng.choice(len(arr), size=min(PROBE_FRAMES, len(arr)), replace=False)
            feats[L].append(arr[idx])

    acc_per_layer = np.zeros((n, num_layers))   # held-out speaker accuracy
    for L in range(num_layers):
        for test in range(n):
            tr = [i for i in range(n) if i != test]
            Xtr = np.concatenate([feats[L][i] for i in tr])
            ytr = np.concatenate([[y_group[i]] * len(feats[L][i]) for i in tr])
            clf = LogisticRegression(max_iter=200, C=1.0).fit(Xtr, ytr)
            pred = clf.predict(feats[L][test])
            acc_per_layer[test, L] = np.mean(pred == y_group[test])
        print(f"  layer {L:2d}  LOSO group-acc = {acc_per_layer[:, L].mean():.3f}")

    mean, lo, hi = bootstrap_ci(acc_per_layer)
    peak = int(np.argmax(mean))
    layers = np.arange(num_layers)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(layers, mean, "-o", color="#6a3d9a", ms=4, label="LOSO group accuracy")
    ax.fill_between(layers, lo, hi, color="#6a3d9a", alpha=0.15)
    ax.axhline(0.5, ls="--", color="grey", lw=1, label="chance")
    ax.axvline(peak, ls=":", color="black", lw=1, label=f"peak = layer {peak}")
    ax.set_xlabel("layer (hidden state)"); ax.set_ylabel("native-vs-accented accuracy")
    ax.set_title("H4a — accent-direction probe by layer\n(bands = bootstrap 95% CI over speakers)")
    ax.set_ylim(0.4, 1.02); ax.set_xticks(layers); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H4a_accent_probe.png"), dpi=140); plt.close(fig)
    print(f"  peak group-accuracy {mean[peak]:.3f} at layer {peak}")
    return {"acc_mean": mean, "acc_ci": (lo, hi), "acc_speakers": acc_per_layer, "peak_layer": peak}


# ============================================================ H4b/H4c: patching
def _spans_for(speaker):
    return word_frame_spans(os.path.join(DATA, speaker + ".TextGrid"))


def _self_patch_control(model, processor, ex):
    """Patching a speaker's own (word-aligned, resampled) activations into its own forward pass
    must reproduce its baseline WER -> validates hooks + alignment."""
    iv = input_values(processor, ex["audio"]["array"])
    base = forward_wer(model, processor, iv, ex["text"])
    hs = whole_residual_acts(model, iv)
    T = hs[1].shape[1]
    spans = align_spans(_spans_for(ex["speaker"]), _spans_for(ex["speaker"]), T, T)
    # patch the middle encoder layer with its own activations
    Lmid = len(model.wav2vec2.encoder.layers) // 2
    spec = [(model.wav2vec2.encoder.layers[Lmid], patch_hook(hs[Lmid + 1], spans))]
    patched = forward_wer(model, processor, iv, ex["text"], spec)
    print(f"  self-patch control [{ex['speaker']}]: base WER {base:.3f} -> patched {patched:.3f} "
          f"(|diff|={abs(base - patched):.4f})")
    return abs(base - patched)


def experiment_patching(model, processor, eng, spa, num_layers):
    """H4b whole-residual denoise/noise trace + H4c component-isolating heatmap."""
    print("\n=== H4b/H4c: cross-speaker activation patching ===")
    num_enc = len(model.wav2vec2.encoder.layers)
    rng = np.random.RandomState(SEED)

    ctrl = _self_patch_control(model, processor, eng[0])
    ctrl += _self_patch_control(model, processor, spa[0])

    # cache inputs, baselines, hidden-length T, and donor activations
    def prep(ex):
        iv = input_values(processor, ex["audio"]["array"])
        with torch.no_grad():
            T = model(iv.to(S.DEVICE), output_hidden_states=True).hidden_states[1].shape[1]
        return {"ex": ex, "iv": iv, "text": ex["text"],
                "base": forward_wer(model, processor, iv, ex["text"]),
                "T": T, "spans": _spans_for(ex["speaker"])}
    eng_p = [prep(e) for e in eng]
    spa_p = [prep(e) for e in spa]

    eng_donors = eng_p[:N_DONORS]
    spa_donors = spa_p[:N_DONORS]
    for d in eng_donors + spa_donors:
        d["res"] = whole_residual_acts(model, d["iv"])           # 13 tensors
        d["comp"] = component_acts(model, d["iv"], num_enc)      # attn/mlp per layer
        d["T"] = d["res"][1].shape[1]
    print(f"  donors: {[d['ex']['speaker'] for d in eng_donors]} (native) / "
          f"{[d['ex']['speaker'] for d in spa_donors]} (accented)")

    # ---- H4b: whole-residual trace over encoder layers (patch layers[i] = hidden state i+1) ----
    def residual_trace(recips, donors):
        # returns (n_recip, num_enc) mean-over-donors patched WER
        out = np.full((len(recips), num_enc), np.nan)
        for ri, r in enumerate(recips):
            for i in range(num_enc):
                wers = []
                for d in donors:
                    spans = align_spans(d["spans"], r["spans"], d["T"], r["T"])
                    spec = [(model.wav2vec2.encoder.layers[i], patch_hook(d["res"][i + 1], spans))]
                    wers.append(forward_wer(model, processor, r["iv"], r["text"], spec))
                out[ri, i] = np.mean(wers)
        return out

    print("  H4b denoise (accented <- native) ...")
    denoise = residual_trace(spa_p, eng_donors)
    print("  H4b noise   (native <- accented) ...")
    noise = residual_trace(eng_p, spa_donors)

    base_spa = np.array([r["base"] for r in spa_p])
    base_eng = np.array([r["base"] for r in eng_p])
    dn_m, dn_lo, dn_hi = bootstrap_ci(denoise)
    no_m, no_lo, no_hi = bootstrap_ci(noise)

    enc = np.arange(1, num_enc + 1)   # hidden-state index patched at layers[i] is i+1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].axhline(base_spa.mean(), color=SPA_C, ls="--", lw=1, label="accented baseline")
    axes[0].axhline(base_eng.mean(), color=ENG_C, ls="--", lw=1, label="native baseline")
    axes[0].plot(enc, dn_m, "-o", color="#2ca02c", ms=4, label="accented patched <- native")
    axes[0].fill_between(enc, dn_lo, dn_hi, color="#2ca02c", alpha=0.15)
    axes[0].set_title("H4b denoise: patch native into accented"); axes[0].set_ylabel("WER")
    axes[1].axhline(base_eng.mean(), color=ENG_C, ls="--", lw=1, label="native baseline")
    axes[1].axhline(base_spa.mean(), color=SPA_C, ls="--", lw=1, label="accented baseline")
    axes[1].plot(enc, no_m, "-o", color="#ff7f0e", ms=4, label="native patched <- accented")
    axes[1].fill_between(enc, no_lo, no_hi, color="#ff7f0e", alpha=0.15)
    axes[1].set_title("H4b noise: patch accented into native")
    for ax in axes:
        ax.set_xlabel("patched layer (hidden state i+1)"); ax.set_xticks(enc)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("H4b — whole-residual activation patching (word-aligned; bands = bootstrap 95% CI)",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H4b_patching_trace.png"), dpi=140); plt.close(fig)

    # ---- H4c: component-isolating heatmap (denoise direction: accented <- native) ----
    print("  H4c component heatmap (attn & mlp, denoise) ...")
    comp_keys = ["attn", "mlp"]
    # restoration = baseline_accented_WER - patched_WER (higher = more causal accent carrier)
    restore = np.zeros((len(comp_keys), num_enc))
    patched_grid = {}
    for ci, ck in enumerate(comp_keys):
        for i in range(num_enc):
            sub = model.wav2vec2.encoder.layers[i].attention if ck == "attn" \
                else model.wav2vec2.encoder.layers[i].feed_forward
            wers = []
            for r in spa_p:
                for d in eng_donors:
                    spans = align_spans(d["spans"], r["spans"], d["T"], r["T"])
                    spec = [(sub, patch_hook(d["comp"][(ck, i)], spans))]
                    wers.append(forward_wer(model, processor, r["iv"], r["text"], spec))
            patched_grid[(ck, i)] = float(np.mean(wers))
            restore[ci, i] = base_spa.mean() - np.mean(wers)

    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    im = ax.imshow(restore, aspect="auto", cmap="RdBu_r",
                   vmin=-np.abs(restore).max(), vmax=np.abs(restore).max())
    ax.set_yticks([0, 1]); ax.set_yticklabels(["attention", "feed-forward"])
    ax.set_xticks(np.arange(num_enc)); ax.set_xticklabels(np.arange(1, num_enc + 1))
    ax.set_xlabel("encoder layer (patched component, hidden state i+1)")
    ax.set_title("H4c — WER restoration from patching ONE component native->accented\n"
                 "(red = patching this component reduces accented WER = causal accent carrier)")
    for ci in range(len(comp_keys)):
        for i in range(num_enc):
            ax.text(i, ci, f"{restore[ci, i]:+.02f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="WER reduction"); fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "H4c_component_patch_heatmap.png"), dpi=140); plt.close(fig)

    # flag the most causal (component, layer)
    fi = int(np.argmax(restore))
    f_ck = comp_keys[fi // num_enc]; f_layer = fi % num_enc
    print(f"  flagged component: {f_ck} @ encoder layer {f_layer} (restoration {restore.max():+.3f})")

    return {"denoise": denoise, "noise": noise, "base_spa": base_spa, "base_eng": base_eng,
            "denoise_mean": dn_m, "noise_mean": no_m, "restore": restore, "comp_keys": comp_keys,
            "flagged": (f_ck, f_layer), "self_patch_ctrl": ctrl,
            "donors": {"eng": [d["ex"]["speaker"] for d in eng_donors],
                       "spa": [d["ex"]["speaker"] for d in spa_donors]},
            "eng_p": eng_p, "spa_p": spa_p}


# =============================================================== H4d: ablation
def _component(model, ck, layer):
    L = model.wav2vec2.encoder.layers[layer]
    return L.attention if ck == "attn" else L.feed_forward


def _group_wers(model, processor, prepped, ck, layer, mode):
    spec = [(_component(model, ck, layer), ablate_hook(mode))] if mode else None
    return np.array([forward_wer(model, processor, p["iv"], p["text"], spec) for p in prepped])


def experiment_ablation(model, processor, eng_p, spa_p, flagged, num_enc):
    """Zero/mean-ablate the flagged component (and an early-layer control) in BOTH groups;
    does the native<->accented WER gap shrink without destroying transcription?"""
    print("\n=== H4d: component ablation ===")
    f_ck, f_layer = flagged
    ctrl_layer = 1                       # early-layer specificity control (same component type)
    conds = [("baseline", None, None),
             (f"zero {f_ck} L{f_layer}", f_layer, "zero"),
             (f"mean {f_ck} L{f_layer}", f_layer, "mean"),
             (f"zero {f_ck} L{ctrl_layer} (ctrl)", ctrl_layer, "zero")]
    rows = []
    for name, layer, mode in conds:
        if layer is None:
            we, ws = np.array([p["base"] for p in eng_p]), np.array([p["base"] for p in spa_p])
        else:
            we = _group_wers(model, processor, eng_p, f_ck, layer, mode)
            ws = _group_wers(model, processor, spa_p, f_ck, layer, mode)
        gap = ws.mean() - we.mean()
        p_gap = mannwhitneyu(ws, we, alternative="greater").pvalue
        rows.append({"cond": name, "eng_wer": float(we.mean()), "spa_wer": float(ws.mean()),
                     "gap": float(gap), "overall": float(np.concatenate([we, ws]).mean()),
                     "p_gap": float(p_gap)})
        print(f"  {name:24s} native={we.mean():.3f} accented={ws.mean():.3f} "
              f"gap={gap:.3f} (p={p_gap:.2g}) overall={np.concatenate([we, ws]).mean():.3f}")

    names = [r["cond"] for r in rows]
    x = np.arange(len(rows)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(x - w / 2, [r["eng_wer"] for r in rows], w, color=ENG_C, label="native WER")
    ax.bar(x + w / 2, [r["spa_wer"] for r in rows], w, color=SPA_C, label="accented WER")
    for xi, r in zip(x, rows):
        ax.annotate(f"gap {r['gap']:.2f}", (xi, max(r["eng_wer"], r["spa_wer"]) + 0.01),
                    ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("WER"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("H4d — component ablation: does ablating the flagged accent carrier shrink the gap?")
    fig.tight_layout(); fig.savefig(os.path.join(ASSETS, "H4d_ablation_gap.png"), dpi=140); plt.close(fig)
    return {"conditions": rows, "flagged": flagged, "ctrl_layer": ctrl_layer}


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
    num_layers = model.config.num_hidden_layers + 1   # 13 hidden states
    num_enc = model.config.num_hidden_layers          # 12 encoder layers

    a = experiment_accent_probe(model, processor, examples, num_layers)
    p = experiment_patching(model, processor, eng, spa, num_layers)
    d = experiment_ablation(model, processor, p["eng_p"], p["spa_p"], p["flagged"], num_enc)

    # ---- persist ----
    out = {
        "h4a_accent_probe": {"acc_mean": a["acc_mean"].tolist(), "peak_layer": int(a["peak_layer"])},
        "h4b_patching": {
            "denoise_mean": p["denoise_mean"].tolist(), "noise_mean": p["noise_mean"].tolist(),
            "base_native": float(p["base_eng"].mean()), "base_accented": float(p["base_spa"].mean()),
            "self_patch_ctrl_abs_diff": float(p["self_patch_ctrl"]), "donors": p["donors"]},
        "h4c_components": {"comp_keys": p["comp_keys"], "restore": p["restore"].tolist(),
                           "flagged_component": p["flagged"][0], "flagged_layer": int(p["flagged"][1])},
        "h4d_ablation": d["conditions"],
    }
    with open(os.path.join(ASSETS, "phase2_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    f_ck, f_layer = p["flagged"]
    base = next(r for r in d["conditions"] if r["cond"] == "baseline")
    best_abl = min((r for r in d["conditions"] if r["cond"] != "baseline"), key=lambda r: r["gap"])
    with open(os.path.join(ASSETS, "phase2_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Phase 2 results — causal accent localization in Wav2Vec2\n\n")
        f.write(f"n = {len(eng)} native + {len(spa)} accented · donors/dir = {N_DONORS} · seed {SEED}\n\n")
        f.write("## H4a — accent-direction probe\n")
        f.write(f"- group decodable per layer; peak at **layer {a['peak_layer']}** "
                f"(acc {a['acc_mean'][a['peak_layer']]:.3f})\n\n")
        f.write("## H4b — whole-residual patching (control + trace)\n")
        f.write(f"- self-patch no-op control |dWER| = {p['self_patch_ctrl']:.4f} (should be ~0)\n")
        f.write(f"- baselines: native {p['base_eng'].mean():.3f} / accented {p['base_spa'].mean():.3f}\n")
        f.write(f"- denoise min WER {np.nanmin(p['denoise_mean']):.3f} "
                f"@ layer {int(np.nanargmin(p['denoise_mean'])) + 1}; "
                f"noise max WER {np.nanmax(p['noise_mean']):.3f} "
                f"@ layer {int(np.nanargmax(p['noise_mean'])) + 1}\n\n")
        f.write("## H4c — component-isolating heatmap\n")
        f.write(f"- most causal accent carrier: **{f_ck} @ encoder layer {f_layer}** "
                f"(WER restoration {p['restore'].max():+.3f})\n\n")
        f.write("## H4d — ablation\n")
        f.write(f"- baseline gap {base['gap']:.3f}; best ablation '{best_abl['cond']}' "
                f"-> gap {best_abl['gap']:.3f} (overall WER {best_abl['overall']:.3f})\n")
    print(f"\nflagged {f_ck}@L{f_layer} | baseline gap {base['gap']:.3f} -> "
          f"best ablation gap {best_abl['gap']:.3f}")
    print("ALL DONE — see ./assets/ (H4a..H4d, phase2_results.json, phase2_summary.md)")


if __name__ == "__main__":
    main()
