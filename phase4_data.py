"""
phase4_data.py — Phase 4 (cross-accent generalization) data loaders.

NEW FILE. Phase 1-3 files are STRICTLY UNTOUCHED: this module only *imports*
stella_lib and calls its functions read-only. In particular every L2-ARCTIC
utterance is built by the verbatim Phase-1 loader S.load_stella_example (the
forced-aligned TextGrids have the same `words`+`phones` tiers the Stella set
has), so the native baseline and the accented data stay directly comparable.

Two corpora:
  * L2-ARCTIC V5.0 (accented) — 24 speakers in 6 L1 accents, shipped as per-speaker
    zips in ../l2arctic_release_v5.0/<SPK>.zip. `unzip` is not installed and
    extracting all 24 would add ~15 GB to a OneDrive-synced tree, so we read the
    wav + TextGrid bytes straight out of each zip (no bulk extraction).
  * CMU ARCTIC (native US) — bdl/clb/rms/slt under data/cmu_arctic/, with Festival
    `.lab` phone labels (phone + end-time, start = previous end) and txt.done.data
    prompts.

Encoding gotcha (cp1252 on Windows): keep all print()/file text ASCII; open text
files with encoding="utf-8".
"""
import os
import io
import re
import zipfile
import tempfile
from collections import defaultdict

import librosa

import stella_lib as S   # read-only reuse; never modified

HERE = os.path.dirname(os.path.abspath(__file__))
L2_ZIP_ROOT = os.path.join(HERE, "..", "l2arctic_release_v5.0")
CMU_ROOT = os.path.join(HERE, "data", "cmu_arctic")

# L2-ARCTIC speaker -> L1 accent (from the corpus README; 4 speakers each).
L2_SPEAKERS = {
    "Arabic":     ["ABA", "SKA", "YBAA", "ZHAA"],
    "Mandarin":   ["BWC", "LXC", "NCC", "TXHC"],   # README labels this "Chinese"
    "Hindi":      ["ASI", "RRBI", "SVBI", "TNI"],
    "Korean":     ["HJK", "HKK", "YDCK", "YKWK"],
    "Spanish":    ["EBVS", "ERMS", "MBMPS", "NJS"],
    "Vietnamese": ["HQTV", "PNV", "THV", "TLV"],
}
CMU_SPEAKERS = ["bdl", "clb", "rms", "slt"]   # 2M (bdl, rms) + 2F (clb, slt)


# --------------------------------------------------------------- L2-ARCTIC ----
def l2_zip_path(speaker):
    return os.path.join(L2_ZIP_ROOT, speaker + ".zip")


def l2_list_utterances(speaker, subset="textgrid"):
    """Utterance ids available for `speaker` under a given subdir (textgrid|wav|
    annotation). Returns a sorted list of ids like 'arctic_a0001'."""
    suffix = ".TextGrid" if subset in ("textgrid", "annotation") else ".wav"
    pref = "{0}/{1}/".format(speaker, subset)
    ids = []
    with zipfile.ZipFile(l2_zip_path(speaker)) as z:
        for n in z.namelist():
            if n.startswith(pref) and n.endswith(suffix):
                ids.append(os.path.basename(n)[: -len(suffix)])
    return sorted(ids)


def load_l2arctic_from_zip(speaker, utt_id, accent):
    """Build a Phase-1-style example dict for one L2-ARCTIC utterance, reading the
    wav + forced-aligned TextGrid straight from the speaker zip (no extraction).

    Delegates to S.load_stella_example (UNMODIFIED) by materializing the two bytes
    blobs to short-lived temp files, since praatio.openTextgrid needs a path.
    group=accent, speaker=<spk>.
    """
    with zipfile.ZipFile(l2_zip_path(speaker)) as z:
        wav_bytes = z.read("{0}/wav/{1}.wav".format(speaker, utt_id))
        tg_bytes = z.read("{0}/textgrid/{1}.TextGrid".format(speaker, utt_id))

    wav_tmp = tg_tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_bytes); wav_tmp = f.name
        with tempfile.NamedTemporaryFile(suffix=".TextGrid", delete=False) as f:
            f.write(tg_bytes); tg_tmp = f.name
        ex = S.load_stella_example(wav_tmp, tg_tmp, group=accent, speaker=speaker)
    finally:
        for p in (wav_tmp, tg_tmp):
            if p and os.path.exists(p):
                os.remove(p)
    return ex


def parse_l2arctic_annotation(speaker, utt_id):
    """Read the GOLD phone-error annotation for one L2-ARCTIC utterance.

    The annotation/ TextGrids encode manual errors in the `phones` tier as
    'canonical,perceived,tag' with tag in {s (substitution), d (deletion),
    a (addition)}; correct phones carry no comma. Returns a list of dicts:
        {"canonical": str, "perceived": str, "tag": str}
    (phones, lowercased, stress stripped via S._norm_phone where sensible).
    """
    from praatio import textgrid as praat_tg
    with zipfile.ZipFile(l2_zip_path(speaker)) as z:
        tg_bytes = z.read("{0}/annotation/{1}.TextGrid".format(speaker, utt_id))
    tg_tmp = None
    triples = []
    try:
        with tempfile.NamedTemporaryFile(suffix=".TextGrid", delete=False) as f:
            f.write(tg_bytes); tg_tmp = f.name
        tg = praat_tg.openTextgrid(tg_tmp, includeEmptyIntervals=True)
        phones = tg.getTier("phones")
        for entry in phones.entries:
            label = entry.label.strip()
            if "," not in label:
                continue
            parts = [p.strip() for p in label.split(",")]
            if len(parts) < 3:
                continue
            canon, perc, tag = parts[0], parts[1], parts[2].lower()[:1]
            triples.append({
                "canonical": canon.lower(),
                "perceived": perc.lower(),
                "tag": tag,
            })
    finally:
        if tg_tmp and os.path.exists(tg_tmp):
            os.remove(tg_tmp)
    return triples


# -------------------------------------------------------------- CMU ARCTIC ----
def _cmu_dir(speaker):
    return os.path.join(CMU_ROOT, "cmu_us_{0}_arctic".format(speaker))


def load_cmu_prompts(speaker):
    """Parse etc/txt.done.data -> {utt_id: reference_text (lowercased words)}."""
    path = os.path.join(_cmu_dir(speaker), "etc", "txt.done.data")
    prompts = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r'\(\s*(\S+)\s+"(.*)"\s*\)', line.strip())
            if not m:
                continue
            uid, text = m.group(1), m.group(2)
            words = re.findall(r"[a-zA-Z']+", text.lower())
            prompts[uid] = " ".join(words)
    return prompts


def _parse_cmu_lab(lab_path):
    """Festival .lab -> (starts, stops, phones) in SAMPLES, matching the Phase-1
    sample-based frame alignment. Lines after '#': 'end_time  125  phone';
    start = previous end. Skips pau/sil and stress is stripped via S._norm_phone."""
    starts, stops, phones = [], [], []
    prev = 0.0
    started = False
    with open(lab_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not started:
                if line == "#":
                    started = True
                continue
            if not line:
                continue
            cols = line.split()
            if len(cols) < 3:
                continue
            try:
                end = float(cols[0])
            except ValueError:
                continue
            ph = S._norm_phone(cols[2])
            if ph not in S._SKIP and ph not in ("pau",):
                starts.append(int(round(prev * S.SR)))
                stops.append(int(round(end * S.SR)))
                phones.append(ph)
            prev = end
    return starts, stops, phones


def load_cmuarctic_utterance(speaker, utt_id, prompts=None):
    """Phase-1-style example dict for one native CMU ARCTIC utterance. No word
    tier exists, so phone times come from the .lab and the reference text from
    txt.done.data. group='native'."""
    d = _cmu_dir(speaker)
    wav_path = os.path.join(d, "wav", utt_id + ".wav")
    lab_path = os.path.join(d, "lab", utt_id + ".lab")
    audio, _ = librosa.load(wav_path, sr=S.SR)
    starts, stops, phones = _parse_cmu_lab(lab_path)
    if prompts is None:
        prompts = load_cmu_prompts(speaker)
    text = prompts.get(utt_id, "")
    return {
        "audio": {"array": audio, "sampling_rate": S.SR},
        "phonemic_detail": {"start": starts, "stop": stops, "utterance": phones},
        "text": text,
        "group": "native",
        "speaker": speaker,
    }


def cmu_list_utterances(speaker):
    d = os.path.join(_cmu_dir(speaker), "wav")
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".wav"))
