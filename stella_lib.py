"""
stella_lib.py — Phase 1: Accent Robustness of Wav2Vec2's Layerwise Hierarchy.

Reusable pieces for the accent-robustness study on the please_call_stella
(Speech Accent Archive) set. The probing / extraction / envelope functions are
reused VERBATIM from Workshop 3 Lab 1 (speech_perception_lab1_probing.ipynb);
the only genuinely new code is the TextGrid -> phonemic_detail loader.

Key design choice for reuse: the lab's sort_states_per_phoneme expects
start/stop in *samples* and converts via floor((start/16000)/0.020). TextGrid
intervals are in *seconds*, so the loader stores start*16000 / stop*16000
(samples) and the lab's frame-alignment formula is reused unchanged.
"""
import os
import re
import math
import random
import warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import librosa
from praatio import textgrid as praat_tg
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SR = 16000
FRAME_SEC = 0.020          # Wav2Vec2 frame stride (20 ms)
HOP = int(SR * FRAME_SEC)  # 320 samples -> envelope at 50 fps, matches hidden states
WIN = 2 * HOP              # 400-sample window

# Silence / non-phone labels in the MFA phones tier to skip.
_SKIP = {"", "sil", "sp", "spn", "noise", "sps"}


def set_seed(seed):
    """Set random seed (verbatim from Lab 1, guarded for CPU-only runs)."""
    if seed == -1:
        seed = random.randint(0, 1000)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _norm_phone(label):
    """ARPABET (MFA) -> Lab 1 phoneme convention: strip stress digits, lowercase."""
    return re.sub(r"\d+$", "", label).strip().lower()


def load_stella_example(wav_path, textgrid_path, group=None, speaker=None):
    """
    Build a Lab-1-style example dict from one (wav, TextGrid) pair.

    Returns:
        {
          "audio": {"array": np.ndarray, "sampling_rate": 16000},
          "phonemic_detail": {"start": [samples], "stop": [samples], "utterance": [phones]},
          "text": "<reference transcript from the words tier>",
          "group": "eng"|"spa", "speaker": "<name>"
        }
    """
    audio, _ = librosa.load(wav_path, sr=SR)  # resamples 44.1 kHz -> 16 kHz

    tg = praat_tg.openTextgrid(textgrid_path, includeEmptyIntervals=True)

    # --- phones tier -> phonemic_detail (start/stop in SAMPLES, like TIMIT) ---
    phones = tg.getTier("phones")
    starts, stops, utts = [], [], []
    for entry in phones.entries:
        xmin, xmax, label = entry.start, entry.end, entry.label
        ph = _norm_phone(label)
        if ph in _SKIP:
            continue
        starts.append(int(round(xmin * SR)))
        stops.append(int(round(xmax * SR)))
        utts.append(ph)

    # --- words tier -> reference transcript for WER/CER ---
    words = tg.getTier("words")
    ref_words = [w.label.strip().lower() for w in words.entries if w.label.strip() not in _SKIP]
    text = " ".join(ref_words)

    return {
        "audio": {"array": audio, "sampling_rate": SR},
        "phonemic_detail": {"start": starts, "stop": stops, "utterance": utts},
        "text": text,
        "group": group,
        "speaker": speaker,
    }


# ----------------------------------------------------------------------------
# The functions below are reused VERBATIM from Workshop 3 Lab 1 (only DEVICE /
# module globals differ). Do not "improve" them — identical reuse keeps the
# native baseline directly comparable to the published lab results.
# ----------------------------------------------------------------------------

def CTC_lens_transcription(layer_hidden_states, model):
    layer_logits = model.lm_head(layer_hidden_states)
    layer_pred_ids = torch.argmax(layer_logits, dim=-1)
    layer_transcription = model_processor.batch_decode(layer_pred_ids)
    return layer_transcription


def extract_hidden_states(model, processor, inputs, num_layers):
    """Extract frame-level hidden states per layer and per waveform (Lab 1)."""
    waveforms = [inp["audio"]["array"] for inp in inputs]
    frame_states = {
        layer_idx: {wi: [] for wi in range(len(waveforms))}
        for layer_idx in range(num_layers)
    }
    for waveform_idx, waveform in enumerate(waveforms):
        print(f"Extracting hidden states from waveform {waveform_idx} out of {len(waveforms)} waveforms...")
        processed_input = processor(waveform, sampling_rate=16000,
                                    return_tensors="pt", padding="longest").input_values
        with torch.no_grad():
            input_tensor = processed_input.to(DEVICE)
            model_output = model(input_tensor, output_hidden_states=True, output_attentions=False)
            transformer_layers = model_output.hidden_states
        for layer_idx, layer in enumerate(transformer_layers):
            for waveform_l in layer:
                for frame in waveform_l:
                    frame_states[layer_idx][waveform_idx].append(frame.cpu())
    return frame_states


def sort_states_per_phoneme(data, frame_states, num_layers):
    """Group frame-level states by phoneme using the sample-based alignment (Lab 1)."""
    frame_states_per_phoneme = {layer_idx: defaultdict(list) for layer_idx in range(num_layers)}
    for layer_idx, layer in frame_states.items():
        for waveform_idx, waveform in layer.items():
            phonemes = data[waveform_idx]["phonemic_detail"]
            phoneme_indeces = defaultdict(list)
            for start, stop, phoneme in zip(phonemes["start"], phonemes["stop"], phonemes["utterance"]):
                start_index = math.floor((start / 16000) / 0.020)
                stop_index = math.ceil((stop / 16000) / 0.020)
                phoneme_indeces[phoneme].extend(range(start_index, stop_index))
            for phoneme, indeces in phoneme_indeces.items():
                phoneme_states = [waveform[idx] for idx in indeces if idx < len(waveform)]
                frame_states_per_phoneme[layer_idx][phoneme].extend(phoneme_states)
    return frame_states_per_phoneme


def phoneme_data_loader(hidden_state_dict, layer_idx, target_phonemes=None):
    X, y = [], []
    for phoneme, hidden_state_list in hidden_state_dict[layer_idx].items():
        for i in hidden_state_list:
            if i is not None and phoneme != "q":
                if target_phonemes is None:
                    X.append(np.array(i)); y.append(phoneme)
                elif phoneme in target_phonemes:
                    X.append(np.array(i)); y.append(phoneme)
    return X, y


def balance_classes(X_instances, y_labels):
    balanced_X, balanced_y = [], []
    class_distribution = Counter(y_labels)
    if not class_distribution:
        return balanced_X, balanced_y
    num_per_class = min(class_distribution.values())
    for label in class_distribution.keys():
        i = 1; instances = []; labels = []
        for x, y in zip(X_instances, y_labels):
            if y == label:
                instances.append(x); labels.append(y)
                if i == num_per_class:
                    balanced_X.extend(instances); balanced_y.extend(labels); break
                i += 1
    return balanced_X, balanced_y


def amplitude_envelope(audio_signal, sampling_rate, window_length=WIN, hop_length=HOP):
    """Sliding-window max-amplitude envelope (Lab 1). hop=320 -> 50 fps, matches hidden states."""
    signal_envelope = []
    window_starts = range(0, len(audio_signal), hop_length)[:-1]
    for start in window_starts:
        current_window = audio_signal[start:start + window_length]
        signal_envelope.append(np.max(current_window))
    idx = range(0, len(signal_envelope))
    envelope_timepoints = librosa.frames_to_time(idx, sr=sampling_rate, hop_length=hop_length)
    return np.array(signal_envelope), envelope_timepoints


def envelope_data_loader(frame_states, envelopes, layer_idx):
    for wi, ae in envelopes.items():
        if ae.shape[0] != np.array(frame_states[layer_idx][wi]).shape[0]:
            min_size = np.min([ae.shape[0], np.array(frame_states[layer_idx][wi]).shape[0]]) - 1
            envelopes[wi] = ae[:min_size]
            frame_states[layer_idx][wi] = frame_states[layer_idx][wi][:min_size]
    X = np.concatenate(list(frame_states[layer_idx].values()))
    y = np.concatenate(list(envelopes.values()))
    return X, y


# Phoneme categories (Lab 1). After _norm_phone() the MFA labels match these.
PHONEME_DICT = {
    "stops": ["p", "t", "k", "b", "d", "g"],
    "fricatives": ["f", "v", "th", "dh", "s", "z", "sh"],
    "nasals": ["m", "n", "ng"],
    "approximants": ["l", "w", "y", "hh"],
    "vowels": ["aa", "ow", "iy", "eh", "uh"],
}

# Set by the runner after the processor is loaded, so CTC_lens_transcription can decode.
model_processor = None
