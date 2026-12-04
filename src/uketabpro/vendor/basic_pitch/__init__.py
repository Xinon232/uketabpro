# Copyright 2022 Spotify AB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED by uketabpro: this is a trimmed copy of basic-pitch 0.4.0
# (https://github.com/spotify/basic-pitch). Only the ONNX inference path and the
# polyphonic note decoding are kept, so the package installs without TensorFlow.
# See LICENSE and NOTICE in this directory.
"""Polyphonic pitch detection using Spotify's Basic Pitch model (ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal

FFT_HOP = 256
AUDIO_SAMPLE_RATE = 22050
AUDIO_WINDOW_LENGTH = 2
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP
ANNOT_N_FRAMES = ANNOTATIONS_FPS * AUDIO_WINDOW_LENGTH
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_WINDOW_LENGTH - FFT_HOP
MIDI_OFFSET = 21
MAX_FREQ_IDX = 87

MODEL_PATH = Path(__file__).with_name("nmp.onnx")

_session = None


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort

        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session


def run_inference(audio: np.ndarray) -> Dict[str, np.ndarray]:
    """Run the model on mono float32 audio sampled at 22050 Hz.

    Returns frame-level activations: 'note' and 'onset' (n_frames, 88), 'contour' (n_frames, 264).
    """
    sess = _get_session()
    n_overlapping_frames = 30
    overlap_len = n_overlapping_frames * FFT_HOP
    hop_size = AUDIO_N_SAMPLES - overlap_len

    original_length = audio.shape[0]
    audio = np.concatenate([np.zeros((overlap_len // 2,), dtype=np.float32), audio.astype(np.float32)])
    out: Dict[str, list] = {"note": [], "onset": [], "contour": []}
    for i in range(0, audio.shape[0], hop_size):
        window = audio[i : i + AUDIO_N_SAMPLES]
        if len(window) < AUDIO_N_SAMPLES:
            window = np.pad(window, (0, AUDIO_N_SAMPLES - len(window)))
        x = window[np.newaxis, :, np.newaxis].astype(np.float32)
        note, onset, contour = sess.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2", "StatefulPartitionedCall:0"],
            {"serving_default_input_2:0": x},
        )
        out["note"].append(note)
        out["onset"].append(onset)
        out["contour"].append(contour)

    n_olap = n_overlapping_frames // 2
    n_frames_orig = int(np.floor(original_length * (ANNOTATIONS_FPS / AUDIO_SAMPLE_RATE)))
    result = {}
    for k, v in out.items():
        arr = np.concatenate(v)[:, n_olap:-n_olap, :]
        arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
        result[k] = arr[:n_frames_orig, :]
    return result


def frames_per_second() -> float:
    """Average rate of the model's output frames (windows overlap, so it is not exactly 86 per second)."""
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)) + 0.0018
    return 1.0 / (FFT_HOP / AUDIO_SAMPLE_RATE - window_offset / ANNOT_N_FRAMES)


def model_frames_to_time(n_frames: int) -> np.ndarray:
    original_times = np.arange(n_frames) * FFT_HOP / AUDIO_SAMPLE_RATE
    window_numbers = np.floor(np.arange(n_frames) / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)) + 0.0018
    return original_times - (window_offset * window_numbers)


def _hz_to_midi(hz: float) -> float:
    return 12 * (np.log2(hz) - np.log2(440.0)) + 69


def _infer_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs = []
    for n in range(1, n_diff + 1):
        appended = np.concatenate([np.zeros((n, frames.shape[1])), frames])
        diffs.append(appended[n:, :] - appended[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0
    frame_diff[:n_diff, :] = 0
    if np.max(frame_diff) > 0:
        frame_diff = np.max(onsets) * frame_diff / np.max(frame_diff)
    return np.max([onsets, frame_diff], axis=0)


def output_to_notes(
    output: Dict[str, np.ndarray],
    onset_thresh: float = 0.5,
    frame_thresh: float = 0.3,
    min_note_len_ms: float = 80.0,
    min_freq: Optional[float] = None,
    max_freq: Optional[float] = None,
    melodia_trick: bool = True,
    energy_tol: int = 11,
) -> List[Tuple[float, float, int, float]]:
    """Decode model output into note events (start_s, end_s, midi_pitch, amplitude)."""
    frames = output["note"].copy()
    onsets = output["onset"].copy()
    n_frames = frames.shape[0]
    min_note_len = int(np.round(min_note_len_ms / 1000 * (AUDIO_SAMPLE_RATE / FFT_HOP)))

    if max_freq is not None:
        idx = int(np.round(_hz_to_midi(max_freq) - MIDI_OFFSET))
        onsets[:, idx:] = 0
        frames[:, idx:] = 0
    if min_freq is not None:
        idx = int(np.round(_hz_to_midi(min_freq) - MIDI_OFFSET))
        onsets[:, :idx] = 0
        frames[:, :idx] = 0

    onsets = _infer_onsets(onsets, frames)
    peak_thresh_mat = np.zeros(onsets.shape)
    peaks = scipy.signal.argrelmax(onsets, axis=0)
    peak_thresh_mat[peaks] = onsets[peaks]
    onset_idx = np.where(peak_thresh_mat >= onset_thresh)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    remaining = frames.copy()
    events = []
    for start, f in zip(onset_time_idx, onset_freq_idx):
        if start >= n_frames - 1:
            continue
        i = start + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            k = k + 1 if remaining[i, f] < frame_thresh else 0
            i += 1
        i -= k
        if i - start <= min_note_len:
            continue
        remaining[start:i, f] = 0
        if f < MAX_FREQ_IDX:
            remaining[start:i, f + 1] = 0
        if f > 0:
            remaining[start:i, f - 1] = 0
        events.append((start, i, f + MIDI_OFFSET, float(np.mean(frames[start:i, f]))))

    if melodia_trick:
        shape = remaining.shape
        while np.max(remaining) > frame_thresh:
            i_mid, f = np.unravel_index(np.argmax(remaining), shape)
            remaining[i_mid, f] = 0
            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                k = k + 1 if remaining[i, f] < frame_thresh else 0
                remaining[i, f] = 0
                if f < MAX_FREQ_IDX:
                    remaining[i, f + 1] = 0
                if f > 0:
                    remaining[i, f - 1] = 0
                i += 1
            i_end = i - 1 - k
            i = i_mid - 1
            k = 0
            while i > 0 and k < energy_tol:
                k = k + 1 if remaining[i, f] < frame_thresh else 0
                remaining[i, f] = 0
                if f < MAX_FREQ_IDX:
                    remaining[i, f + 1] = 0
                if f > 0:
                    remaining[i, f - 1] = 0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start <= min_note_len:
                continue
            events.append((i_start, i_end, f + MIDI_OFFSET, float(np.mean(frames[i_start:i_end, f]))))

    times = model_frames_to_time(n_frames)
    return sorted(
        ((float(times[s]), float(times[min(e, n_frames - 1)]), int(p), a) for s, e, p, a in events),
        key=lambda n: (n[0], n[2]),
    )
