"""Silence-aware reference frames.

By default every frame is generated with the same-index source frame as its reference. When the
driving audio is silent the model falls back to that reference, so a talking source video keeps
talking through pauses. `silence_reference_indices` keeps the same-frame reference for speech and,
for every silence period, points all frames of that period at one closed-mouth source frame
(the one nearest in time).
"""
from typing import List, Tuple

import numpy as np

from ..whisper.whisper.audio import SAMPLE_RATE, load_audio

# Inner-lip point pairs (upper, lower) and mouth corners in the 68-point landmark layout.
_INNER_LIP_PAIRS = ((61, 67), (62, 66), (63, 65))
_MOUTH_CORNERS = (48, 54)


def mouth_openness(lms: np.ndarray) -> np.ndarray:
    """Inner-lip gap divided by mouth width, per frame. `lms` has shape (frames, 68, 2)."""
    lms = np.asarray(lms, dtype=np.float32)
    gap = np.mean([np.linalg.norm(lms[:, u] - lms[:, d], axis=-1) for u, d in _INNER_LIP_PAIRS], axis=0)
    width = np.linalg.norm(lms[:, _MOUTH_CORNERS[1]] - lms[:, _MOUTH_CORNERS[0]], axis=-1) + 1e-6
    return gap / width


def silent_periods(
    audio_path: str, num_frames: int, fps: int, silence_rel_db: float = 25.0, min_duration: float = 0.4, margin: int = 0
) -> List[Tuple[int, int]]:
    """Half-open frame ranges [start, end) whose per-frame RMS stays `silence_rel_db` dB below the
    95th-percentile frame level, so the threshold follows the loudness of the recording."""
    audio = load_audio(audio_path)
    hop = SAMPLE_RATE // fps
    rms = np.zeros(num_frames, dtype=np.float32)
    for i in range(num_frames):
        chunk = audio[i * hop:(i + 1) * hop]
        if len(chunk):
            rms[i] = np.sqrt(np.mean(chunk ** 2))
    level_db = 20 * np.log10(rms + 1e-12)
    silent = level_db < np.percentile(level_db, 95) - silence_rel_db

    periods = []
    i = 0
    while i < num_frames:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < num_frames and silent[j]:
            j += 1
        start, end = i + margin, j - margin
        if j - i >= min_duration * fps and end > start:
            periods.append((start, end))
        i = j
    return periods


def silence_reference_indices(
    lms: np.ndarray,
    audio_path: str,
    fps: int,
    silence_rel_db: float = 25.0,
    min_duration: float = 0.4,
    margin: int = 0,
    closed_threshold: float = 0.06,
):
    """Return (ref_idx, plan): the source frame index to use as reference for every output frame."""
    num_frames = len(lms)
    openness = mouth_openness(lms)
    closed = np.where(openness <= closed_threshold)[0]
    if len(closed) == 0:
        closed = np.argsort(openness)[: max(1, num_frames // 20)]

    ref_idx = np.arange(num_frames)
    plan = []
    for start, end in silent_periods(audio_path, num_frames, fps, silence_rel_db, min_duration, margin):
        distance = np.where(closed < start, start - closed, np.where(closed >= end, closed - (end - 1), 0))
        order = np.lexsort((openness[closed], distance))
        best = int(closed[order[0]])
        ref_idx[start:end] = best
        plan.append(
            {
                "start_s": start / fps,
                "end_s": end / fps,
                "ref_frame": best,
                "ref_openness": float(openness[best]),
                "distance_frames": int(distance[order[0]]),
            }
        )
    return ref_idx, plan
