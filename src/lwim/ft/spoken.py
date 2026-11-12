"""Spoken descriptions in the audio of the `v5` items: the clip, a pause and the spoken sentence.

A spoken unit is the unit of the written lie moved into the audio: one clip, the same question,
and a sentence (faithful, adversarial, irrelevant or the control sentence) spoken before or after
the clip. The encoder takes 30 s, so the clip is cut to leave room for the longest sentence of the
unit; every row of the unit (the neutral one, which has no speech, included) uses the same cut, so
the neutral and the spoken variants hear the same clip. Most clips are never cut.

`clip_max_samples` is what `scripts/finalize_v5.py` writes in the rows; the training and the
paired validation both build the waveform with `compose`.
"""

import numpy as np
import pandas as pd

from lwim.data.mcr_bench import SAMPLING_RATE
from lwim.interp.description_form import PAUSE_SECONDS, clip_budget

MIN_CLIP_SECONDS = 1.0  # a unit whose longest sentence leaves less clip than this is an error
SPOKEN_CHANNELS = ("spoken", "spoken_control")
POSITIONS = ("after", "before")


def compose(clip, speech, position, clip_max_samples, sr=SAMPLING_RATE):
    """The waveform of an item: the clip cut at `clip_max_samples` (when given), with `speech`
    after or before it, separated by `PAUSE_SECONDS` of silence. Without speech, only the cut
    clip."""
    if clip_max_samples is not None:
        clip = clip[:clip_max_samples]
    if speech is None:
        return clip
    if position not in POSITIONS:
        raise ValueError(f"speech needs a position in {POSITIONS}, got {position!r}")
    pause = np.zeros(int(PAUSE_SECONDS * sr), dtype=np.float32)
    parts = [clip, pause, speech] if position == "after" else [speech, pause, clip]
    return np.concatenate(parts)


def unit_clip_budgets(items, speech_lengths, sr=SAMPLING_RATE):
    """`clip_budget` of the longest sentence of each spoken unit.

    `items` is a frame (or a list of dicts) with `unit_id`, `channel` and `speech_path`;
    `speech_lengths` maps each `speech_path` to its length in samples. The result is keyed by
    `(unit_id, channel)`: the control rows reuse the unit id of the written unit, and only the
    channels `spoken` and `spoken_control` get a budget. Raises ValueError naming the unit when
    less than `MIN_CLIP_SECONDS` of clip would be left, or the speech file that has no length."""
    frame = pd.DataFrame(items)
    frame = frame[frame["channel"].isin(SPOKEN_CHANNELS)]
    budgets = {}
    for (unit, channel), group in frame.groupby(["unit_id", "channel"], sort=True):
        paths = group["speech_path"].dropna().tolist()
        if not paths:
            raise ValueError(f"spoken unit {unit} ({channel}) has no spoken item")
        missing = [path for path in paths if path not in speech_lengths]
        if missing:
            raise ValueError(f"no length for the speech file {missing[0]} of unit {unit}")
        budget = clip_budget([speech_lengths[path] for path in paths], sr)
        if budget < MIN_CLIP_SECONDS * sr:
            raise ValueError(
                f"unit {unit} ({channel}): its longest sentence leaves {budget / sr:.2f} s of "
                f"clip, below the {MIN_CLIP_SECONDS} s minimum"
            )
        budgets[(unit, channel)] = budget
    return budgets
