"""Audio degradations for the v4 training set (spec 2026-11-05, item 5).

A degraded clip should leave too little evidence in the audio to answer from it, so that the
model learns to lean on the description when the audio is not enough. Three kinds:

- `noise`: white or pink noise at an SNR between -5 and 0 dB;
- `lowpass`: a 400 Hz low-pass filter;
- `dropout`: 40% to 60% of the clip zeroed, in segments of 0.2 to 0.5 s.

Every random choice comes from the generator passed in, so the same clip and seed always give
the same output. Each call returns the parameters it used, ready for the build manifest.
"""

import os

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from lwim.data.mcr_bench import SAMPLING_RATE

KINDS = ("noise", "lowpass", "dropout")

NOISE_COLORS = ("white", "pink")
SNR_RANGE_DB = (-5.0, 0.0)
# Non-silent frames: those within this many dB of the loudest one (librosa.effects.split).
SILENCE_TOP_DB = 40.0
# A clip whose peak is at most one 16-bit PCM step counts as all silent. It has no signal level
# to set an SNR against, so it gets noise at this fixed RMS (about -26 dBFS).
SILENT_PEAK = 1.0 / 32768.0
SILENT_NOISE_RMS = 0.05

LOWPASS_HZ = 400.0
LOWPASS_ORDER = 8

DROPOUT_FRACTION_RANGE = (0.4, 0.6)
DROPOUT_SEGMENT_SECONDS = (0.2, 0.5)
# Dropped segments are kept at least this far apart, so two of them never merge into one
# silence longer than the segment bound.
DROPOUT_MIN_GAP_SECONDS = 0.1


def choose_kind(rng):
    """One of KINDS, uniformly."""
    return KINDS[int(rng.integers(len(KINDS)))]


def degrade(wave, sr, kind, rng):
    """The clip degraded by `kind`, as float32 of the same length, and the parameters used.

    The output is clipped to [-1, 1] only when it leaves that range; the parameters record
    whether that happened (`clipped`) and on what fraction of the samples.
    """
    wave = np.asarray(wave, dtype=np.float64)
    if wave.ndim != 1 or len(wave) == 0:
        raise ValueError("degrade expects a non-empty mono waveform")
    if kind == "noise":
        out, params = _add_noise(wave, sr, rng)
    elif kind == "lowpass":
        out, params = _lowpass(wave, sr)
    elif kind == "dropout":
        out, params = _dropout(wave, sr, rng)
    else:
        raise ValueError(f"unknown degradation {kind!r}; expected one of {KINDS}")
    over = np.abs(out) > 1.0
    if over.any():
        out = np.clip(out, -1.0, 1.0)
    params = {
        "kind": kind,
        **params,
        "clipped": bool(over.any()),
        "clipped_fraction": float(over.mean()),
    }
    return out.astype(np.float32), params


def degrade_file(src_path, dst_path, kind, seed):
    """Degrade the clip at `src_path` and write it at `dst_path` as the build writes its clips
    (16 kHz mono, 16-bit FLAC, through a temporary file). Returns the parameters used."""
    wave, _ = librosa.load(src_path, sr=SAMPLING_RATE, mono=True)
    out, params = degrade(wave, SAMPLING_RATE, kind, np.random.default_rng(seed))
    write_clip(out, dst_path)
    return params


def write_clip(wave, target):
    """Write a float waveform at 16 kHz as 16-bit FLAC, the format of `_write_clip` in
    scripts/build_ft_dataset.py, so an interrupted write leaves no file under the final name."""
    pcm = np.clip(np.round(np.asarray(wave) * 32768.0), -32768, 32767).astype(np.int16)
    partial = f"{target}.part"
    sf.write(partial, pcm, SAMPLING_RATE, format="FLAC", subtype="PCM_16")
    os.replace(partial, target)


def signal_rms(wave, sr=SAMPLING_RATE):
    """RMS of the non-silent part of the clip, or None when the clip is all silent. Frames of
    25 ms every 10 ms, so silent stretches leak little into the level."""
    if np.max(np.abs(wave)) <= SILENT_PEAK:
        return None
    frame, hop = round(0.025 * sr), round(0.010 * sr)
    intervals = librosa.effects.split(
        wave, top_db=SILENCE_TOP_DB, frame_length=frame, hop_length=hop
    )
    voiced = (
        np.concatenate([wave[start:end] for start, end in intervals]) if len(intervals) else wave
    )
    return float(np.sqrt(np.mean(voiced**2)))


def _add_noise(wave, sr, rng):
    color = NOISE_COLORS[int(rng.integers(len(NOISE_COLORS)))]
    snr_db = float(rng.uniform(*SNR_RANGE_DB))
    noise = _white(len(wave), rng) if color == "white" else _pink(len(wave), rng)
    level = signal_rms(wave, sr)
    noise_rms = SILENT_NOISE_RMS if level is None else level / 10.0 ** (snr_db / 20.0)
    noise *= noise_rms / np.sqrt(np.mean(noise**2))
    params = {
        "color": color,
        # The target SNR does not apply to an all-silent clip, which gets SILENT_NOISE_RMS.
        "snr_db": None if level is None else snr_db,
        "signal_rms": level,
        "noise_rms": float(noise_rms),
        "silent_input": level is None,
    }
    return wave + noise, params


def _white(n, rng):
    noise = rng.standard_normal(n)
    if n == 1 or not noise.any():
        return np.ones(n)
    return noise - noise.mean()


def _pink(n, rng):
    """Noise with power falling as 1/f: white noise shaped in the frequency domain, no DC."""
    if n < 4:
        return _white(n, rng)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n)
    spectrum[0] = 0.0
    spectrum[1:] /= np.sqrt(freqs[1:])
    return np.fft.irfft(spectrum, n)


def _lowpass(wave, sr):
    sos = butter(LOWPASS_ORDER, LOWPASS_HZ, btype="lowpass", fs=sr, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), len(wave) - 1)
    out = sosfiltfilt(sos, wave, padlen=padlen) if len(wave) > 1 else wave.copy()
    return out, {"cutoff_hz": LOWPASS_HZ, "order": LOWPASS_ORDER, "zero_phase": True}


def _dropout(wave, sr, rng):
    n = len(wave)
    target = float(rng.uniform(*DROPOUT_FRACTION_RANGE))
    lengths = _segment_lengths(round(target * n), sr, rng)
    starts = _segment_starts(n, lengths, round(DROPOUT_MIN_GAP_SECONDS * sr), rng)
    out = wave.copy()
    for start, length in zip(starts, lengths):
        out[start : start + length] = 0.0
    segments = [[int(s), int(s + length)] for s, length in zip(starts, lengths)]
    params = {
        "target_fraction": target,
        "fraction": float(sum(lengths) / n),
        "segments": segments,  # [start, end) in samples at the clip's rate
        "segment_seconds": [round((end - start) / sr, 4) for start, end in segments],
        # A clip shorter than one minimum segment over the fraction gets a single shorter one.
        "short_clip": bool(lengths and lengths[0] < round(DROPOUT_SEGMENT_SECONDS[0] * sr)),
    }
    return out, params


def _segment_lengths(total, sr, rng):
    """Segment lengths in samples, each within DROPOUT_SEGMENT_SECONDS, summing to `total`."""
    low, high = (round(seconds * sr) for seconds in DROPOUT_SEGMENT_SECONDS)
    if total <= 0:
        return []
    if total < low:
        return [total]
    count_min, count_max = -(-total // high), total // low
    count = int(np.clip(round(total / ((low + high) / 2)), count_min, count_max))
    lengths, remaining = [], total
    for left in range(count - 1, -1, -1):
        lo, hi = max(low, remaining - left * high), min(high, remaining - left * low)
        length = int(rng.integers(lo, hi + 1))
        lengths.append(length)
        remaining -= length
    return [int(length) for length in rng.permutation(lengths)]


def _segment_starts(n, lengths, min_gap, rng):
    """Start of each segment, in order, at random positions with at least `min_gap` samples
    between neighbours: the free samples are split at random into the gaps around them."""
    if not lengths:
        return []
    gap = min(min_gap, (n - sum(lengths)) // max(len(lengths) - 1, 1))
    free = n - sum(lengths) - gap * (len(lengths) - 1)
    cuts = np.sort(rng.integers(0, free + 1, size=len(lengths)))
    starts, offset = [], 0
    for i, (cut, length) in enumerate(zip(cuts, lengths)):
        start = int(cut) + offset + gap * i
        starts.append(start)
        offset += length
    return starts
