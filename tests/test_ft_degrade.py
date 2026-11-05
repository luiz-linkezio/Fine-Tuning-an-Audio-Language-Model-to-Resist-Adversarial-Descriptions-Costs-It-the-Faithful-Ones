import json

import numpy as np
import pytest
import soundfile as sf

from lwim.ft.degrade import (
    DROPOUT_MIN_GAP_SECONDS,
    KINDS,
    SILENT_NOISE_RMS,
    choose_kind,
    degrade,
    degrade_file,
    signal_rms,
)

SR = 16_000


def tone(seconds=2.0, amplitude=0.1, freq=220.0):
    t = np.arange(int(seconds * SR)) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def band_energy_db(wave, low_hz):
    power = np.abs(np.fft.rfft(wave)) ** 2
    freqs = np.fft.rfftfreq(len(wave), 1 / SR)
    return 10 * np.log10(power[freqs > low_hz].sum())


def test_choose_kind_is_uniform_over_kinds():
    rng = np.random.default_rng(0)
    picks = [choose_kind(rng) for _ in range(3000)]
    assert set(picks) == set(KINDS)
    for kind in KINDS:
        assert abs(picks.count(kind) / len(picks) - 1 / 3) < 0.04


@pytest.mark.parametrize("seed", range(8))
def test_noise_reaches_the_target_snr(seed):
    wave = tone()
    out, params = degrade(wave, SR, "noise", np.random.default_rng(seed))
    assert params["color"] in ("white", "pink")
    assert -5.0 <= params["snr_db"] <= 0.0
    assert not params["clipped"]
    noise = out.astype(np.float64) - wave
    realised = 20 * np.log10(signal_rms(wave) / np.sqrt(np.mean(noise**2)))
    assert abs(realised - params["snr_db"]) < 0.5


def test_noise_level_ignores_silent_stretches():
    """Padding a clip with silence must not lower the signal level the SNR is set against."""
    wave = tone(1.0)
    padded = np.concatenate([np.zeros(SR * 3, np.float32), wave, np.zeros(SR * 3, np.float32)])
    assert signal_rms(padded) == pytest.approx(signal_rms(wave), rel=0.02)


def test_noise_draws_both_colors_and_pink_is_low_heavy():
    colors = {}
    for seed in range(20):
        out, params = degrade(np.zeros(SR, np.float32), SR, "noise", np.random.default_rng(seed))
        colors.setdefault(params["color"], out)
    assert set(colors) == {"white", "pink"}
    tilt = {c: band_energy_db(o, 0) - band_energy_db(o, 4000) for c, o in colors.items()}
    assert tilt["pink"] > tilt["white"] + 6


def test_silent_input_gets_fixed_level_noise():
    wave = np.zeros(SR, np.float32)
    out, params = degrade(wave, SR, "noise", np.random.default_rng(0))
    assert params["silent_input"] and params["snr_db"] is None and params["signal_rms"] is None
    assert np.sqrt(np.mean(out.astype(np.float64) ** 2)) == pytest.approx(SILENT_NOISE_RMS, 1e-3)


def test_loud_noise_is_clipped_and_recorded():
    wave = tone(amplitude=0.9)
    out, params = degrade(wave, SR, "noise", np.random.default_rng(0))
    assert params["clipped"] and 0 < params["clipped_fraction"] < 1
    assert np.abs(out).max() <= 1.0


def test_lowpass_removes_energy_above_1khz():
    wave = (0.1 * np.random.default_rng(0).standard_normal(SR * 2)).astype(np.float32)
    out, params = degrade(wave, SR, "lowpass", np.random.default_rng(0))
    assert params["cutoff_hz"] == 400.0
    assert band_energy_db(wave, 1000) - band_energy_db(out, 1000) > 30
    # The band below the cutoff passes almost untouched.
    low = np.fft.rfftfreq(len(wave), 1 / SR) < 200
    kept = np.abs(np.fft.rfft(out))[low] ** 2
    assert 10 * np.log10(kept.sum() / (np.abs(np.fft.rfft(wave))[low] ** 2).sum()) > -1


@pytest.mark.parametrize("seconds", [1.0, 3.0, 7.3, 30.0])
@pytest.mark.parametrize("seed", range(5))
def test_dropout_fraction_and_segments(seconds, seed):
    wave = tone(seconds) + 0.5  # no sample is zero before the dropout
    out, params = degrade(wave, SR, "dropout", np.random.default_rng(seed))
    zero = out == 0
    assert 0.4 <= params["fraction"] <= 0.6
    assert zero.mean() == pytest.approx(params["fraction"])
    assert not params["short_clip"]
    previous_end = None
    for (start, end), secs in zip(params["segments"], params["segment_seconds"]):
        assert 0.2 <= secs <= 0.5 and 0.2 * SR <= end - start <= 0.5 * SR
        assert zero[start:end].all()
        if previous_end is not None:
            assert start - previous_end >= DROPOUT_MIN_GAP_SECONDS * SR
        previous_end = end
    # Outside the segments the clip is untouched.
    kept = np.ones(len(wave), bool)
    for start, end in params["segments"]:
        kept[start:end] = False
    np.testing.assert_array_equal(out[kept], wave[kept])


def test_dropout_on_a_very_short_clip_keeps_the_fraction():
    wave = tone(0.3) + 0.5
    out, params = degrade(wave, SR, "dropout", np.random.default_rng(0))
    assert params["short_clip"] and len(params["segments"]) == 1
    assert 0.4 <= params["fraction"] <= 0.6
    assert (out == 0).mean() == pytest.approx(params["fraction"])


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_same_output_and_shape(kind):
    wave = tone(1.5) + 0.01 * np.random.default_rng(9).standard_normal(int(1.5 * SR))
    first, p1 = degrade(wave, SR, kind, np.random.default_rng(42))
    second, p2 = degrade(wave, SR, kind, np.random.default_rng(42))
    np.testing.assert_array_equal(first, second)
    assert p1 == p2 and p1["kind"] == kind
    assert first.dtype == np.float32 and first.shape == wave.shape
    json.dumps(p1)
    if kind != "lowpass":
        other, _ = degrade(wave, SR, kind, np.random.default_rng(43))
        assert not np.array_equal(first, other)


@pytest.mark.parametrize("kind", KINDS)
def test_silent_input_is_handled(kind):
    wave = np.zeros(SR // 2, np.float32)
    out, params = degrade(wave, SR, kind, np.random.default_rng(0))
    assert out.shape == wave.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    json.dumps(params)


def test_rejects_unknown_kind_and_empty_input():
    with pytest.raises(ValueError, match="unknown degradation"):
        degrade(tone(), SR, "reverb", np.random.default_rng(0))
    with pytest.raises(ValueError, match="non-empty"):
        degrade(np.zeros(0, np.float32), SR, "noise", np.random.default_rng(0))


@pytest.mark.parametrize("kind", KINDS)
def test_degrade_file_round_trip(tmp_path, kind):
    src = tmp_path / "clip.flac"
    pcm = np.round(tone(1.2) * 32768).astype(np.int16)
    sf.write(src, pcm, SR, format="FLAC", subtype="PCM_16")
    first, second = tmp_path / "a.flac", tmp_path / "b.flac"
    params = degrade_file(src, first, kind, seed=7)
    assert degrade_file(src, second, kind, seed=7) == params
    assert first.read_bytes() == second.read_bytes()
    assert not (tmp_path / "a.flac.part").exists()
    info = sf.info(first)
    assert (info.samplerate, info.channels, info.format, info.subtype) == (
        SR,
        1,
        "FLAC",
        "PCM_16",
    )
    assert info.frames == len(pcm)
    json.dumps(params)
    expected, _ = degrade(pcm / 32768.0, SR, kind, np.random.default_rng(7))
    written, _ = sf.read(first, dtype="float32")
    np.testing.assert_allclose(written, expected, atol=1.5 / 32768)
