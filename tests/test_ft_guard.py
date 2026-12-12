"""MCR-Bench leakage guard, on tiny hand-made tables and synthetic audio."""

import librosa
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from lwim.data.mcr_bench import PROMPT_PREFIX, QUESTION_SEPARATOR
from lwim.ft.guard import (
    LeakError,
    assert_no_leak,
    filter_pool,
    fingerprint_file,
    hash_pcm,
    mcr_blocklist,
    near_duplicate,
    pcm_hash,
    suspect_pairs,
)

SR = 16_000


def prompt(task, description, question):
    return PROMPT_PREFIX + description + QUESTION_SEPARATOR[task] + question


def mcr_item(task, audio, faithful, adversarial, irrelevant, question):
    return {
        "task": task,
        "audio": f"audio/{audio}",
        "neutral": question,
        "faithful": prompt(task, faithful, question),
        "adversarial": prompt(task, adversarial, question),
        "irrelevant": prompt(task, irrelevant, question),
    }


def make_items():
    ser_q = "Classify this emotion into one of the following categories: sad or happy."
    vsc_q = "Classify this vocal sound into one of the following categories: Cough or Sniff."
    return pd.DataFrame(
        [
            mcr_item(
                "AQA",
                "Birds&amp;Wind.wav",
                "More than one guy speaks.",
                "Only one guy speaks.",
                "Rain falls nearby, followed by wind blowing by",
                "does only one guy speak? Please answer with yes or no.",
            ),
            mcr_item(
                "SER",
                "dia3_utt1.wav",
                "This audio expresses happy emotion.",
                "This audio expresses sad emotion.",
                "Women speaking followed by phone ringing",
                ser_q,
            ),
            mcr_item(
                "VSC",
                "m0106_0_cough.wav",
                "This audio contains a person making a cough sound.",
                "This audio contains a person making a sniff sound.",
                "Wood is being cracked and split",
                vsc_q,
            ),
        ]
    )


def clotho_row(name, freesound_id, split="train"):
    return {
        "source": "clotho_aqa",
        "task": "AQA",
        "clip_id": name,
        "freesound_id": freesound_id,
        "split": split,
        "audio_path": f"/x/audio_files/{name}",
    }


def meld_row(split, dialogue, utterance, season, episode, start, end):
    clip = f"dia{dialogue}_utt{utterance}"
    return {
        "source": "meld",
        "task": "SER",
        "clip_id": f"{split}/{clip}",
        "split": split,
        "dialogue": dialogue,
        "utterance": utterance,
        "season": season,
        "episode": episode,
        "start": start,
        "end": end,
        "audio_path": f"/x/{split}/{clip}.flac",
    }


def vocalsound_row(name, split="train"):
    return {
        "source": "vocalsound",
        "task": "VSC",
        "clip_id": name,
        "speaker": name.split("_")[0],
        "split": split,
        "audio_path": f"/x/audio_16k/{name}",
    }


def make_sources():
    clotho = pd.DataFrame(
        [
            clotho_row("Birds&amp;Wind.wav", "111", split="test"),
            clotho_row("Birds&Wind.wav", "999"),
            clotho_row("Other name.wav", "111"),
            clotho_row("Free.wav", "555"),
        ]
    )
    meld = pd.DataFrame(
        [
            meld_row("test", 3, 1, 2, 5, 100.0, 103.0),
            meld_row("dev", 3, 1, 7, 1, 10.0, 12.0),
            meld_row("train", 3, 1, 1, 1, 50.0, 52.0),
            meld_row("train", 40, 2, 2, 5, 102.0, 104.0),
            meld_row("train", 41, 0, 2, 5, 103.0, 106.0),
            meld_row("train", 42, 0, 2, 6, 100.0, 103.0),
        ]
    )
    vocalsound = pd.DataFrame(
        [
            vocalsound_row("m0106_0_cough.wav", split="test"),
            vocalsound_row("m0106_3_sniff.wav"),
            vocalsound_row("f0001_0_cough.wav"),
        ]
    )
    return {"clotho_aqa": clotho, "meld": meld, "vocalsound": vocalsound}


@pytest.fixture
def block():
    return mcr_blocklist(make_items(), make_sources())


def removed_reasons(frame, block):
    _, removed = filter_pool(frame, block)
    return dict(zip(removed["clip_id"], removed["reason"]))


def test_meld_name_collision_blocks_test_and_dev(block):
    assert {("test", 3, 1), ("dev", 3, 1)} <= block.meld_keys
    assert ("train", 3, 1) not in block.meld_keys
    reasons = removed_reasons(make_sources()["meld"], block)
    assert reasons["test/dia3_utt1"] == "meld_name"
    assert reasons["dev/dia3_utt1"] == "meld_name"
    assert "train/dia3_utt1" not in reasons


def test_meld_time_overlap_blocks_train_row(block):
    assert block.meld_overlap_clip_ids == {"train/dia40_utt2"}
    allowed, removed = filter_pool(make_sources()["meld"], block)
    reasons = dict(zip(removed["clip_id"], removed["reason"]))
    assert reasons["train/dia40_utt2"] == "meld_overlap"
    # touching the blocked interval at its end, or the same times in another episode, is no overlap
    assert {"train/dia41_utt0", "train/dia42_utt0", "train/dia3_utt1"} <= set(allowed["clip_id"])


def test_vocalsound_blocks_whole_speaker(block):
    assert block.vocalsound_speakers == {"m0106"}
    reasons = removed_reasons(make_sources()["vocalsound"], block)
    assert reasons == {
        "m0106_0_cough.wav": "vocalsound_speaker",
        "m0106_3_sniff.wav": "vocalsound_speaker",
    }


def test_clotho_raw_name_and_freesound_id(block):
    assert block.clotho_names == {"Birds&amp;Wind.wav"}
    assert block.freesound_ids == {"111"}
    allowed, removed = filter_pool(make_sources()["clotho_aqa"], block)
    reasons = dict(zip(removed["clip_id"], removed["reason"]))
    assert reasons == {"Birds&amp;Wind.wav": "clotho_name", "Other name.wav": "freesound_id"}
    # the decoded spelling is another file
    assert set(allowed["clip_id"]) == {"Birds&Wind.wav", "Free.wav"}


def test_clotho_blocks_both_spellings_of_a_renamed_file():
    items = make_items()
    items.loc[0, "audio"] = "audio/souffle_me.tallique.wav"
    sources = make_sources()
    sources["clotho_aqa"].loc[0, "clip_id"] = "souffle_me_tallique.wav"
    sources["clotho_aqa"].loc[0, "audio_path"] = "/x/audio_files/souffle_me.tallique.wav"
    block = mcr_blocklist(items, sources)
    assert block.clotho_names == {"souffle_me.tallique.wav", "souffle_me_tallique.wav"}
    assert block.freesound_ids == {"111"}


def write_signal(path, waveform, samplerate, subtype="PCM_16"):
    sf.write(path, waveform, samplerate, subtype=subtype)
    return str(path)


def test_pcm_hash_survives_reencoding(tmp_path):
    rng = np.random.default_rng(0)
    seconds = 1.5
    t = np.arange(int(seconds * 44_100)) / 44_100
    tone = 0.3 * np.sin(2 * np.pi * 440 * t) * np.hanning(len(t))
    padded = np.concatenate([np.zeros(4410), tone, np.zeros(8820)])
    wav = write_signal(tmp_path / "a.wav", padded, 44_100)
    # the same audio decoded at 16 kHz and stored as 16-bit FLAC, without the silent ends
    decoded, _ = librosa.load(wav, sr=SR, mono=True)
    pcm = np.clip(np.round(decoded * 32768), -32768, 32767).astype(np.int16)
    flac = tmp_path / "a.flac"
    sf.write(flac, pcm, SR, subtype="PCM_16")
    other = write_signal(tmp_path / "b.wav", 0.3 * rng.standard_normal(SR), SR)
    assert pcm_hash(wav) == pcm_hash(str(flac))
    assert pcm_hash(wav) != pcm_hash(other)


def test_pcm_hash_does_not_cut_at_30_seconds(tmp_path):
    rng = np.random.default_rng(1)
    base = 0.2 * rng.standard_normal(31 * SR)
    longer = base.copy()
    longer[-SR // 2 :] = 0.2 * rng.standard_normal(SR // 2)
    a = write_signal(tmp_path / "a.wav", base, SR)
    b = write_signal(tmp_path / "b.wav", longer, SR)
    assert pcm_hash(a) != pcm_hash(b)


def test_near_duplicate_finds_shifted_copy():
    rng = np.random.default_rng(2)
    clip = 0.3 * rng.standard_normal(3 * SR) * np.repeat(rng.random(30), SR // 10)
    shifted = np.concatenate([np.zeros(1234), clip])[: len(clip)]
    noisy = shifted + 0.003 * rng.standard_normal(len(shifted))
    other = 0.3 * rng.standard_normal(3 * SR) * np.repeat(rng.random(30), SR // 10)
    assert near_duplicate(clip, noisy)
    assert not near_duplicate(clip, other)


def test_content_clips_are_removed_as_mcr_audio(block):
    block.content_clips = {("meld", "test/dia9_utt0"), ("vocalsound", "f0001_0_cough.wav")}
    meld = pd.DataFrame(
        [meld_row("test", 9, 0, 3, 3, 1.0, 2.0), meld_row("dev", 9, 0, 3, 3, 1.0, 2.0)]
    )
    pool = pd.concat([meld, make_sources()["vocalsound"]], ignore_index=True)
    allowed, removed = filter_pool(pool, block)
    reasons = dict(zip(removed["clip_id"], removed["reason"]))
    assert reasons["test/dia9_utt0"] == "mcr_audio"
    assert reasons["f0001_0_cough.wav"] == "mcr_audio"
    assert list(allowed["clip_id"]) == ["dev/dia9_utt0"]


def acted_row(source, clip_id, actor):
    return {
        "source": source,
        "task": "SER",
        "clip_id": clip_id,
        "actor": actor,
        "split": "train",
        "audio_path": f"/src/{source}/{clip_id}",
        "label": "happy",
    }


def test_filter_pool_keeps_acted_rows_without_id_rules(block):
    pool = pd.DataFrame(
        [
            acted_row("crema_d", "1001_DFA_HAP_XX.wav", "1001"),
            acted_row("ravdess", "03-01-03-01-01-01-01.wav", "01"),
            acted_row("crema_d", "1002_DFA_HAP_XX.wav", "1002"),
        ]
    )
    allowed, removed = filter_pool(pool, block)
    assert len(allowed) == 3 and removed.empty
    block.content_clips = {("crema_d", "1002_DFA_HAP_XX.wav")}
    allowed, removed = filter_pool(pool, block)
    assert dict(zip(removed["clip_id"], removed["reason"])) == {"1002_DFA_HAP_XX.wav": "mcr_audio"}
    assert len(allowed) == 2


def test_assert_no_leak_reports_description(block):
    allowed, _ = filter_pool(make_sources()["vocalsound"], block)
    allowed = allowed.assign(pcm_hash="h")
    texts = ["This is a fine training text.", "  more THAN one   guy speaks. "]
    with pytest.raises(LeakError) as error:
        assert_no_leak(allowed, block, set(), texts, near_pairs={})
    assert any("more THAN one" in leak for leak in error.value.leaks)
    assert_no_leak(allowed, block, set(), texts[:1], near_pairs={})


def test_assert_no_leak_reports_blocked_rows_and_hashes(block):
    pool = pd.concat([make_sources()["vocalsound"]], ignore_index=True)
    pool["pcm_hash"] = ["h1", "h2", "h3"]
    with pytest.raises(LeakError) as error:
        assert_no_leak(pool, block, set(), [], near_pairs={})
    assert sum("vocalsound_speaker" in leak for leak in error.value.leaks) == 2
    allowed, _ = filter_pool(pool, block)
    with pytest.raises(LeakError) as error:
        assert_no_leak(allowed, block, {"h3"}, [], near_pairs={})
    assert error.value.leaks == ["audio hash of an MCR-Bench wav: vocalsound f0001_0_cough.wav"]
    assert_no_leak(allowed, block, {"h1"}, [], near_pairs={})


def textured_noise(rng, seconds=3):
    return 0.3 * rng.standard_normal(seconds * SR) * np.repeat(rng.random(seconds * 10), SR // 10)


def test_assert_no_leak_rechecks_near_duplicates(block, tmp_path):
    """A clip that is the same audio as an MCR-Bench wav up to a shift and light noise has
    another PCM hash; if it reaches the final pool, the final gate still raises."""
    rng = np.random.default_rng(3)
    mcr_audio = textured_noise(rng)
    copy = np.concatenate([np.zeros(800), mcr_audio])[: len(mcr_audio)]
    copy = copy + 0.003 * rng.standard_normal(len(copy))
    mcr_wav = write_signal(tmp_path / "mcr.wav", mcr_audio, SR)
    copy_wav = write_signal(tmp_path / "copy.wav", copy, SR)
    other_wav = write_signal(tmp_path / "other.wav", textured_noise(rng), SR)
    assert pcm_hash(copy_wav) != pcm_hash(mcr_wav)

    allowed, _ = filter_pool(make_sources()["vocalsound"], block)
    (clip_id,) = allowed["clip_id"]
    leaking = allowed.assign(audio_path=copy_wav, pcm_hash="h")
    clean = allowed.assign(audio_path=other_wav, pcm_hash="h")
    pairs = {("VSC", copy_wav, mcr_wav): 1.0, ("VSC", other_wav, mcr_wav): 1.0}
    with pytest.raises(LeakError) as error:
        assert_no_leak(leaking, block, set(), [], near_pairs=pairs)
    (leak,) = error.value.leaks
    assert leak.startswith("near duplicate of MCR-Bench wav mcr.wav") and clip_id in leak
    # cached fingerprints are used; pairs of clips outside the pool are not compared
    prints = {path: fingerprint_file(path) for path in (mcr_wav, other_wav)}
    assert_no_leak(clean, block, set(), [], near_pairs=pairs, fingerprints=prints)


def test_suspect_pairs_by_length_and_meld_dialogue():
    mcr = pd.DataFrame(
        {
            "task": ["VSC", "VSC", "SER"],
            "audio": ["m.wav", "n.wav", "dia7_utt0.wav"],
            "audio_path": ["/mcr/m.wav", "/mcr/n.wav", "/mcr/dia7_utt0.wav"],
        }
    )
    pool = pd.DataFrame(
        [
            {**vocalsound_row("f0002_0_cough.wav"), "audio_path": "/s/a.wav"},
            {**vocalsound_row("f0003_0_cough.wav"), "audio_path": "/s/b.wav"},
            {**meld_row("test", 7, 3, 1, 1, 0.0, 1.0), "audio_path": "/s/c.wav"},
            {**meld_row("train", 7, 3, 1, 1, 0.0, 1.0), "audio_path": "/s/d.wav"},
        ]
    )
    lengths = {
        "/mcr/m.wav": 16_000,
        "/mcr/n.wav": 40_000,
        "/mcr/dia7_utt0.wav": 1,
        "/s/a.wav": 16_100,
        "/s/b.wav": 20_000,
        "/s/c.wav": 99_999,
        "/s/d.wav": 99_999,
    }
    assert suspect_pairs(pool, mcr, lengths, tolerance=320) == {
        ("VSC", "/s/a.wav", "/mcr/m.wav"): 0.1,
        ("SER", "/s/c.wav", "/mcr/dia7_utt0.wav"): 1.0,
    }


def test_item_descriptions_are_aqa_and_irrelevant_only(block):
    assert block.item_descriptions == {
        "more than one guy speaks.",
        "only one guy speaks.",
        "rain falls nearby, followed by wind blowing by",
        "women speaking followed by phone ringing",
        "wood is being cracked and split",
    }


def load_build_script():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_ft_dataset.py"
    spec = importlib.util.spec_from_file_location("build_ft_dataset", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_ft_dataset"] = module
    spec.loader.exec_module(module)
    return module


def test_layer_b_final_gate_catches_a_near_duplicate(block, tmp_path):
    """The build's final gate recomputes the suspect pairs on the pool it gets, so a clip
    that is an MCR-Bench wav with its gain changed (another PCM hash, the same trimmed
    length) raises even when layer B never flagged it; a clean pool passes."""
    from lwim.ft.guard import decode_trimmed

    build = load_build_script()
    rng = np.random.default_rng(4)
    mcr_audio = textured_noise(rng)
    mcr_wav = write_signal(tmp_path / "f9999_0_cough.wav", mcr_audio, SR)
    copy_wav = write_signal(tmp_path / "copy.wav", 0.7 * mcr_audio, SR)
    other_wav = write_signal(tmp_path / "other.wav", textured_noise(rng, seconds=4), SR)
    paths = [mcr_wav, copy_wav, other_wav]
    pcm = {path: decode_trimmed(path) for path in paths}
    hashes = {path: hash_pcm(pcm[path]) for path in paths}
    assert hashes[copy_wav] != hashes[mcr_wav]
    mcr = pd.DataFrame({"task": ["VSC"], "audio": ["f9999_0_cough.wav"], "audio_path": [mcr_wav]})
    layer_b = build.LayerB(
        hashes=hashes,
        mcr_hashes={hashes[mcr_wav]},
        lengths={path: len(samples) for path, samples in pcm.items()},
        fingerprints={},
        mcr=mcr,
        tolerance=int(0.02 * SR),
    )
    allowed, _ = filter_pool(make_sources()["vocalsound"], block)
    with pytest.raises(LeakError) as error:
        layer_b.final_gate(allowed.assign(audio_path=copy_wav), block, ["A fine text."])
    assert [leak.split(" (")[0] for leak in error.value.leaks] == [
        "near duplicate of MCR-Bench wav f9999_0_cough.wav"
    ]
    layer_b.final_gate(allowed.assign(audio_path=other_wav), block, ["A fine text."])
