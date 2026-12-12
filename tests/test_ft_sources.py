"""Loaders of the fine-tuning sources, on tiny hand-made files (no download needed)."""

import json

import pandas as pd
import pytest

from lwim.ft.sources import (
    MELD_LABELS,
    VOCALSOUND_LABELS,
    load_audiocaps_captions,
    load_clotho_aqa,
    load_crema_d,
    load_meld,
    load_ravdess,
    load_vocalsound,
    load_vocalsound_unlisted,
)


def write_clotho(root, split, rows):
    frame = pd.DataFrame(rows, columns=["file_name", "QuestionText", "answer", "confidence"])
    frame.to_csv(root / f"clotho_aqa_{split}.csv", index=False)


def write_clotho_metadata(root, rows):
    frame = pd.DataFrame(rows, columns=["file_name", "keywords", "sound_link", "license"])
    frame.to_csv(root / "clotho_aqa_metadata.csv")


def make_clotho(root):
    write_clotho(
        root,
        "train",
        [
            ("a.wav", "Is it loud?", "yes", "yes"),
            ("a.wav", "Is it loud?", "Yes", "maybe"),
            ("a.wav", "Is it loud?", "no", "yes"),
            ("a.wav", "How many birds?", "two", "yes"),
            ("a.wav", "How many birds?", "two", "yes"),
            ("a.wav", "How many birds?", "three", "yes"),
            ("a.wav", "Is it quiet?", "No", "yes"),
            ("a.wav", "Is it quiet?", "no", "yes"),
            ("a.wav", "Is it quiet?", "no", "yes"),
            ("a.wav", "Is it water?", "yes", "yes"),
            ("a.wav", "Is it water?", "water", "yes"),
            ("a.wav", "Is it water?", "yes", "yes"),
            ("Birds&amp;Wind.wav", "Is there wind?", "yes", "yes"),
            ("Birds&amp;Wind.wav", "Is there wind?", "yes", "yes"),
            ("Birds&amp;Wind.wav", "Is there wind?", "yes", "yes"),
        ],
    )
    write_clotho(root, "val", [("b.wav", "Is it dark?", "no", "yes")] * 3)
    write_clotho(root, "test", [("c.wav", "Is it fast?", "yes", "yes")] * 3)
    write_clotho_metadata(
        root,
        [
            ("a.wav", "x", "https://freesound.org/people/someone/sounds/111", "cc0"),
            ("Birds&amp;Wind.wav", "x", "", "by"),
            ("b.wav", "x", "https://freesound.org/people/other/sounds/222", "by-nc"),
            ("c.wav", "x", "https://freesound.org/people/third/sounds/333", "sampling"),
        ],
    )


def test_clotho_majority_and_raw_names(tmp_path):
    make_clotho(tmp_path)
    frame = load_clotho_aqa(tmp_path)
    by_question = frame.set_index("question")
    # yes, Yes, no: majority yes, not unanimous
    assert by_question.loc["Is it loud?", "label"] == "yes"
    assert not by_question.loc["Is it loud?", "unanimous"]
    # No, no, no: unanimous no
    assert by_question.loc["Is it quiet?", "label"] == "no"
    assert by_question.loc["Is it quiet?", "unanimous"]
    # a question with a non yes/no answer ("two", "water") is not an AQA yes/no question
    assert "How many birds?" not in by_question.index
    assert "Is it water?" not in by_question.index
    # the HTML entity of the file name stays raw
    assert "Birds&amp;Wind.wav" in set(frame["clip_id"])
    assert not any("Birds&Wind" in name for name in frame["clip_id"])


def test_clotho_columns_ids_and_splits(tmp_path):
    make_clotho(tmp_path)
    frame = load_clotho_aqa(tmp_path)
    assert set(frame["split"]) == {"train", "val", "test"}  # every split, not only train
    assert (frame["source"] == "clotho_aqa").all() and (frame["task"] == "AQA").all()
    row = frame[frame["clip_id"] == "a.wav"].iloc[0]
    assert row["freesound_id"] == "111"
    assert row["audio_license"] == "cc0"
    assert row["audio_path"].endswith("a.wav")
    # a missing sound_link gives a null id, not the string "nan"
    assert pd.isna(frame[frame["clip_id"] == "Birds&amp;Wind.wav"].iloc[0]["freesound_id"])


def test_clotho_metadata_name_with_sanitised_punctuation(tmp_path):
    # the real metadata spells "18.44" as "18_44"; the CSV and the zip keep the dot
    write_clotho(tmp_path, "train", [("Geese 18.44.wav", "Are there geese?", "yes", "yes")] * 3)
    write_clotho(tmp_path, "val", [])
    write_clotho(tmp_path, "test", [])
    write_clotho_metadata(
        tmp_path, [("Geese 18_44.wav", "x", "https://freesound.org/people/a/sounds/7", "by")]
    )
    (tmp_path / "audio_files").mkdir()
    (tmp_path / "audio_files" / "Geese 18.44.wav").write_bytes(b"RIFF")
    row = load_clotho_aqa(tmp_path).iloc[0]
    assert row["audio_path"].endswith("audio_files/Geese 18.44.wav")
    assert row["clip_id"] == "Geese 18.44.wav"  # the CSV spelling stays the clip id
    assert row["freesound_id"] == "7" and row["audio_license"] == "by"

    write_clotho_metadata(tmp_path, [("Other.wav", "x", "", "by")])
    with pytest.raises(ValueError, match="metadata"):
        load_clotho_aqa(tmp_path)


def test_clotho_audio_file_with_other_punctuation(tmp_path):
    # the zip has "me.tallique" where the CSVs have "me_tallique"
    write_clotho(tmp_path, "train", [("souffle_me_tallique.wav", "Is it windy?", "yes", "yes")] * 3)
    write_clotho(tmp_path, "val", [])
    write_clotho(tmp_path, "test", [])
    write_clotho_metadata(tmp_path, [("souffle_me_tallique.wav", "x", "", "by")])
    (tmp_path / "audio_files").mkdir()
    (tmp_path / "audio_files" / "souffle_me.tallique.wav").write_bytes(b"RIFF")
    row = load_clotho_aqa(tmp_path).iloc[0]
    assert row["clip_id"] == "souffle_me_tallique.wav"
    assert row["audio_path"].endswith("audio_files/souffle_me.tallique.wav")


def test_clotho_tie_has_no_consensus(tmp_path):
    write_clotho(
        tmp_path,
        "train",
        [
            ("a.wav", "Is it loud?", "yes", "yes"),
            ("a.wav", "Is it loud?", "no", "yes"),
        ],
    )
    write_clotho(tmp_path, "val", [])
    write_clotho(tmp_path, "test", [])
    write_clotho_metadata(tmp_path, [("a.wav", "x", "", "cc0")])
    with pytest.raises(ValueError, match="consensus"):
        load_clotho_aqa(tmp_path)


MELD_HEADER = "Sr No.,Utterance,Speaker,Emotion,Sentiment,Dialogue_ID,Utterance_ID,Season,Episode,StartTime,EndTime\n"


def make_meld(root, emotion="joy"):
    (root / "csv").mkdir(parents=True)
    rows = {
        "train": f'1,"Hi, there.",Joey,{emotion},positive,0,0,8,21,"00:16:16,059","00:16:21,731"\n'
        '2,No way.,Ross,surprise,negative,0,1,8,21,"00:16:21,940","00:16:23,442"\n',
        "dev": '1,Fine.,Rachel,neutral,neutral,3,1,2,5,"00:01:00,500","00:01:02,000"\n',
        "test": '1,Stop it!,Monica,anger,negative,3,1,4,6,"00:02:00,000","00:02:01,250"\n',
    }
    for split, body in rows.items():
        (root / "csv" / f"{split}_sent_emo.csv").write_text(MELD_HEADER + body)


def test_meld_label_map_and_unknown_label_fails(tmp_path):
    make_meld(tmp_path)
    frame = load_meld(tmp_path)
    assert list(frame["label"]) == ["happy", "surprised", "neutral", "angry"]
    assert set(frame["split"]) == {"train", "dev", "test"}
    first = frame.iloc[0]
    assert first["clip_id"] == "train/dia0_utt0"
    assert (first["dialogue"], first["utterance"], first["season"], first["episode"]) == (
        0,
        0,
        8,
        21,
    )
    assert first["transcript"] == "Hi, there."
    assert first["start"] == pytest.approx(16 * 60 + 16.059)
    assert first["end"] == pytest.approx(16 * 60 + 21.731)
    assert first["audio_path"].endswith(
        "audio/train/train/dia0_utt0.flac"
    )  # the tar nests the split twice
    assert (frame["source"] == "meld").all() and (frame["task"] == "SER").all()
    # the same diaX_uttY in two splits stays two rows with two clip ids
    assert {"dev/dia3_utt1", "test/dia3_utt1"} <= set(frame["clip_id"])
    assert set(MELD_LABELS.values()) == {
        "happy",
        "sad",
        "fearful",
        "angry",
        "surprised",
        "disgusted",
        "neutral",
    }

    other = tmp_path / "other"
    make_meld(other, emotion="boredom")
    with pytest.raises(ValueError, match="boredom"):
        load_meld(other)


def write_vocalsound(root, listed, unlisted):
    (root / "datafiles").mkdir(parents=True)
    audio = root / "audio_16k"
    audio.mkdir()
    for split, names in listed.items():
        entries = [{"wav": f"/original/location/audio_16k/{n}", "labels": "/m/x"} for n in names]
        (root / "datafiles" / f"{split}.json").write_text(json.dumps({"data": entries}))
    for name in [n for names in listed.values() for n in names] + unlisted:
        (audio / name).write_bytes(b"RIFF")


def test_vocalsound_split_files_only(tmp_path):
    write_vocalsound(
        tmp_path,
        {
            "tr": ["f0003_0_cough.wav", "m0106_1_throatclearing.wav"],
            "val": ["o0001_0_sniff.wav"],
            "te": ["f0004_0_laughter.wav"],
        },
        unlisted=["m9999_0_sneeze.wav"],
    )
    frame = load_vocalsound(tmp_path)
    assert set(frame["split"]) == {"train", "val", "test"}
    assert "m9999_0_sneeze.wav" not in set(frame["clip_id"])
    first = frame[frame["clip_id"] == "m0106_1_throatclearing.wav"].iloc[0]
    assert first["speaker"] == "m0106"
    assert first["label"] == "Throat clearing"
    assert first["audio_path"].endswith("audio_16k/m0106_1_throatclearing.wav")
    assert (frame["source"] == "vocalsound").all() and (frame["task"] == "VSC").all()

    unlisted = load_vocalsound_unlisted(tmp_path)
    assert list(unlisted["clip_id"]) == ["m9999_0_sneeze.wav"]
    assert list(unlisted.columns) == list(frame.columns)
    assert (unlisted["split"] == "unlisted").all()
    assert unlisted.iloc[0]["speaker"] == "m9999" and unlisted.iloc[0]["label"] == "Sneeze"
    assert set(VOCALSOUND_LABELS.values()) == {
        "Laughter",
        "Sigh",
        "Cough",
        "Throat clearing",
        "Sneeze",
        "Sniff",
    }


def test_vocalsound_unknown_suffix_fails(tmp_path):
    write_vocalsound(tmp_path, {"tr": ["f0003_0_yawn.wav"], "val": [], "te": []}, unlisted=[])
    with pytest.raises(ValueError, match="yawn"):
        load_vocalsound(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    write_vocalsound(other, {"tr": [], "val": [], "te": []}, unlisted=["f0003_0_burp.wav"])
    with pytest.raises(ValueError, match="burp"):
        load_vocalsound_unlisted(other)


def test_audiocaps_captions_from_all_splits(tmp_path):
    for split, caption in {
        "train": "A dog barks",
        "val": "Rain falls",
        "test": "A man speaks",
    }.items():
        pd.DataFrame(
            {"audiocap_id": [1], "youtube_id": ["x"], "start_time": [0], "caption": [caption]}
        ).to_csv(tmp_path / f"{split}.csv", index=False)
    captions = load_audiocaps_captions(tmp_path)
    assert sorted(captions) == ["A dog barks", "A man speaks", "Rain falls"]


def test_load_ravdess_drops_calm_and_maps_labels(tmp_path):
    actor = tmp_path / "Audio_Speech_Actors_01-24" / "Actor_07"
    actor.mkdir(parents=True)
    for name in (
        "03-01-02-01-01-01-07.wav",
        "03-01-08-02-02-01-07.wav",
        "03-01-07-01-01-02-07.wav",
    ):
        (actor / name).touch()
    rows = load_ravdess(tmp_path)
    assert sorted(rows["label"]) == ["disgusted", "surprised"]
    assert set(rows["actor"]) == {"07"} and set(rows["source"]) == {"ravdess"}
    assert set(rows["task"]) == {"SER"} and set(rows["split"]) == {"train"}
    assert sorted(rows["clip_id"]) == ["03-01-07-01-01-02-07.wav", "03-01-08-02-02-01-07.wav"]
    assert all(path.endswith(clip) for path, clip in zip(rows["audio_path"], rows["clip_id"]))


def test_load_ravdess_ignores_other_modalities(tmp_path):
    actor = tmp_path / "Audio_Speech_Actors_01-24" / "Actor_01"
    actor.mkdir(parents=True)
    for name in (
        "03-02-03-01-01-01-01.wav",
        "01-01-03-01-01-01-01.wav",
        "03-01-03-01-01-01-01.wav",
    ):
        (actor / name).touch()
    assert list(load_ravdess(tmp_path)["clip_id"]) == ["03-01-03-01-01-01-01.wav"]


def test_load_crema_d_maps_labels(tmp_path):
    (tmp_path / "AudioWAV").mkdir()
    for name in ("1001_DFA_ANG_XX.wav", "1091_IEO_HAP_HI.wav"):
        (tmp_path / "AudioWAV" / name).touch()
    rows = load_crema_d(tmp_path).sort_values("clip_id")
    assert list(rows["label"]) == ["angry", "happy"] and list(rows["actor"]) == ["1001", "1091"]
    assert set(rows["source"]) == {"crema_d"} and set(rows["task"]) == {"SER"}
    assert set(rows["split"]) == {"train"}


def test_load_crema_d_unknown_emotion_fails(tmp_path):
    (tmp_path / "AudioWAV").mkdir()
    (tmp_path / "AudioWAV" / "1001_DFA_XXX_XX.wav").touch()
    with pytest.raises(ValueError, match="XXX"):
        load_crema_d(tmp_path)


def test_acted_label_maps_use_the_ser_spellings():
    from lwim.data.mcr_bench import ANSWERS
    from lwim.ft.sources import ACTED_SOURCES, CREMA_D_LABELS, RAVDESS_LABELS

    assert ACTED_SOURCES == ("crema_d", "ravdess")
    assert set(CREMA_D_LABELS.values()) <= set(ANSWERS["SER"])
    assert set(RAVDESS_LABELS.values()) <= set(ANSWERS["SER"])
