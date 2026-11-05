"""Tests for `lwim.data.meld_check`: the SER items whose label disagrees with MELD test."""

import json

import pytest

from lwim.data import meld_check
from lwim.data.mcr_bench import default_root

CSV_HEADER = "Sr No.,Utterance,Speaker,Emotion,Sentiment,Dialogue_ID,Utterance_ID\n"


def write_csv(path, rows):
    lines = [
        f'{i},"Hi, there.",Ross,{emotion},neutral,{d},{u}' for i, (d, u, emotion) in enumerate(rows)
    ]
    path.write_text(CSV_HEADER + "\n".join(lines) + "\n")


def test_suspect_items_disagree_with_meld_test(tmp_path):
    root, csv_dir = tmp_path / "mcr", tmp_path / "csv"
    (root / "SER").mkdir(parents=True)
    csv_dir.mkdir()
    items = [
        ("audio/dia0_utt0.wav", "happy"),  # test joy: kept
        ("audio/dia0_utt1.wav", "angry"),  # test sadness, dev anger: suspect
        ("audio/dia0_utt1.wav", "sad"),  # the same file with the test label: kept
        ("audio/dia5_utt2.wav", "neutral"),  # no test row: suspect
        ("audio/dia1_utt0.wav", "fearful"),  # test surprise, dev disgust: suspect
    ]
    (root / "SER" / "SER.json").write_text(
        json.dumps([{"audio": audio, "gt": gt} for audio, gt in items])
    )
    write_csv(
        csv_dir / "test_sent_emo.csv",
        [(0, 0, "joy"), (0, 1, "sadness"), (1, 0, "surprise")],
    )
    write_csv(csv_dir / "dev_sent_emo.csv", [(0, 1, "anger"), (5, 2, "neutral"), (1, 0, "disgust")])

    suspect = meld_check.suspect_item_ids(root=root, csv_dir=csv_dir)
    assert suspect == ["SER-0001", "SER-0003", "SER-0004"]
    assert meld_check.meld_labels("dev", csv_dir)[(0, 1)] == "angry"
    assert meld_check.audio_key("audio/dia279_utt12.wav") == (279, 12)
    with pytest.raises(ValueError):
        meld_check.audio_key("audio/Ses01F_impro01.wav")
    with pytest.raises(FileNotFoundError, match="MELD_CSV_DIR"):
        meld_check.meld_labels("test", tmp_path)


REAL_CSV = meld_check.default_csv_dir() / "test_sent_emo.csv"
REAL_SER = default_root() / "SER" / "SER.json"


@pytest.mark.skipif(
    not (REAL_CSV.exists() and REAL_SER.exists()), reason="MELD CSVs or MCR-Bench not on disk"
)
def test_real_data_flags_the_154_dev_only_items():
    """The count of `docs/dados-mcr-bench.md` (Section 5.1): 154 labels match only MELD dev."""
    suspect = meld_check.suspect_item_ids()
    assert len(suspect) == 154
    dev = meld_check.meld_labels("dev")
    items = meld_check.load_task("SER").set_index("item_id")
    assert all(
        dev.get(meld_check.audio_key(items.at[i, "audio"])) == items.at[i, "gt"] for i in suspect
    )
