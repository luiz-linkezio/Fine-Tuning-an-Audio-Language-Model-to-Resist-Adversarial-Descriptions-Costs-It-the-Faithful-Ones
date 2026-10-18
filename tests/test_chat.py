"""Tests for the pure helpers of `scripts/chat.py`: message building, history rollback, command
parsing and audio loading. Nothing here loads the model or the processor.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "chat.py"
spec = importlib.util.spec_from_file_location("chat", SCRIPT)
chat = importlib.util.module_from_spec(spec)
sys.modules["chat"] = chat  # dataclasses look the module up here
spec.loader.exec_module(chat)


def make_clip(name, seconds=1.0):
    waveform = np.zeros(int(seconds * chat.SAMPLING_RATE), dtype=np.float32)
    return chat.Clip(path=Path(name), waveform=waveform, seconds=seconds)


def test_conversation_without_system_uses_template_default():
    conversation = chat.Conversation()
    assert conversation.messages == []


def test_user_turn_puts_audio_before_text():
    conversation = chat.Conversation(system="Be brief.")
    conversation.add_user("What is this?", [make_clip("a.wav"), make_clip("b.wav")])
    assert conversation.messages[0] == {"role": "system", "content": "Be brief."}
    content = conversation.messages[1]["content"]
    assert [part["type"] for part in content] == ["audio", "audio", "text"]
    assert content[-1]["text"] == "What is this?"
    assert len(conversation.waveforms) == 2


def test_waveforms_follow_message_order_across_turns():
    conversation = chat.Conversation()
    first, second = make_clip("a.wav", 1.0), make_clip("b.wav", 2.0)
    conversation.add_user("one", [first])
    conversation.add_assistant("ok")
    conversation.add_user("two", [second])
    assert [w.size for w in conversation.waveforms] == [first.waveform.size, second.waveform.size]
    assert [m["role"] for m in conversation.messages] == ["user", "assistant", "user"]


def test_drop_last_user_removes_its_audio_only():
    conversation = chat.Conversation()
    conversation.add_user("one", [make_clip("a.wav")])
    conversation.add_assistant("ok")
    conversation.add_user("two", [make_clip("b.wav"), make_clip("c.wav")])
    conversation.drop_last_user()
    assert len(conversation.messages) == 2
    assert len(conversation.waveforms) == 1
    conversation.add_user("three")
    conversation.drop_last_user()
    assert len(conversation.waveforms) == 1


def test_reset_keeps_system_prompt():
    conversation = chat.Conversation(system="S")
    conversation.add_user("hi", [make_clip("a.wav")])
    conversation.reset()
    assert conversation.messages == [{"role": "system", "content": "S"}]
    assert conversation.waveforms == []


def test_parse_command():
    assert chat.parse_command("hello /audio") is None
    assert chat.parse_command("/RESET") == ("reset", [])
    assert chat.parse_command('/audio "my clip.wav" b.mp3') == ("audio", ["my clip.wav", "b.mp3"])
    with pytest.raises(chat.ChatError):
        chat.parse_command('/audio "unclosed')


def test_load_audio_resamples_to_16k(tmp_path):
    path = tmp_path / "tone.wav"
    rate = 8000
    t = np.arange(2 * rate) / rate
    sf.write(path, 0.1 * np.sin(2 * np.pi * 440 * t), rate)
    clip = chat.load_audio(path)
    assert clip.waveform.dtype == np.float32
    assert clip.waveform.size == 2 * chat.SAMPLING_RATE
    assert clip.seconds == pytest.approx(2.0)
    assert "truncated" not in chat.describe_clip(clip)


def test_load_audio_downmixes_and_truncates_long_clips(tmp_path):
    path = tmp_path / "long.flac"
    seconds = 31
    sf.write(path, np.zeros((seconds * chat.SAMPLING_RATE, 2)), chat.SAMPLING_RATE)
    clip = chat.load_audio(path)
    assert clip.waveform.ndim == 1
    assert clip.waveform.size == int(chat.MAX_AUDIO_SECONDS * chat.SAMPLING_RATE)
    assert clip.seconds == pytest.approx(seconds)
    assert "truncated" in chat.describe_clip(clip)


def test_load_audio_errors(tmp_path):
    with pytest.raises(chat.ChatError, match="not found"):
        chat.load_audio(tmp_path / "missing.wav")
    bad = tmp_path / "bad.wav"
    bad.write_text("not audio")
    with pytest.raises(chat.ChatError, match="could not read"):
        chat.load_audio(bad)


def test_greedy_unsets_sampling():
    args = chat.parse_args(["--greedy", "--max-new-tokens", "8"])
    kwargs = chat.generation_kwargs(args)
    assert kwargs["do_sample"] is False and kwargs["max_new_tokens"] == 8
    assert chat.generation_kwargs(chat.parse_args([])) == {"max_new_tokens": 512}
