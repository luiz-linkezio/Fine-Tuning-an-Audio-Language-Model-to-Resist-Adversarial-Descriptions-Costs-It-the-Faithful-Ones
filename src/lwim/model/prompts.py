"""Prompt construction.

Wraps the MCR-Bench prompt text and the audio in the processor's chat template (ChatML,
with the default system prompt, the audio placed before the text in the user turn), exactly
as `build_inputs` in Section 4 of `notebooks/reproduction.ipynb`. Without audio (run R3)
the user turn holds only the text.
"""

from lwim.data.mcr_bench import MAX_AUDIO_SECONDS, SAMPLING_RATE


def expected_audio_tokens(n_samples):
    """How many audio tokens the processor creates for a 16 kHz waveform of n_samples."""
    n_samples = min(n_samples, int(MAX_AUDIO_SECONDS * SAMPLING_RATE))  # cut at 30 s
    mel_frames = -(-n_samples // 160)  # one mel frame per 10 ms, rounded up
    after_convolution = (mel_frames - 1) // 2 + 1  # the stride-2 convolution of the encoder
    return (after_convolution - 2) // 2 + 1  # the pooling layer of the encoder halves it again


def build_inputs(processor, text, audio=None):
    """The chat prompt, its tensors and its number of audio tokens (0 without audio)."""
    content = [{"type": "text", "text": text}]
    if audio is not None:
        content.insert(0, {"type": "audio"})
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if audio is None:
        inputs = processor(text=prompt, return_tensors="pt")
    else:
        # The keyword is `audio`; `audios` is silently ignored by this version of transformers.
        inputs = processor(
            text=prompt, audio=audio, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        )
    n_audio_tokens = int((inputs["input_ids"] == processor.audio_token_id).sum())
    if audio is None:
        assert n_audio_tokens == 0 and "input_features" not in inputs
    else:
        assert "input_features" in inputs, "the audio did not reach the processor"
        assert n_audio_tokens == expected_audio_tokens(len(audio)) >= 1, (
            n_audio_tokens,
            len(audio),
        )
    return prompt, inputs, n_audio_tokens
