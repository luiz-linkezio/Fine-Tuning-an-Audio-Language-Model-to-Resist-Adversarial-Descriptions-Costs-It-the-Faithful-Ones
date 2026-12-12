"""Talk to Qwen2-Audio-7B-Instruct the way a normal user would: text plus optional audio.

One-shot mode prints the answer and exits. Without `--text`, the script opens a multi-turn
chat that keeps the conversation history (type /help inside it for the commands).

Decoding follows the checkpoint's generation config by default (sampling with temperature
0.7, top-k 20, top-p 0.5, repetition penalty 1.1), which is what a normal user gets.
`--greedy` turns sampling off for deterministic answers.

Usage:
    python scripts/chat.py --text "What is happening in this clip?" --audio clip.wav
    python scripts/chat.py --text "Compare the two clips." --audio a.wav --audio b.flac
    python scripts/chat.py --precision bf16 --greedy --text "Is the speaker angry?" --audio x.mp3
    python scripts/chat.py --audio clip.wav            # chat, the clip goes with the first message
    python scripts/chat.py --system "Answer in one word." --max-new-tokens 32
"""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Same model and revision as src/lwim/model/loader.py.
MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"
REVISION = "0a095220c30b7b31434169c3086508ef3ea5bf0a"
SAMPLING_RATE = 16000  # the processor's sampling rate
MAX_AUDIO_SECONDS = 30.0  # the Whisper encoder window; the processor cuts longer clips

# The precision options of the reproduction notebook (notebooks/reproduction.ipynb).
PRECISIONS = {
    "bf16": "bf16 weights as published (GPU with 24 GB or more)",
    "4bit": "NF4 4-bit audio encoder, projector and language model",
    "4bit-audio-bf16": "NF4 4-bit language model, audio path kept in bf16",
}

HELP = """Commands:
  /audio <path> [<path> ...]  attach audio to the next message (quote paths with spaces)
  /reset                      clear the conversation history and pending audio
  /help                       show this help
  /quit                       leave (Ctrl-D also works; Ctrl-C stops an answer being generated)
Anything else is sent to the model as your message."""


class ChatError(Exception):
    """A problem the user can fix (bad path, unreadable file, unknown command)."""


@dataclass
class Clip:
    path: Path
    waveform: np.ndarray  # mono float32 at SAMPLING_RATE, at most MAX_AUDIO_SECONDS long
    seconds: float  # duration of the file before truncation


@dataclass
class Conversation:
    """The chat messages in the processor's format and the waveforms in the order they appear."""

    system: str | None = None
    messages: list[dict] = field(default_factory=list)
    waveforms: list[np.ndarray] = field(default_factory=list)

    def __post_init__(self):
        self.reset()

    def reset(self):
        # Without a system message the chat template adds "You are a helpful assistant."
        self.messages = [{"role": "system", "content": self.system}] if self.system else []
        self.waveforms = []

    def add_user(self, text: str, clips: list[Clip] = ()):
        # Audio first, then the text, as in the model card and the project's prompts.
        content = [{"type": "audio", "audio_url": str(clip.path)} for clip in clips]
        content.append({"type": "text", "text": text})
        self.messages.append({"role": "user", "content": content})
        self.waveforms.extend(clip.waveform for clip in clips)

    def add_assistant(self, text: str):
        self.messages.append({"role": "assistant", "content": text})

    def drop_last_user(self):
        """Undo the last add_user, for a turn whose answer failed or was interrupted."""
        message = self.messages.pop()
        assert message["role"] == "user", message
        n_clips = sum(part["type"] == "audio" for part in message["content"])
        if n_clips:
            del self.waveforms[-n_clips:]


def load_audio(path: str | Path) -> Clip:
    """Read any file librosa can decode, as mono 16 kHz, cut at 30 s."""
    import librosa

    path = Path(path).expanduser()
    if not path.is_file():
        raise ChatError(f"audio file not found: {path}")
    try:
        waveform, _ = librosa.load(path, sr=SAMPLING_RATE, mono=True)
    except Exception as error:  # librosa raises several types for unreadable files
        raise ChatError(f"could not read audio file {path}: {error}") from error
    if waveform.size == 0:
        raise ChatError(f"audio file is empty: {path}")
    seconds = waveform.size / SAMPLING_RATE
    max_samples = int(MAX_AUDIO_SECONDS * SAMPLING_RATE)
    return Clip(path=path, waveform=waveform[:max_samples].astype(np.float32), seconds=seconds)


def describe_clip(clip: Clip) -> str:
    note = ""
    if clip.seconds > MAX_AUDIO_SECONDS:
        note = f", truncated to the first {MAX_AUDIO_SECONDS:.0f} s (Whisper encoder window)"
    return f"{clip.path.name}: {clip.seconds:.1f} s{note}"


def parse_command(line: str) -> tuple[str, list[str]] | None:
    """`/name arg ...` as (name, args); None when the line is a message for the model."""
    if not line.startswith("/"):
        return None
    try:
        parts = shlex.split(line)
    except ValueError as error:
        raise ChatError(f"could not parse command: {error}") from error
    return parts[0][1:].lower(), parts[1:]


def build_inputs(processor, conversation: Conversation):
    """The chat template applied to the whole history, and the processor's tensors."""
    prompt = processor.apply_chat_template(
        conversation.messages, tokenize=False, add_generation_prompt=True
    )
    audio = conversation.waveforms or None
    # The keyword is `audio`; the older `audios` is ignored silently by recent versions.
    inputs = processor(text=prompt, audio=audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    if audio is not None and "input_features" not in inputs:
        raise RuntimeError("the audio did not reach the processor")
    return inputs


def info(message: str):
    """Status lines go to stderr, so stdout holds only the model's answers."""
    print(message, file=sys.stderr, flush=True)


def pick_device(precision: str):
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if precision != "bf16":
        raise ChatError(
            f"--precision {precision} needs a CUDA GPU (bitsandbytes). "
            "Use --precision bf16 to run on the CPU."
        )
    info("warning: CUDA is not available; running on the CPU, which is very slow.")
    return torch.device("cpu")


def describe_device(device) -> str:
    import torch

    if device.type != "cuda":
        return str(device)
    free, total = torch.cuda.mem_get_info(device)
    name = torch.cuda.get_device_name(device)
    return f"{device} ({name}, {free / 2**30:.1f} of {total / 2**30:.1f} GiB free)"


def load_model(precision: str, device):
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    kwargs = {"revision": REVISION, "dtype": torch.bfloat16, "device_map": {"": str(device)}}
    if precision != "bf16":
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise ChatError("4-bit precision needs bitsandbytes: uv sync --extra local") from error
        from transformers import BitsAndBytesConfig

        # Same settings as four_bit_config in the reproduction notebook.
        keep_in_bf16 = None  # library default: only lm_head stays unquantized
        if precision == "4bit-audio-bf16":
            keep_in_bf16 = ["model.audio_tower", "model.multi_modal_projector", "lm_head"]
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=keep_in_bf16,
        )
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(MODEL_ID, **kwargs).eval()
    return model, processor


def generation_kwargs(args) -> dict:
    """Overrides on top of the checkpoint's generation config."""
    kwargs = {"max_new_tokens": args.max_new_tokens}
    if args.greedy:
        # Unset the sampling knobs so transformers does not warn that they are ignored.
        # The checkpoint's repetition penalty (1.1) stays; it is deterministic too.
        kwargs.update(do_sample=False, temperature=None, top_k=None, top_p=None)
    return kwargs


def answer(model, processor, conversation: Conversation, gen_kwargs: dict) -> str:
    """Generate the next assistant turn, streaming it to stdout, and return its text."""
    import torch
    from transformers import TextStreamer

    # The audio encoder casts input_features to its own dtype.
    inputs = build_inputs(processor, conversation).to(model.device)
    streamer = TextStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs, streamer=streamer)
    new_ids = out[0, inputs["input_ids"].shape[1] :]
    return processor.tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def load_clips(paths: list[str]) -> list[Clip]:
    clips = [load_audio(path) for path in paths]
    for clip in clips:
        info(f"[audio] {describe_clip(clip)}")
    return clips


def run_turn(model, processor, conversation, text, clips, gen_kwargs) -> bool:
    """One user turn. On failure or Ctrl-C the turn is removed from the history."""
    conversation.add_user(text, clips)
    try:
        reply = answer(model, processor, conversation, gen_kwargs)
    except KeyboardInterrupt:
        print(file=sys.stdout, flush=True)
        info("[interrupted; this turn was discarded]")
        conversation.drop_last_user()
        return False
    except Exception:
        conversation.drop_last_user()
        raise
    conversation.add_assistant(reply)
    return True


def interactive(model, processor, conversation, pending: list[Clip], gen_kwargs):
    try:
        import readline  # noqa: F401  (line editing and history in input())
    except ImportError:
        pass
    info("Type a message, or /help for commands. Ctrl-D or /quit to leave.")
    while True:
        prompt = f"\nyou [{len(pending)} audio]> " if pending else "\nyou> "
        try:
            line = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        try:
            command = parse_command(line)
            if command is None:
                print("model> ", end="", flush=True)
                if run_turn(model, processor, conversation, line, pending, gen_kwargs):
                    pending = []
                continue
            name, cmd_args = command
            if name in ("quit", "exit", "q"):
                return
            if name == "help":
                info(HELP)
            elif name == "reset":
                conversation.reset()
                pending = []
                info("[history cleared]")
            elif name == "audio":
                if not cmd_args:
                    raise ChatError("usage: /audio <path> [<path> ...]")
                pending = pending + load_clips(cmd_args)
            else:
                raise ChatError(f"unknown command /{name}; type /help")
        except ChatError as error:
            info(f"error: {error}")
        # Keep the chat alive after e.g. CUDA out of memory; run_turn rolled the turn back.
        except Exception as error:  # noqa: BLE001
            info(f"error during generation ({type(error).__name__}): {error}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Chat with Qwen2-Audio-7B-Instruct using text and optional audio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Precision options:\n"
        + "\n".join(f"  {name:16} {text}" for name, text in PRECISIONS.items())
        + "\n\n"
        + HELP,
    )
    parser.add_argument("--text", help="message for one-shot mode; omit it to open a chat")
    parser.add_argument(
        "--audio",
        action="append",
        default=[],
        metavar="PATH",
        help="audio file (any format librosa reads); repeat for several clips",
    )
    parser.add_argument(
        "--precision",
        choices=list(PRECISIONS),
        default="4bit-audio-bf16",
        help="weights precision (default: %(default)s; see below)",
    )
    parser.add_argument("--system", help="system prompt (default: the chat template's own)")
    parser.add_argument(
        "--max-new-tokens", type=int, default=512, help="answer length cap (default: %(default)s)"
    )
    parser.add_argument(
        "--greedy", action="store_true", help="deterministic decoding (no sampling)"
    )
    parser.add_argument("--seed", type=int, help="random seed, for repeatable sampling")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.text is not None and not args.text.strip():
        parser.error("--text is empty")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        clips = load_clips(args.audio)  # check the files before the slow model load
        device = pick_device(args.precision)
        info(f"model: {MODEL_ID} @ {REVISION[:12]}")
        info(f"precision: {args.precision} | device: {describe_device(device)}")
        info("decoding: " + ("greedy" if args.greedy else "checkpoint defaults (sampling)"))
        info("loading the model...")
        model, processor = load_model(args.precision, device)
    except ChatError as error:
        info(f"error: {error}")
        return 1
    if args.seed is not None:
        from transformers import set_seed

        set_seed(args.seed)

    conversation = Conversation(system=args.system)
    gen_kwargs = generation_kwargs(args)
    if args.text is None:
        interactive(model, processor, conversation, clips, gen_kwargs)
        return 0
    return 0 if run_turn(model, processor, conversation, args.text, clips, gen_kwargs) else 130


if __name__ == "__main__":
    sys.exit(main())
