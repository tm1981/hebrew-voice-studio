"""MLX workers for a Mac (env 'mlx'): Chatterbox, OmniVoice and Fish Audio Drama 3 through
mlx-audio, on Apple's MLX instead of PyTorch. On an M5 Pro they run 1.9 to 3.4 times faster than
the PyTorch versions do on the same Mac (mps), and Drama 3, which needs CUDA in PyTorch, runs at all.

    mlx_worker.py --model chatterbox | omnivoice | drama --port N

Measured on an M5 Pro, 4 Hebrew sentences, Whisper word check (PyTorch on mps in brackets):
  chatterbox  1.86x real time (0.61x), 2 small misreads in each, 4.6 GB at most
  omnivoice   7.5x with a designed voice (2.2x), 3.1x with a recorded one (1.1x), 3.6 GB
  drama       1.94x (not runnable), 3 of 4 word for word, 26 GB at most

Recorded voices: Chatterbox builds its conditionals from the recording itself. OmniVoice and
Drama 3 need the words of their reference clip, which reference.py finds with Whisper. That needs
torch, which this env doesn't have, so it runs once per voice in the server's env ('voice') and
leaves its clip and words cached next to the recording, where Drama 3's NVIDIA worker keeps them too.
"""
import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from worker_common import serve

ROOT = Path(__file__).resolve().parent.parent
ENVS_DIR = Path(os.environ.get("VOICE_ENVS") or Path(sys.prefix).parent)
VOICE_PYTHON = ENVS_DIR / "voice" / "bin" / "python"  # the server's env, which has torch
sys.path.insert(0, str(ROOT))
from paths import MODELS_DIR  # noqa: E402

# Fixed versions: a repository's latest one can change under the app (see zonos3_worker.py)
MODELS = {
    "chatterbox": ("mlx-community/chatterbox-multilingual-v3", "03565773edd72e949572557597af8063bb49a18a"),
    "omnivoice": ("mlx-community/OmniVoice-bfloat16", "6119f7072580cc30c3cbdf496269216b03ad9742"),
    "drama": ("mlx-community/fish-audio-drama-3-4bit", "2b0c8028998533972e77359cce56b8bf1c5d6d4a"),  # 24 GB
}


def load_model(name: str):
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load

    repo, revision = MODELS[name]
    print(f"Loading {repo}...", flush=True)
    return load(snapshot_download(repo, revision=revision))


def generate(model, **kwargs) -> np.ndarray:
    parts = [np.asarray(r.audio, dtype=np.float32).reshape(-1) for r in model.generate(verbose=False, **kwargs)]
    if not parts:
        raise RuntimeError("the model returned no audio")
    return np.concatenate(parts)


def seed_all(seed) -> int:
    import mlx.core as mx

    seed = random.randrange(2**31) if seed is None else int(seed)
    mx.random.seed(seed)
    return seed


def reference(path: Path) -> tuple[Path, str]:
    """(clip, its words) for a recording, from reference.py run in the server's env."""
    clip, words = path.with_suffix(".ref.wav"), path.with_suffix(".ref.txt")
    if not (words.exists() and clip.exists() and words.stat().st_mtime >= path.stat().st_mtime):
        code = "import sys; from reference import reference; reference(sys.argv[1])"
        subprocess.run([str(VOICE_PYTHON), "-X", "utf8", "-c", code, str(path)], cwd=str(ROOT / "workers"), check=True)
    return clip, words.read_text(encoding="utf-8").strip()


# The MLX build has no default voice (conds.safetensors), so it gets the PyTorch engine's, converted
# once in the server's env: the same speaker the default voice is everywhere else.
DEFAULT_CONDS = MODELS_DIR / "chatterbox-mlx" / "default_conds.safetensors"
CONVERT_CONDS = """
import sys, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from engines import CHATTERBOX_REPO, CHATTERBOX_REVISION
conds = torch.load(hf_hub_download(CHATTERBOX_REPO, "conds.pt", revision=CHATTERBOX_REVISION), map_location="cpu",
                   weights_only=True)
save_file({f"{part}.{key}": (value.int() if value.dtype == torch.int64 else value).contiguous()
           for part in ("t3", "gen") for key, value in conds[part].items() if value is not None}, sys.argv[1])
"""


def default_conds():
    import mlx.core as mx
    from mlx_audio.tts.models.chatterbox.chatterbox import Conditionals, T3Cond

    if not DEFAULT_CONDS.exists():
        DEFAULT_CONDS.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(VOICE_PYTHON), "-X", "utf8", "-c", CONVERT_CONDS, str(DEFAULT_CONDS)], cwd=str(ROOT),
                       check=True)
    data = mx.load(str(DEFAULT_CONDS))
    t3 = T3Cond(speaker_emb=data["t3.speaker_emb"], cond_prompt_speech_tokens=data["t3.cond_prompt_speech_tokens"],
                emotion_adv=data["t3.emotion_adv"])
    gen = {key.removeprefix("gen."): value for key, value in data.items() if key.startswith("gen.")}
    gen.setdefault("prompt_feat_len", mx.array([gen["prompt_feat"].shape[1]]))
    return Conditionals(t3, gen)


class ChatterboxBackend:
    """Resemble's multilingual v3 (the PyTorch engine runs v2). The server adds the niqqud (Dicta,
    the same as the PyTorch engine's) and the speech-token cap for each sentence."""

    sample_rate = 24000
    native_speed = False  # the server stretches the audio
    custom_voices = True

    def __init__(self):
        self.voices: dict = {}
        self.builtin_voices = {"default"}

    def load(self):
        import mlx_audio.tts.models.chatterbox.tokenizer as tokenizer

        class Pointed:  # the text arrives with its niqqud; mlx-audio would run its own Dicta on it
            @staticmethod
            def add_diacritics(text):
                return text

        tokenizer._dicta = Pointed()
        self.model = load_model("chatterbox")
        self.voices["default"] = self.model._conds or default_conds()
        self.synthesize("שָׁלוֹם", "default", 1.0)  # warm-up

    def add_voice(self, name: str, path: Path):
        self.voices[name] = self.model.prepare_conditionals(str(path), self.sample_rate)

    def remove_voice(self, name: str):
        self.voices.pop(name, None)

    def synthesize(self, text: str, voice: str, speed: float, language="he", exaggeration=0.5, cfg_weight=0.5,
                   temperature=0.4, seed=None, speech_ratio=1.6, **_):
        seed_all(seed)
        # The PyTorch engine's guard (chatterbox_fixes): past this many speech tokens per text token
        # the model is inventing words after the sentence has ended.
        tokens = self.model._tokenize_text(text, language).shape[1] + 2
        return generate(self.model, text=text, conds=self.voices[voice], lang_code=language, exaggeration=exaggeration,
                        cfg_weight=cfg_weight, temperature=temperature, max_new_tokens=max(20, int(tokens * speech_ratio)))


class OmniVoiceBackend:
    """Voices as omnivoice_worker.py's: female and male designed with a fixed seed, recorded ones
    cloned from reference.py's clip and words."""

    sample_rate = 24000
    native_speed = False  # mlx-audio's OmniVoice has no speed setting; the server stretches
    custom_voices = True
    DESIGNED = {"female": ("female", 1234), "male": ("male, low pitch", 4321)}  # as omnivoice_worker.py
    CLONE_RMS, PEAK_LIMIT = 0.12, 0.95  # as omnivoice_worker.py: clones come out quieter than the other engines

    def __init__(self):
        self.voices: dict = {}
        self.builtin_voices = set(self.DESIGNED)

    def load(self):
        self.model = load_model("omnivoice")
        self.voices.update(self.DESIGNED)
        self.synthesize("שלום, מה שלומך היום?", "female", 1.0)  # warm-up

    def add_voice(self, name: str, path: Path):
        self.voices[name] = Path(path)  # encoded on the voice's first reading (Whisper takes a while)

    def remove_voice(self, name: str):
        self.voices.pop(name, None)

    def _clone(self, voice: str):
        entry = self.voices[voice]
        if isinstance(entry, Path):
            from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt

            clip, words = reference(entry)
            # with its words given, OmniVoice keeps the whole clip (reference.py keeps it under 13 s)
            tokens = create_voice_clone_prompt(str(clip), tokenizer=self.model.audio_tokenizer, ref_text=words,
                                               max_duration_s=13.0)
            entry = self.voices[voice] = (tokens, words)
        return entry

    def synthesize(self, text: str, voice: str, speed: float, steps=32, guidance=2.0, seed=None, design_age="",
                   design_pitch="", design_whisper=False, design_accent="", **_):
        design = [w for w in (design_age, design_pitch, design_accent) if w] + (["whisper"] if design_whisper else [])
        kwargs = {"text": text, "language": "he", "num_steps": int(steps), "guidance_scale": float(guidance)}
        if voice in self.DESIGNED:
            instruct, voice_seed = self.DESIGNED[voice]
            words = [w for w in instruct.split(", ") if not (design_pitch and w.endswith("pitch"))]
            kwargs["instruct"] = ", ".join(words + design)
            seed_all(voice_seed if seed is None else seed)
            return generate(self.model, **kwargs)
        kwargs["ref_tokens"], kwargs["ref_text"] = self._clone(voice)
        if design:
            kwargs["instruct"] = ", ".join(design)
        seed_all(seed)
        audio = generate(self.model, **kwargs)
        rms, peak = float(np.sqrt(np.mean(audio**2))), float(np.abs(audio).max())
        return audio if rms < 1e-4 else audio * min(self.CLONE_RMS / rms, self.PEAK_LIMIT / peak)


class DramaBackend:
    """Fish Audio Drama 3 in mlx-community's 4-bit build. Fish Audio Community License: free for
    personal and non-commercial use, and no cloning of a real person's voice without their consent.
    Settings and retakes as drama_worker.py's."""

    sample_rate = 44100
    native_speed = False
    custom_voices = True
    MAX_TAKES = 2

    def __init__(self):
        self.voices: dict = {"default": None}
        self.builtin_voices = {"default"}

    def load(self):
        self.model = load_model("drama")
        self.sample_rate = self.model.sample_rate
        self.synthesize("Hello, how are you today?", "default", 1.0, seed=1, retake=False)  # warm-up

    def add_voice(self, name: str, path: Path):
        self.voices[name] = Path(path)

    def remove_voice(self, name: str):
        self.voices.pop(name, None)

    @staticmethod
    def seconds_expected(text: str) -> float:
        """As drama_worker.py: the least a reading can take; a take sometimes ends after the first clause."""
        return sum(0.06 if "֐" <= c <= "׿" else 0.03 for c in text if c.isalpha())

    def synthesize(self, text: str, voice: str, speed: float, seed=None, temperature=1.0, top_p=0.9, top_k=0,
                   retake=True, **_):
        kwargs = {"text": text, "temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k)}
        if self.voices[voice] is not None:
            clip, words = reference(self.voices[voice])
            kwargs["ref_audio"], kwargs["ref_text"] = str(clip), words  # encoded once, then kept by mlx-audio
        seed = random.randrange(2**31) if seed is None else int(seed)
        best = None
        for attempt in range(self.MAX_TAKES if retake else 1):
            seed_all(seed + attempt)
            audio = generate(self.model, **kwargs)
            if best is None or len(audio) > len(best):
                best = audio
            if len(best) / self.sample_rate >= self.seconds_expected(text):
                break
        return best


BACKENDS = {"chatterbox": ChatterboxBackend, "omnivoice": OmniVoiceBackend, "drama": DramaBackend}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BACKENDS, required=True)
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]  # worker_common reads --port
    serve(BACKENDS[args.model](), f"{args.model} MLX worker")
