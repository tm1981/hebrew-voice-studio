"""Qwen3-TTS Arabic worker (QwenTTS-he's conda env 'qwentts').

vadimbelsky/qwen3-tts-arabic-emotion-public: Qwen3-TTS-12Hz-1.7B-Base trained further on Arabic
dialects and emotions, which are chosen with control tokens in the instruction turn. Research
only, non-commercial. Plain Arabic script goes in as it is.

Voices are clones from the speaker embedding of a recording, as in qwen_worker.py; the two built-in
ones are QwenTTS-he's samples. The embedding has its own cache, voices/.cache/<name>.qwenar.pt: this
model's speaker encoder isn't the other's.
"""
import re

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download

import qwen_fast
from qwen_worker import ADAPTER, ADAPTER_REVISION, DEVICE, DTYPE, SAMPLE_VOICES, QwenBackend
from worker_common import serve

MODEL, REVISION = "vadimbelsky/qwen3-tts-arabic-emotion-public", "0940b1791e5b99e104e7d6091a42787b58dad71b"
DIALECTS = {"standard": None, "levantine": "lev", "palestinian": "pal", "lebanese": "leb", "syrian": "syr", "egyptian": "egy",
            "gulf": "gulf", "saudi": "ksa", "emirati": "uae", "yemeni": "yem", "maghrebi": "mag"}
EMOTIONS = ["elation", "affection", "contentment", "surprise", "sadness", "anger", "awe"]  # those its card lists
ARABIC = re.compile("[\u0620-\u064a]")
# The fine detail (the code predictor) keeps the model's own 0.9 whatever the temperature is.
GENERATE = dict(language="Auto", non_streaming_mode=True, do_sample=True, top_k=qwen_fast.TOP_K, top_p=1.0,
                subtalker_dosample=True, subtalker_top_k=qwen_fast.TOP_K, subtalker_top_p=1.0,
                subtalker_temperature=0.9, repetition_penalty=1.05)
FRAMES = 12.5  # a second
TRIES = 3
STALL, PAUSE = 1.5, 0.6  # seconds: a silence longer than STALL isn't a pause; what is left of one


def tags(dialect: str, emotion: str, text: str) -> str:
    """The instruction turn. The dialect comes first; standard Arabic and text without Arabic get none."""
    return (f"<|dia_{DIALECTS[dialect]}|>" if DIALECTS[dialect] and ARABIC.search(text) else "") + (f"<|emo_{emotion}|>" if emotion else "")


def longest(text: str) -> float:
    """Seconds a reading can take; one that reaches this ran on, and is made again. Readings that
    were right took up to 0.13 s a letter."""
    return 3 + 0.2 * len(text)


def stalls(audio: np.ndarray, rate: int) -> list[tuple[int, int]]:
    """The silences longer than STALL, as (start, end) samples."""
    step = rate // 20
    quiet = [np.sqrt(np.mean(audio[i : i + step] ** 2)) < 0.01 for i in range(0, len(audio), step)]
    found, start = [], None
    for i, silent in enumerate([*quiet, False]):
        if silent and start is None:
            start = i
        elif not silent and start is not None:
            if (i - start) * step > STALL * rate:
                found.append((start * step, min(i * step, len(audio))))
            start = None
    return found


def shorten_stalls(audio: np.ndarray, rate: int) -> np.ndarray:
    keep, parts, at = int(PAUSE * rate / 2), [], 0
    for start, end in stalls(audio, rate):
        parts.append(audio[at : start + keep])
        at = end - keep
    return np.concatenate([*parts, audio[at:]])


class QwenArabicBackend(QwenBackend):
    cache_suffix = ".qwenar.pt"

    def load(self):
        from qwen_tts import Qwen3TTSModel

        print("Loading Qwen3-TTS Arabic...", flush=True)
        self.tts = Qwen3TTSModel.from_pretrained(
            snapshot_download(MODEL, revision=REVISION), device_map=DEVICE, dtype=DTYPE, attn_implementation="sdpa")
        self.tts.model.eval()
        if DEVICE.startswith("cuda"):
            qwen_fast.install(self.tts.model, sampling=True).capture()
        for name, file in SAMPLE_VOICES.items():
            self.voices[name] = self._prompt(hf_hub_download(ADAPTER, file, revision=ADAPTER_REVISION))
        self.synthesize("مرحبا، كيفك اليوم؟", "female", 1.0)  # warm-up

    def synthesize(self, text: str, voice: str, speed: float, dialect="levantine", emotion="", temperature=0.6,
                   seed=None, **_):
        instruct = tags(dialect, emotion, text)
        ids = self.tts._tokenize_texts([self.tts._build_instruct_text(instruct)]) if instruct else None
        limit = longest(text)
        tries = []
        for i in range(TRIES):
            if seed is not None:
                torch.manual_seed(seed + i)
            wavs, self.sample_rate = self.tts.generate_voice_clone(
                text=text, voice_clone_prompt=self.voices[voice], temperature=temperature,
                max_new_tokens=int(limit * FRAMES), **({"instruct_ids": ids} if ids else {}), **GENERATE)
            tries.append(wavs[0])
            # Now and then it goes silent for seconds in the middle of a sentence, then reads on
            if len(wavs[0]) < (limit - 0.5) * self.sample_rate and not stalls(wavs[0], self.sample_rate):
                break
        return shorten_stalls(min(tries, key=len), self.sample_rate)


if __name__ == "__main__":
    serve(QwenArabicBackend(), "Qwen3-TTS Arabic worker")
