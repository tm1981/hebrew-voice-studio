"""VoXtream3 worker (env 'voxtream3').

herimor/voxtream3 (CC BY-NC 4.0): a small streaming model that reads 80 languages, Hebrew and
Arabic among them, in the voice of a recording. It only clones: every voice is a recording in
voices/. The library turns the text into phonemes itself: ReNikud for Hebrew, CATT's vowel marks
and espeak-ng for Arabic, espeak-ng for English.

Measured on an RTX 5090: about 6x real time in the app, about 2.4 GB of GPU memory.

Its own pace is slow: 8.4 to 9.1 letters a second on the test sentences, with every voice, where
BlueV3, Piper and Blue 2.5 read at 9.9 to 10.5. The library can be given a speaking rate, but it
follows it loosely (its fastest setting was 4 to 12% faster) and misread more sentences (4 to 12
of 60 instead of 2). So the finished reading is sped up by PACE instead, together with the speed
asked for, which leaves the words as they were.

The recording has to end on a pause. The library cuts it at 20 seconds wherever that falls, and
with a word cut in half there, the readings started with a piece of it: a 48 s recording gave a
stray "או" in front of many sentences (4 of 45 wrong, 0 of 45 cut at a pause).
"""
import functools
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NO_TORCH_COMPILE", "1")  # moshi's: it needs Triton, which Windows doesn't have
import espeakng_loader  # noqa: E402

os.environ.setdefault("ESPEAK_LIBRARY", str(espeakng_loader.get_library_path()))
os.environ.setdefault("ESPEAK_DATA_PATH", str(espeakng_loader.get_data_path()))

import huggingface_hub  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from speed import change_speed  # noqa: E402
from voxtream_worker import trim_silence  # noqa: E402
from worker_common import serve  # noqa: E402

PACE = 1.15
# The versions the app was tested with: a repository's latest one can change under the app.
REVISIONS = {
    "herimor/voxtream3": "85b52c66842b2b6547455be1c258a25d306b09b4",
    "kyutai/moshiko-pytorch-bf16": "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",  # the audio codec
    "renikud/renikud": "a59c632c8cbac0f8c63f298cad77ef3a3a2547c9",
}
SPEAKER_ENCODER = "PalabraAI/redimnet2:c5bbe0b76e37df698c403f8844e41304ceab6307"  # GitHub, through torch.hub
PROMPT_SECONDS = 19.5  # of a recording, plus the silence after it: the library takes 20
MIN_PACE, MIN_LETTERS = 4.5, 12  # letters per second: no good reading is slower

ARABIC_RUN = re.compile(r"[ء-ي][ء-ٰٟ\s،؛؟.,!?:\-]*")


def by_language(text: str) -> list[tuple[str, str]]:
    """The text as (language, piece) pairs: Arabic runs apart from the rest, which is Hebrew if it
    has a Hebrew letter (its front end reads English words too) and English otherwise."""
    pieces, end = [], 0

    def rest(piece: str):
        if re.search(r"\w", piece):
            pieces.append(("he" if re.search("[א-ת]", piece) else "en", piece))
        elif pieces:  # punctuation goes with what it follows
            pieces[-1] = (pieces[-1][0], pieces[-1][1] + piece)

    for run in ARABIC_RUN.finditer(text):
        rest(text[end:run.start()])
        pieces.append(("ar", run.group()))
        end = run.end()
    rest(text[end:])
    return pieces


def end_on_pause(audio: np.ndarray, rate: int) -> np.ndarray:
    """The recording up to its last pause before the library's limit (all of it when it is
    shorter than that), with a moment of silence after it."""
    if len(audio) > PROMPT_SECONDS * rate:
        hop, quiet_hops = int(rate * 0.02), 8  # a pause: 0.16 s
        frames = audio[: len(audio) // hop * hop].reshape(-1, hop)
        level = np.sqrt((frames**2).mean(axis=1))
        quiet = level < level.max() * 10 ** (-35 / 20)
        last, first = int(PROMPT_SECONDS / 0.02), int(5 / 0.02)  # keep at least 5 s of the voice
        end = next((i for i in range(last, first, -1) if quiet[i - quiet_hops:i].all()), last)
        audio = audio[: end * hop]
    return np.concatenate([audio, np.zeros(int(rate * 0.3), dtype=audio.dtype)])


def pin_downloads() -> None:
    """The library names no versions for what it downloads: fill them in. Before importing it."""
    download, load = huggingface_hub.hf_hub_download, torch.hub.load

    @functools.wraps(download)
    def pinned(repo_id, *args, **kwargs):
        if repo_id in REVISIONS:
            kwargs.setdefault("revision", REVISIONS[repo_id])
        return download(repo_id, *args, **kwargs)

    huggingface_hub.hf_hub_download = pinned
    # torch.hub only looks for a commit among the branches' newest ones, so it is told not to look
    torch.hub.load = functools.partial(load, skip_validation=True)


class Voxtream3Backend:
    native_speed = True
    custom_voices = True
    sample_rate = 24000

    def __init__(self):
        self.voices: dict = {}   # name -> the recording's path
        self.prompts: dict = {}  # name -> the encoded recording, built when first used
        self.builtin_voices: set = set()

    def load(self):
        import json

        pin_downloads()
        from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
        from voxtream.resources import find_file

        print("Loading VoXtream3...", flush=True)
        config = json.loads(Path(find_file("configs/generator.json")).read_text(encoding="utf-8"))
        config["spk_enc_repo"] = SPEAKER_ENCODER
        self.generator = SpeechGenerator(SpeechGeneratorConfig(**config))
        self.sample_rate = self.generator.config.mimi_sr

    def add_voice(self, name: str, path: Path):
        self.remove_voice(name)
        self.voices[name] = Path(path)

    def remove_voice(self, name: str):
        self.voices.pop(name, None)
        self.prompts.pop(name, None)

    def _encode(self, path: Path):
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.wav"
            sf.write(str(clip), end_on_pause(audio.mean(axis=1), rate), rate)
            return self.generator.encode_prompt(clip)

    def synthesize(self, text: str, voice: str, speed: float, seed=None, **_):
        pieces = by_language(text)
        if not pieces:
            return np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        if voice not in self.prompts:
            self.prompts[voice] = self._encode(self.voices[voice])
        letters = max(sum(c.isalpha() for c in text), MIN_LETTERS)
        # a reading that gets this long has gone wrong: cut it off instead of running on for minutes
        self.generator.config.max_audio_length_ms = int((letters / MIN_PACE + 3) * 1000)
        torch.manual_seed(secrets.randbelow(2**31) if seed is None else seed)
        frames = [np.asarray(frame, dtype=np.float32) for frame, _ in self.generator.generate_stream(
            prompt_audio_path=self.voices[voice], prompt_encoding=self.prompts[voice],
            text=pieces if len(pieces) > 1 else pieces[0][1], language=pieces[0][0])]
        if not frames:
            raise RuntimeError("VoXtream3 gave an empty reading")
        audio = trim_silence(np.concatenate(frames), self.sample_rate)  # it ends on a quarter of a second of silence
        return change_speed(audio, self.sample_rate, speed * PACE)


if __name__ == "__main__":
    serve(Voxtream3Backend(), "VoXtream3 worker")
